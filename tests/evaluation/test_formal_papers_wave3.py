from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from archlab.evaluation.inkling_capability_ladder import (
    FORMAL_PANELS,
    build_eval_suite,
    summarize_records,
)
from archlab.evaluation.inkling_verifiers import (
    VerificationResult,
    extract_formal_menu_submission,
    verify_formal_lean,
)
from archlab.training.inkling_posttrain import compute_rl_rollout_reward


def _lean_bin() -> str | None:
    env = os.environ.get("ARCHLAB_LEAN_BIN")
    if env and Path(env).is_file():
        return env
    for cand in (
        "/tmp/archlab-lean-4.36.0/toolchain/bin/lean",
        "/tmp/archlab-lean-4.36.0/lean-4.36.0-linux/bin/lean",
        shutil.which("lean") or "",
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


@pytest.fixture
def lean():
    binary = _lean_bin()
    if not binary:
        pytest.skip("Lean 4.36.0 executable not staged")
    return binary


def test_extract_formal_menu_submission_never_emits_lean_syntax() -> None:
    traj_actions = {"A": "intro n", "B": "exact Nat.add_zero n", "C": "rfl"}
    assert extract_formal_menu_submission("by intro n; rfl", traj_actions, "trajectory") is None
    assert extract_formal_menu_submission('{"actions":["A","Z"]}', traj_actions, "trajectory") is None
    assert extract_formal_menu_submission('{"actions":["A"],"extra":1}', traj_actions, "trajectory") is None
    assert (
        extract_formal_menu_submission('```json\n{"actions": ["A", "B"]}\n```', traj_actions, "trajectory")
        == '{"actions":["A","B"]}'
    )
    assert (
        extract_formal_menu_submission('Here is the sequence: {"actions": ["A", "C"]}', traj_actions, "trajectory")
        == '{"actions":["A","C"]}'
    )
    choice_actions = {"A": "True", "B": "False"}
    assert extract_formal_menu_submission("The answer is \\boxed{A}.", choice_actions, "formalize") == '"A"'
    assert extract_formal_menu_submission("Answer: B", choice_actions, "formalize") == '"B"'
    assert extract_formal_menu_submission("exact trivial", choice_actions, "formalize") is None


def test_verify_formal_lean_strict_kernel_sorry_and_memoization(lean: str) -> None:
    spec = {
        "kind": "trajectory",
        "paper_family": "demo",
        "statement": "∀ n : Nat, n + 0 = n",
        "actions": {"A": "intro n", "B": "exact Nat.add_zero n", "C": "sorry", "D": "all_goals skip"},
    }
    strict_ok = verify_formal_lean('{"actions": ["A", "B"]}', {"spec": spec}, lean_bin=lean)
    assert strict_ok.passed and strict_ok.details["strict_unwrapped_passed"] and strict_ok.details["axiom_clean"]
    # Second call hits memo cache cleanly.
    strict_cached = verify_formal_lean('{"actions": ["A", "B"]}', {"spec": spec}, lean_bin=lean)
    assert strict_cached == strict_ok

    fenced = 'Reasoning done.\n```json\n{"actions": ["A", "B"]}\n```'
    kern_fenced = verify_formal_lean(fenced, {"spec": spec}, formal_grader="kernel", lean_bin=lean)
    assert kern_fenced.passed and not kern_fenced.details["strict_unwrapped_passed"] and kern_fenced.details["kernel_extracted_passed"]
    strict_fenced = verify_formal_lean(fenced, {"spec": spec}, formal_grader="strict", lean_bin=lean)
    assert not strict_fenced.passed

    sorry_res = verify_formal_lean('{"actions": ["A", "C"]}', {"spec": spec}, lean_bin=lean)
    assert not sorry_res.passed and sorry_res.details["lean_status"] == "forbidden_dependency"
    assert "sorryAx" in sorry_res.details["axioms"]

    open_res = verify_formal_lean('{"actions": ["A"]}', {"spec": spec}, lean_bin=lean)
    assert not open_res.passed and open_res.details["lean_status"] == "open_goals"
    assert open_res.details["unique_action_count"] == 1

    inj_res = verify_formal_lean("A\n#eval IO.println 1", {"spec": spec}, lean_bin=lean)
    assert not inj_res.passed and inj_res.details["lean_status"] == "invalid_action"


def test_compute_rl_rollout_reward_formal_lean() -> None:
    pit = {"verifier_type": "formal_lean"}
    ok_h = {"truncated": False}
    trunc_h = {"truncated": True}

    vr_strict = VerificationResult(1.0, True, "lean_proved", {"strict_unwrapped_passed": True, "kind": "trajectory", "lean_status": "proved", "unique_action_count": 3})
    vr_fenced = VerificationResult(1.0, True, "lean_proved", {"strict_unwrapped_passed": False, "kind": "trajectory", "lean_status": "proved", "unique_action_count": 3})
    vr_open2 = VerificationResult(0.0, False, "lean_open_goals", {"strict_unwrapped_passed": False, "kind": "trajectory", "lean_status": "open_goals", "unique_action_count": 2})
    vr_open1 = VerificationResult(0.0, False, "lean_open_goals", {"strict_unwrapped_passed": False, "kind": "trajectory", "lean_status": "open_goals", "unique_action_count": 1})
    vr_rej = VerificationResult(0.0, False, "lean_rejected", {"strict_unwrapped_passed": False, "kind": "repair", "lean_status": "rejected", "unique_action_count": 1})
    vr_inv = VerificationResult(0.0, False, "lean_invalid_action", {"strict_unwrapped_passed": False, "kind": "trajectory", "lean_status": "invalid_action", "unique_action_count": 0})

    assert compute_rl_rollout_reward(pit, vr_strict, trunc_h) == 0.0
    assert compute_rl_rollout_reward(pit, vr_strict, ok_h) == 1.0
    assert compute_rl_rollout_reward(pit, vr_fenced, ok_h) == 0.85
    assert compute_rl_rollout_reward(pit, vr_open2, ok_h) == 0.20
    assert compute_rl_rollout_reward(pit, vr_open1, ok_h) == 0.05
    assert compute_rl_rollout_reward(pit, vr_rej, ok_h) == 0.05
    assert compute_rl_rollout_reward(pit, vr_inv, ok_h) == 0.0


def test_ladder_summary_backward_compatible_without_formal_records() -> None:
    recs = [
        {
            "example_id": "gsm8k_0",
            "panel": "gsm8k",
            "domain": "math",
            "verifier_type": "math",
            "score": 1.0,
            "passed": True,
            "reason": "rational_exact",
            "details": {},
            "gen_tokens": 100,
            "model_tokens": 100,
            "max_new_tokens": 1536,
            "health": {"truncated": False, "parse_failed": False, "repetition_loop": False},
        }
    ]
    s = summarize_records(recs)
    assert "formal_papers_macro" not in s["macros"]
    assert "formal_breakdown" not in s


def test_build_eval_suite_opt_in_formal_dir() -> None:
    tok_dir = Path("/mnt/oss/models/Inkling-2-Mini")
    ds_dir = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-formal-papers-rlvr-v1")
    if not (tok_dir.is_dir() and (ds_dir / "MANIFEST.json").is_file()):
        pytest.skip("tokenizer or Wave 3 formal-papers dataset not mounted")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    default_items = build_eval_suite(tok, mode="fast", panels=list(FORMAL_PANELS))
    assert default_items == []

    formal_items = build_eval_suite(
        tok,
        mode="fast",
        panels=list(FORMAL_PANELS),
        formal_eval_dir=ds_dir,
    )
    assert len(formal_items) == 91
    assert sum(1 for it in formal_items if it["panel"] == "formal_papers_v2_anchor_eval") == 19
    assert sum(1 for it in formal_items if it["panel"] == "formal_papers_expanded_eval") == 72

    f_rec = {
        "example_id": "f_test_1",
        "panel": "formal_papers_v2_anchor_eval",
        "domain": "formal_papers",
        "verifier_type": "formal_lean",
        "paper_family": "demo",
        "kind": "proof",
        "score": 1.0,
        "passed": True,
        "reason": "lean_proved",
        "details": {"strict_unwrapped_passed": True, "kernel_extracted_passed": True, "axiom_clean": True, "includes_private_megatheorem": False},
        "gen_tokens": 20,
        "model_tokens": 20,
        "max_new_tokens": 4096,
        "health": {"truncated": False, "parse_failed": False, "repetition_loop": False},
    }
    s = summarize_records([f_rec])
    assert s["macros"]["formal_papers_macro"] == 1.0
    assert s["formal_breakdown"]["family_macro_accuracy"] == 1.0
    assert s["formal_breakdown"]["by_kind"]["proof"]["passed"] == 1


def test_formal_wave3_dataset_leakage_and_manifest() -> None:
    ds_dir = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-formal-papers-rlvr-v1")
    manifest_p = ds_dir / "MANIFEST.json"
    if not manifest_p.is_file():
        pytest.skip("Wave 3 formal-papers dataset not yet built")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["leakage_checks"]["family_overlap"] == 0
    assert manifest["leakage_checks"]["source_id_overlap"] == 0
    assert manifest["leakage_checks"]["prompt_sha256_overlap"] == 0

    train_rows = [json.loads(ln) for ln in (ds_dir / "rl_train_candidates.jsonl").open(encoding="utf-8") if ln.strip()]
    train_formal = [r for r in train_rows if r.get("verifier_type") == "formal_lean"]
    eval_rows = []
    for pname in FORMAL_PANELS:
        ep = ds_dir / "eval_panels" / f"{pname}.jsonl"
        if pname == "formal_papers_hard_eval" and not ep.is_file():
            continue
        assert ep.is_file(), ep
        eval_rows.extend(json.loads(ln) for ln in ep.open(encoding="utf-8") if ln.strip())

    train_fams = {r["paper_family"] for r in train_formal}
    eval_fams = {r["paper_family"] for r in eval_rows}
    assert train_fams.isdisjoint(eval_fams), train_fams & eval_fams
    train_srcs = {r["source_id"] for r in train_formal}
    eval_srcs = {r["source_id"] for r in eval_rows}
    assert train_srcs.isdisjoint(eval_srcs), train_srcs & eval_srcs
    assert len(eval_rows) == 91
    assert len(train_formal) >= 240


def test_hard_tier_menu_extraction_and_3panel_summary() -> None:
    choice_12 = {chr(ord("A") + i): f"opt_{i}" for i in range(12)}
    assert extract_formal_menu_submission("Answer: L", choice_12, "repair") == '"L"'
    assert extract_formal_menu_submission("The choice is \\boxed{K}.", choice_12, "premise") == '"K"'
    assert extract_formal_menu_submission("Answer: M", choice_12, "formalize") is None

    traj_22 = {chr(ord("A") + i): f"tac_{i}" for i in range(22)}
    assert (
        extract_formal_menu_submission(
            '```json\n{"actions": ["A", "V", "K"]}\n```', traj_22, "trajectory"
        )
        == '{"actions":["A","V","K"]}'
    )
    assert extract_formal_menu_submission('{"actions": ["A", "W"]}', traj_22, "trajectory") is None

    def _frec(eid: str, panel: str, score: float) -> dict:
        return {
            "example_id": eid,
            "panel": panel,
            "domain": "formal_papers",
            "verifier_type": "formal_lean",
            "paper_family": "demo",
            "kind": "trajectory",
            "score": score,
            "passed": score >= 0.5,
            "reason": "lean_proved" if score >= 0.5 else "lean_rejected",
            "details": {
                "strict_unwrapped_passed": score >= 0.5,
                "kernel_extracted_passed": score >= 0.5,
                "axiom_clean": True,
                "includes_private_megatheorem": False,
            },
            "gen_tokens": 20,
            "model_tokens": 20,
            "max_new_tokens": 4096,
            "health": {"truncated": False, "parse_failed": False, "repetition_loop": False},
        }

    s = summarize_records([
        _frec("a", "formal_papers_v2_anchor_eval", 1.0),
        _frec("b", "formal_papers_expanded_eval", 0.5),
        _frec("c", "formal_papers_hard_eval", 0.0),
    ])
    assert s["macros"]["formal_papers_macro"] == pytest.approx(0.5)
    assert s["formal_breakdown"]["n"] == 3


def test_formal_wave3_v2_hard_dataset_leakage_and_manifest() -> None:
    ds_dir = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-formal-papers-rlvr-v2")
    manifest_p = ds_dir / "MANIFEST.json"
    if not manifest_p.is_file():
        pytest.skip("Wave 3 v2 hard formal-papers dataset not yet built")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["leakage_checks"] == {
        "family_overlap": 0,
        "source_id_overlap": 0,
        "prompt_sha256_overlap": 0,
    }
    assert manifest["counts"]["eval_total"] == 139
    assert manifest["counts"]["eval_hard"] == 48
    assert manifest["counts"]["train_formal_hard"] == 120
    assert manifest["counts"]["train_formal"] == 364

    train_rows = [json.loads(ln) for ln in (ds_dir / "rl_train_candidates.jsonl").open(encoding="utf-8") if ln.strip()]
    train_formal = [r for r in train_rows if r.get("verifier_type") == "formal_lean"]
    eval_rows = []
    for pname in FORMAL_PANELS:
        ep = ds_dir / "eval_panels" / f"{pname}.jsonl"
        assert ep.is_file(), ep
        eval_rows.extend(json.loads(ln) for ln in ep.open(encoding="utf-8") if ln.strip())
    assert {r["paper_family"] for r in train_formal}.isdisjoint({r["paper_family"] for r in eval_rows})
    assert {r["source_id"] for r in train_formal}.isdisjoint({r["source_id"] for r in eval_rows})
    assert len(eval_rows) == 139
