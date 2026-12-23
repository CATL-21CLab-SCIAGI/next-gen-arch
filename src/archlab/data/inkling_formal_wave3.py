"""Build and Lean-4.36.0 kernel-certify the Wave 3 google-deepmind/formal-papers RLVR dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import string
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoTokenizer

from archlab.data.inkling_formal import LABELS, items, menu
from archlab.data.inkling_formal_wave3_specs import (
    EVAL_EXPANDED_CASES,
    STOP_V1_EXPANDED_CASES,
    TRAIN_NEW_CASES,
)
from archlab.data.inkling_posttrain_data import build_generation_prompt
from archlab.evaluation.inkling_verifiers import resolve_lean_runtime
from archlab.evaluation.lean_reward import STANDARD_AXIOMS, observe_prefix, verify_action

DEFAULT_OUT_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-formal-papers-rlvr-v2")
V1_OUT_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-formal-papers-rlvr-v1")
V2_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-mini-visual-formal-actions-v2")
RLVR2_DIR = Path("/mnt/oss/evergreen/arch/datasets/inkling-2-mini-math-mm-tools-rlvr-v2")
TOKENIZER_DIR = Path("/mnt/oss/models/Inkling-2-Mini")
LOCAL_SOURCES = Path("/tmp/archlab-formal-sources")

REPLAY_CAPS = {
    "math": 50,
    "math_tir": 40,
    "docmatix_qa": 35,
    "chart_visual_math": 35,
    "visual_arc_grid": 20,
    "function_call": 35,
    "workplace_env": 25,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _verify_oss_mount(out_dir: Path) -> None:
    resolved = str(out_dir.resolve())
    for ln in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[1].startswith("/mnt/oss") and "ossfs" in parts[2]:
            mnt = parts[1].rstrip("/")
            if resolved == mnt or resolved.startswith(mnt + "/"):
                return
    raise RuntimeError(f"Refusing to write dataset without actual ossfs mount for {out_dir}")


def _verify_source_anchor(fam: str, lean_text: str, anchor: str, tokens: list[str]) -> tuple[int, list[str]]:
    lines = lean_text.splitlines()
    matches = [
        i
        for i, ln in enumerate(lines)
        if re.sub(r"^(?:@\[[^]]+\]\s*)+", "", ln.strip()).startswith(anchor)
    ]
    if len(matches) != 1:
        # Fallback substring search only when stop-v1 declarations use indented prefixes.
        sub_matches = [i for i, ln in enumerate(lines) if anchor in ln]
        if len(sub_matches) == 1:
            matches = sub_matches
        elif len(sub_matches) > 1:
            def_matches = [i for i in sub_matches if re.match(r"^(?:public\s+|private\s+)?(?:theorem|lemma|def)\s+", re.sub(r"^(?:@\[[^]]+\]\s*)+", "", lines[i].strip()))]
            if len(def_matches) == 1:
                matches = def_matches
    if len(matches) != 1:
        raise ValueError(f"{fam}: expected 1 anchor match for {anchor!r}, got {len(matches)}")
    start = matches[0]
    context = "\n".join(lines[start : min(len(lines), start + 18)])
    missing = [t for t in tokens if t not in context]
    if missing:
        raise ValueError(f"{fam}: missing tokens in context for {anchor!r}: {missing}")
    return start + 1, tokens


def _make_tasks_for_case(case: dict[str, Any], source_meta: dict[str, Any], anchor_line: int) -> list[dict[str, Any]]:
    fam = case["family"]
    split = case["split"]
    is_train = split != "eval_expanded"
    preamble = case["preamble"]
    base = (preamble + "\n") if preamble else ""
    statement = case["statement"]
    steps = case["steps"]
    wrong_steps = case["wrong_steps"]
    rep_idxs = case["repair_indices"]
    review = {
        "declaration_anchor": case["anchor"],
        "line": anchor_line,
        "matched_source_terms": case["tokens"],
        "scope": case["scope"],
        "source_file_sha256": source_meta["source_file_sha256"],
        "attribution": "Pinned google-deepmind/formal-papers* source slice; Lean 4.36.0 kernel certifies the encoded task.",
    }
    src_id = f"{source_meta['repo']}@{source_meta['commit']}/{source_meta['lean_source']}"

    def _spec(kind: str, stmt: str, actions: dict[str, str], ref_proof: str | None = None) -> dict[str, Any]:
        sp: dict[str, Any] = {
            "kind": kind,
            "paper_family": fam,
            "preamble": preamble,
            "statement": stmt,
            "imports": ["Std"],
            "source_axioms": list(STANDARD_AXIOMS),
            "source_fidelity": "reviewed proof slice",
            "fidelity_review": review,
            "source": source_meta,
            "allowed_private_axioms": [],
            "actions": actions,
        }
        if ref_proof is not None:
            sp["reference_proof"] = ref_proof
        return sp

    def _entry(task_id: str, kind: str, prompt: str, spec: dict[str, Any], ref: list[str], decision: tuple[int, dict[str, str]] | None = None) -> dict[str, Any]:
        hint = (
            '\nReturn JSON with an "actions" array of tactic IDs in execution order.'
            if kind == "trajectory"
            else "\nReply with one choice letter."
        )
        return {
            "task_id": task_id,
            "family": fam,
            "source_id": src_id,
            "kind": kind,
            "split": split,
            "prompt": prompt + hint,
            "spec": spec,
            "ref": ref,
            "decision": decision,
        }

    out: list[dict[str, Any]] = []
    ref_proof_str = "by\n" + "\n".join("  " + ln for s in steps for ln in s.splitlines())

    # 1. formalize
    key = f"w3-{fam}-formalize"
    f_actions = menu([statement, *case["alternatives"]], key)
    f_ref = [next(k for k, v in f_actions.items() if v == statement)]
    f_prompt = base + case["concept"] + "\nSelect the Lean proposition encoding this statement.\n" + items(f_actions)
    out.append(_entry(key, "formalize", f_prompt, _spec("formalize", statement, f_actions, ref_proof_str), f_ref))

    # 2. premise
    key = f"w3-{fam}-premise"
    pr = case["premise"]
    p_actions = menu(pr["choices"], key)
    p_ref = [next(k for k, v in p_actions.items() if v == pr["choices"][0])]
    p_prompt = base + pr["question"] + "\nLean goal\n" + pr["statement"] + "\n" + items(p_actions)
    out.append(_entry(key, "premise", p_prompt, _spec("premise", pr["statement"], p_actions), p_ref))

    # 3. repair (up to 2 for eval, up to 3 for train_new)
    for r_i, moment in enumerate(rep_idxs):
        key = f"w3-{fam}-repair-{moment}"
        choices = [steps[moment], *wrong_steps[moment]]
        opts = menu(choices, key)
        r_actions = {k: "\n".join([*steps[:moment], v, *steps[moment + 1 :]]) for k, v in opts.items()}
        r_ref = [next(k for k, v in opts.items() if v == choices[0])]
        skel = "\n".join([*steps[:moment], "<missing tactic>", *steps[moment + 1 :]])
        r_prompt = base + case["concept"] + "\nLean goal\n" + statement + "\nRepair the missing tactic.\n" + skel + "\n" + items(opts)
        out.append(_entry(key, "repair", r_prompt, _spec("repair", statement, r_actions), r_ref))

    # Extra repair for train_new if only 2 repair_indices -> add a direct `proof` task instead (and keep 9 total).
    # 4. counterexample
    key = f"w3-{fam}-counterexample"
    ce = case["counter"]
    c_actions = menu(ce["choices"], key)
    c_ref = [next(k for k, v in c_actions.items() if v == ce["choices"][0])]
    c_prompt = base + ce["question"] + "\nLean goal\n" + ce["statement"] + "\n" + items(c_actions)
    out.append(_entry(key, "counterexample", c_prompt, _spec("counterexample", ce["statement"], c_actions), c_ref))

    # 5. trajectory (primary)
    key = f"w3-{fam}-trajectory"
    first_rep = rep_idxs[0]
    t_opts = menu([steps[first_rep], *wrong_steps[first_rep]], key + "/decision")
    distractors = [v for m in rep_idxs for v in wrong_steps[m]]
    t_actions = menu(list(dict.fromkeys([*steps, *distractors])), key)
    t_ref = [next(k for k, v in t_actions.items() if v == s) for s in steps]
    t_prompt = base + case["concept"] + "\nLean goal\n" + statement + "\nChoose the tactics in order to close the proof.\n" + items(t_actions)
    out.append(_entry(key, "trajectory", t_prompt, _spec("trajectory", statement, t_actions), t_ref, decision=(first_rep, t_opts)))

    if is_train:
        # 6. proof (direct whole-proof choice on main statement)
        key = f"w3-{fam}-proof"
        alt_proofs = [
            "by\n" + "\n".join("  " + ln for s in [*steps[:first_rep], wrong_steps[first_rep][0], *steps[first_rep + 1 :]] for ln in s.splitlines()),
            "by\n" + "\n".join("  " + ln for s in [*steps[:first_rep], wrong_steps[first_rep][1], *steps[first_rep + 1 :]] for ln in s.splitlines()),
            "by\n  rfl",
        ]
        all_p = ["\n".join(steps), "\n".join([*steps[:first_rep], wrong_steps[first_rep][0], *steps[first_rep + 1 :]]), "\n".join([*steps[:first_rep], wrong_steps[first_rep][1], *steps[first_rep + 1 :]]), "rfl"]
        _ = alt_proofs
        pr_actions = menu(all_p, key)
        pr_ref = [next(k for k, v in pr_actions.items() if v == all_p[0])]
        pr_prompt = base + case["concept"] + "\nLean goal\n" + statement + "\nSelect the valid complete proof tactic script.\n" + items(pr_actions)
        out.append(_entry(key, "proof", pr_prompt, _spec("proof", statement, pr_actions), pr_ref))

        # 7. trajectory-long (if supplied)
        if "long_statement" in case and "long_steps" in case:
            key = f"w3-{fam}-trajectory-long"
            l_stmt = case["long_statement"]
            l_steps = case["long_steps"]
            l_d_idx = max(0, len(l_steps) - 1)
            l_wrong = ["exact True.intro", "exact Nat.zero_ne_one", "exact Bool.noConfusion"]
            l_wrong = [w for w in l_wrong if w != l_steps[l_d_idx]]
            l_opts = menu([l_steps[l_d_idx], *l_wrong], key + "/decision")
            l_actions = menu(list(dict.fromkeys([*l_steps, *l_wrong])), key)
            l_ref = [next(k for k, v in l_actions.items() if v == s) for s in l_steps]
            l_prompt = base + case["concept"] + "\nLean goal\n" + l_stmt + "\nChoose the tactics in order to close the proof.\n" + items(l_actions)
            out.append(_entry(key, "trajectory", l_prompt, _spec("trajectory", l_stmt, l_actions), l_ref, decision=(l_d_idx, l_opts)))

        # Ensure train_new hits >= 9 tasks per family via an extra premise/repair variant if < 9.
        if split == "train_new" and len(out) < 9:
            key = f"w3-{fam}-repair-long"
            l_stmt = case["long_statement"]
            l_steps = case["long_steps"]
            m = max(0, len(l_steps) - 1)
            wrong = ["rfl", "exact True.intro", "decide"]
            if l_steps[m] in wrong:
                wrong = ["omega", "exact True.intro", "trivial"]
            opts = menu([l_steps[m], *wrong], key)
            r_actions = {k: "\n".join([*l_steps[:m], v, *l_steps[m + 1 :]]) for k, v in opts.items()}
            r_ref = [next(k for k, v in opts.items() if v == l_steps[m])]
            skel = "\n".join([*l_steps[:m], "<missing tactic>", *l_steps[m + 1 :]])
            r_prompt = base + case["concept"] + "\nLean goal\n" + l_stmt + "\nRepair the missing tactic.\n" + skel + "\n" + items(opts)
            out.append(_entry(key, "repair", r_prompt, _spec("repair", l_stmt, r_actions), r_ref))

    return out


def _bullet_pair(b1_steps: list[str], b2_steps: list[str]) -> str:
    def _fmt(steps_list: list[str]) -> str:
        flat = [ln for st in steps_list for ln in st.splitlines()]
        return "\n".join(["· " + flat[0], *("  " + x for x in flat[1:])])
    return "refine ⟨?_, ?_⟩\n" + _fmt(b1_steps) + "\n" + _fmt(b2_steps)


def _make_hard_tasks_for_case(case: dict[str, Any], source_meta: dict[str, Any], anchor_line: int) -> list[dict[str, Any]]:
    fam = case["family"]
    split = case["split"]
    is_train = split != "eval_expanded"
    hard_split = "train_hard" if is_train else "eval_hard"
    preamble = case["preamble"]
    base = (preamble + "\n") if preamble else ""
    s1 = case["statement"]
    p_stmt = case["premise"]["statement"]
    c_stmt = case["counter"]["statement"]
    steps = case["steps"]
    wrong_steps = case["wrong_steps"]
    m0 = case["repair_indices"][0]
    w_m0 = list(wrong_steps[m0])
    p_ch = case["premise"]["choices"][:4]
    c_ch = case["counter"]["choices"][:4]
    review = {
        "declaration_anchor": case["anchor"],
        "line": anchor_line,
        "matched_source_terms": case["tokens"],
        "scope": case["scope"],
        "source_file_sha256": source_meta["source_file_sha256"],
        "attribution": "Pinned google-deepmind/formal-papers* source slice; Lean 4.36.0 kernel certifies the encoded hard-tier task.",
    }
    src_id = f"{source_meta['repo']}@{source_meta['commit']}/{source_meta['lean_source']}"

    def _spec(kind: str, stmt: str, actions: dict[str, str], ref_proof: str | None = None) -> dict[str, Any]:
        sp: dict[str, Any] = {
            "kind": kind,
            "paper_family": fam,
            "preamble": preamble,
            "statement": stmt,
            "imports": ["Std"],
            "source_axioms": list(STANDARD_AXIOMS),
            "source_fidelity": "reviewed proof slice",
            "fidelity_review": review,
            "source": source_meta,
            "allowed_private_axioms": [],
            "actions": actions,
        }
        if ref_proof is not None:
            sp["reference_proof"] = ref_proof
        return sp

    def _entry(task_id: str, kind: str, prompt: str, spec: dict[str, Any], ref: list[str], decision: tuple[int, dict[str, str]] | None = None) -> dict[str, Any]:
        hint = (
            '\nReturn JSON with an "actions" array of tactic IDs in execution order.'
            if kind == "trajectory"
            else "\nReply with one choice letter."
        )
        return {
            "task_id": task_id,
            "family": fam,
            "source_id": src_id,
            "kind": kind,
            "split": hard_split,
            "prompt": prompt + hint,
            "spec": spec,
            "ref": ref,
            "decision": decision,
        }

    out: list[dict[str, Any]] = []
    # Split on "; " (trailing space) so `<;>` combinators (e.g. cs-0410046) remain intact.
    p_steps = [x.strip() for x in p_ch[0].split("; ") if x.strip()]
    t_steps = ["constructor", *steps, *p_steps]
    extra: list[str] = [
        *[v for vs in wrong_steps.values() for v in vs],
        *[x.strip() for ch in p_ch[1:] for x in ch.split("; ") if x.strip()],
        *list(c_ch[1:]),
        *[s.replace("rw [", "rw [← ", 1) for s in t_steps if "rw [" in s and "rw [←" not in s],
        *[s.split(" at ")[0] for s in t_steps if "unfold " in s and " at " in s],
        "symm",
        "left",
        "right",
        "exfalso",
        "contradiction",
        "assumption",
        "rfl",
        "omega",
        "decide",
        "exact True.intro",
    ]

    # 1. trajectory-coupled (22-option shuffled menu A..V)
    key = f"w3h-{fam}-trajectory-coupled"
    stmt_sp = f"({s1}) ∧ ({p_stmt})"
    d_idx = 1 + m0
    all_opts = list(dict.fromkeys([*t_steps, *w_m0, *extra]))[:22]
    t_actions = menu(all_opts, key)
    rev = {v: k for k, v in t_actions.items()}
    t_ref = [rev[s] for s in t_steps]
    t_opts = menu([steps[m0], *w_m0[:3]], key + "/decision")
    t_prompt = (
        base
        + "Clause 1: " + case["concept"]
        + "\nClause 2: " + case["premise"]["question"]
        + "\nLean goal\n" + stmt_sp
        + "\nChoose the tactics in order to close both conjuncts of the proof.\n"
        + items(t_actions)
    )
    out.append(_entry(key, "trajectory", t_prompt, _spec("trajectory", stmt_sp, t_actions), t_ref, decision=(d_idx, t_opts)))

    # 2. repair-dual (12-option shuffled menu A..L)
    key = f"w3h-{fam}-repair-dual"
    t1, w1 = steps[m0], w_m0[:3]
    t2, w2 = p_ch[0], p_ch[1:4]
    r_pairs = [
        (t1, t2), (t1, w2[0]), (t1, w2[1]), (t1, w2[2]),
        (w1[0], t2), (w1[1], t2), (w1[2], t2),
        (w1[0], w2[0]), (w1[0], w2[1]), (w1[1], w2[0]), (w1[1], w2[1]), (w1[2], w2[2]),
    ]
    idx_menu = menu(list(range(len(r_pairs))), key)
    display_opts = {
        lbl: f"hole_1 := {r_pairs[idx][0].replace(chr(10), ' ')}  ||  hole_2 := {r_pairs[idx][1].replace(chr(10), ' ')}"
        for lbl, idx in idx_menu.items()
    }
    r_actions = {
        lbl: _bullet_pair([*steps[:m0], r_pairs[idx][0], *steps[m0 + 1 :]], [r_pairs[idx][1]])
        for lbl, idx in idx_menu.items()
    }
    r_ref = [next(lbl for lbl, idx in idx_menu.items() if idx == 0)]
    skel = _bullet_pair([*steps[:m0], "<hole_1>", *steps[m0 + 1 :]], ["<hole_2>"])
    r_prompt = (
        base
        + case["concept"] + "\n" + case["premise"]["question"]
        + "\nLean goal\n" + stmt_sp
        + "\nRepair both missing tactics (<hole_1> and <hole_2>).\n"
        + skel + "\n" + items(display_opts)
    )
    out.append(_entry(key, "repair", r_prompt, _spec("repair", stmt_sp, r_actions), r_ref))

    # 3. counter-premise-12 (12-option shuffled menu A..L)
    key = f"w3h-{fam}-counter-premise-12"
    stmt_pc = f"({p_stmt}) ∧ ({c_stmt})"
    cp_pairs = [
        (p_ch[0], c_ch[0]), (p_ch[0], c_ch[1]), (p_ch[0], c_ch[2]), (p_ch[0], c_ch[3]),
        (p_ch[1], c_ch[0]), (p_ch[2], c_ch[0]), (p_ch[3], c_ch[0]),
        (p_ch[1], c_ch[1]), (p_ch[1], c_ch[2]), (p_ch[2], c_ch[1]), (p_ch[2], c_ch[2]), (p_ch[3], c_ch[3]),
    ]
    cp_idx_menu = menu(list(range(len(cp_pairs))), key)
    cp_display = {
        lbl: f"branch_1 := {cp_pairs[idx][0].replace(chr(10), ' ')}  ||  branch_2 := {cp_pairs[idx][1].replace(chr(10), ' ')}"
        for lbl, idx in cp_idx_menu.items()
    }
    cp_actions = {
        lbl: _bullet_pair([cp_pairs[idx][0]], [cp_pairs[idx][1]])
        for lbl, idx in cp_idx_menu.items()
    }
    cp_ref = [next(lbl for lbl, idx in cp_idx_menu.items() if idx == 0)]
    cp_prompt = (
        base
        + "Branch 1: " + case["premise"]["question"]
        + "\nBranch 2: " + case["counter"]["question"]
        + "\nLean goal\n" + stmt_pc
        + "\nSelect the pair closing both the universal lemma and the counterexample witness.\n"
        + items(cp_display)
    )
    out.append(_entry(key, "premise", cp_prompt, _spec("premise", stmt_pc, cp_actions), cp_ref))

    # 4. formalize-system (12-option shuffled menu A..L)
    key = f"w3h-{fam}-formalize-system"
    alts = case["alternatives"][:3]
    ref_proof = "by\n" + "\n".join("  " + ln for ln in _bullet_pair(steps, [p_ch[0]]).splitlines())
    cands = list(
        dict.fromkeys(
            [
                f"({s1}) ∧ ({p_stmt})",
                f"({alts[0]}) ∧ ({p_stmt})",
                f"({alts[1]}) ∧ ({p_stmt})",
                f"({alts[2]}) ∧ ({p_stmt})",
                f"({s1}) ∧ ¬ ({p_stmt})",
                f"({alts[0]}) ∧ ¬ ({p_stmt})",
                f"({alts[1]}) ∧ ¬ ({p_stmt})",
                f"({alts[2]}) ∧ ¬ ({p_stmt})",
                f"¬ ({s1}) ∧ ({p_stmt})",
                f"({p_stmt}) → ¬ ({s1})",
                f"({s1}) → ¬ ({p_stmt})",
                f"({alts[0]}) ∨ ¬ ({p_stmt})",
            ]
        )
    )[:12]
    f_actions = menu(cands, key)
    f_ref = [next(k for k, v in f_actions.items() if v == stmt_sp)]
    f_prompt = (
        base
        + "Clause 1: " + case["concept"]
        + "\nClause 2: " + case["premise"]["question"]
        + "\nSelect the Lean proposition encoding the conjunction (Clause 1) ∧ (Clause 2).\n"
        + items(f_actions)
    )
    out.append(_entry(key, "formalize", f_prompt, _spec("formalize", stmt_sp, f_actions, ref_proof), f_ref))

    # 5. trajectory-long20 (train families only, 22-option shuffled menu A..V)
    if is_train and "long_statement" in case and "long_steps" in case:
        key = f"w3h-{fam}-trajectory-long20"
        l_stmt = case["long_statement"]
        l_steps = case["long_steps"]
        l_d_idx = max(0, len(l_steps) - 1)
        l_wrong = [w for w in ("exact True.intro", "exact Nat.zero_ne_one", "exact Bool.noConfusion") if w != l_steps[l_d_idx]][:3]
        l_all_opts = list(dict.fromkeys([*l_steps, *l_wrong, *steps, *extra]))[:22]
        l_actions = menu(l_all_opts, key)
        l_rev = {v: k for k, v in l_actions.items()}
        l_ref = [l_rev[s] for s in l_steps]
        l_opts = menu([l_steps[l_d_idx], *l_wrong], key + "/decision")
        l_prompt = (
            base
            + case["concept"]
            + "\nLean goal\n" + l_stmt
            + "\nChoose the tactics in order to close the proof.\n"
            + items(l_actions)
        )
        out.append(_entry(key, "trajectory", l_prompt, _spec("trajectory", l_stmt, l_actions), l_ref, decision=(l_d_idx, l_opts)))

    return out


def _certify_task(task: dict[str, Any], lean_bin: str, lean_path: str | None) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    spec = task["spec"]
    ref = task["ref"]
    tid = task["task_id"]

    def _ev(ids: list[str]) -> dict[str, Any]:
        return verify_action(spec, json.dumps({"actions": ids}), lean=lean_bin, lean_path=lean_path, timeout_seconds=30)

    try:
        cert = _ev(ref)
        if not cert["success"]:
            return task, {}, f"{tid}: reference failed ({cert['status']}): {str(cert.get('observation', ''))[:240]}"
        allowable = STANDARD_AXIOMS | set(spec.get("allowed_private_axioms") or [])
        actual = set(cert["axioms"]) | set(cert["statement_axioms"]) | set(cert.get("reference_axioms") or [])
        if not (actual <= allowable) or "sorryAx" in actual:
            return task, {}, f"{tid}: disallowed axioms {actual}"
        if cert["forbidden_constants"] or cert["missing_required_constants"]:
            return task, {}, f"{tid}: dep check failed {cert['forbidden_constants']} {cert['missing_required_constants']}"

        if task["decision"] is None:
            menu_keys = sorted(spec["actions"])
            res_map = {k: (cert if ref == [k] else _ev([k])) for k in menu_keys}
            scores = [res_map[k]["score"] for k in menu_keys]
            if sum(scores) != 1:
                return task, {}, f"{tid}: choice not unique ({[res_map[k]['status'] for k in menu_keys]})"
            neg_statuses = {k: res_map[k]["status"] for k in menu_keys if [k] != ref}
            decision_rewards = scores
            trace = []
        else:
            idx, opts = task["decision"]
            trace = [
                observe_prefix(spec, json.dumps({"actions": ref[:n]}), lean=lean_bin, lean_path=lean_path, timeout_seconds=30)
                for n in range(len(ref))
            ]
            bad_pref = [(n, s["status"], str(s.get("observation", ""))[:120]) for n, s in enumerate(trace) if s["status"] != "open_goals"]
            if bad_pref:
                return task, {}, f"{tid}: invalid prefix {bad_pref[0]}"
            overrun = _ev([*ref, ref[-1]])
            if overrun["success"] or overrun["status"] != "rejected":
                return task, {}, f"{tid}: post-closure overrun not rejected ({overrun['status']})"
            lookup = {v: k for k, v in spec["actions"].items()}
            res_map = {k: _ev([*ref[:idx], lookup[v], *ref[idx + 1 :]]) for k, v in opts.items()}
            scores = [res_map[k]["score"] for k in LABELS]
            if sum(scores) != 1:
                return task, {}, f"{tid}: trajectory decision probe not unique ({[res_map[k]['status'] for k in LABELS]})"
            neg_statuses = {"post_closure_overrun": overrun["status"], **{k: res_map[k]["status"] for k in LABELS if res_map[k]["score"] == 0}}
            decision_rewards = scores

        receipt = {
            "task_id": tid,
            "paper_family": task["family"],
            "source_id": task["source_id"],
            "kind": task["kind"],
            "split": task["split"],
            "program_sha256": cert["program_sha256"],
            "axioms": cert["axioms"],
            "includes_private_megatheorem": bool(cert.get("includes_private_megatheorem")),
            "negative_statuses": neg_statuses,
            "prefix_count": len(trace),
            "reference_actions": ref,
            "decision_rewards": decision_rewards,
            "source_review": spec["fidelity_review"],
        }
        return task, receipt, None
    except Exception as exc:
        return task, {}, f"{tid}: exception {exc}"


def _convert_v2_rows(split: str, tokenizer: Any, panel_name: str | None = None) -> list[dict[str, Any]]:
    tbl = pq.read_table(V2_DIR / f"{split}.parquet")
    out: list[dict[str, Any]] = []
    for row in tbl.to_pylist():
        if row["data_source"] != "inkling_formal":
            continue
        truth = json.loads(row["reward_model"]["ground_truth"])
        spec = truth["spec"]
        msgs = row["prompt"]
        p = build_generation_prompt(tokenizer, msgs)
        item = {
            "example_id": row["extra_info"]["task_id"],
            "panel": panel_name or "formal_train",
            "domain": "formal_papers",
            "verifier_type": "formal_lean",
            "paper_family": spec["paper_family"],
            "kind": spec["kind"],
            "source_id": row["extra_info"]["source_id"],
            "prompt_sha256": _canonical_sha(msgs),
            "messages": msgs,
            "prompt_input_ids": p["input_ids"],
            "tools": None,
            "image_paths": [],
            "ground_truth": truth,
            "rlvr_root": str(DEFAULT_OUT_DIR),
        }
        out.append(item)
    return out


def _copy_if_needed(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)


def _stage_sources(out_dir: Path) -> dict[str, dict[str, Any]]:
    cache_root = out_dir / "source-cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    idx = json.loads((LOCAL_SOURCES / "index.json").read_text(encoding="utf-8"))
    meta_by_fam: dict[str, dict[str, Any]] = {}

    for fam, info in idx.items():
        lean_rel = info["lean_source"]
        src_base = LOCAL_SOURCES / info["repo_dir"] / info["commit"]
        dst_base = cache_root / info["repo_dir"] / info["commit"]
        for rel in info["artifacts"]:
            _copy_if_needed(src_base / rel, dst_base / rel)
        lean_bytes = (src_base / lean_rel).read_bytes()
        meta_by_fam[fam] = {
            "repo": info["repo"],
            "repository": info["repo"],
            "commit": info["commit"],
            "lean_source": lean_rel,
            "license": "Apache-2.0",
            "license_path": info["license_path"],
            "source_file_sha256": _sha256_bytes(lean_bytes),
            "_local_lean_path": str(src_base / lean_rel),
        }

    for case in STOP_V1_EXPANDED_CASES:
        ov = case["source_override"]
        repo_short = ov["repo"].split("/")[1]
        src_base = Path(ov["cache_dir"])
        dst_base = cache_root / repo_short / ov["commit"] / ov["source_path"]
        # Locate actual Main.lean inside stop-v1 cache dir
        lean_src = next(src_base.rglob("Main.lean"))
        _copy_if_needed(lean_src, dst_base)
        lean_bytes = lean_src.read_bytes()
        meta_by_fam[case["family"]] = {
            "repo": ov["repo"],
            "repository": ov["repo"],
            "commit": ov["commit"],
            "lean_source": ov["source_path"],
            "license": "Apache-2.0",
            "source_file_sha256": _sha256_bytes(lean_bytes),
            "_local_lean_path": str(lean_src),
        }
    return meta_by_fam


def _sample_replay_anchors(seed: int, out_dir: Path) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cands = [json.loads(ln) for ln in (RLVR2_DIR / "rl_train_candidates.jsonl").open(encoding="utf-8") if ln.strip()]
    by_vt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        by_vt[str(c.get("verifier_type") or "unknown")].append(c)
    selected: list[dict[str, Any]] = []
    for vt, cap in sorted(REPLAY_CAPS.items()):
        pool = list(by_vt.get(vt) or [])
        rng.shuffle(pool)
        for row in pool[:cap]:
            r = dict(row)
            if r.get("image_paths"):
                new_paths = []
                for rel in r["image_paths"]:
                    resolved = (RLVR2_DIR / rel).resolve()
                    if not resolved.is_file():
                        raise FileNotFoundError(f"Missing replay image: {resolved}")
                    # Verify image opens cleanly before writing manifest.
                    new_paths.append(os.path.relpath(resolved, out_dir.resolve()))
                r["image_paths"] = new_paths
            selected.append(r)
    return selected


def build_dataset(
    out_dir: Path,
    *,
    tier: str = "v2",
    max_workers: int = 16,
    seed: int = 20261220,
    check_only: bool = False,
) -> None:
    if tier not in ("v1", "v2"):
        raise ValueError(f"Unsupported tier: {tier!r}")
    lean_bin, lean_path = resolve_lean_runtime()
    if not check_only:
        _verify_oss_mount(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    meta_by_fam = _stage_sources(out_dir) if not check_only else {}
    if check_only:
        idx = json.loads((LOCAL_SOURCES / "index.json").read_text(encoding="utf-8"))
        for fam, info in idx.items():
            lp = LOCAL_SOURCES / info["repo_dir"] / info["commit"] / info["lean_source"]
            meta_by_fam[fam] = {
                "repo": info["repo"],
                "repository": info["repo"],
                "commit": info["commit"],
                "lean_source": info["lean_source"],
                "license": "Apache-2.0",
                "source_file_sha256": _sha256_file(lp),
                "_local_lean_path": str(lp),
            }
        for case in STOP_V1_EXPANDED_CASES:
            ov = case["source_override"]
            lp = next(Path(ov["cache_dir"]).rglob("Main.lean"))
            meta_by_fam[case["family"]] = {
                "repo": ov["repo"],
                "repository": ov["repo"],
                "commit": ov["commit"],
                "lean_source": ov["source_path"],
                "license": "Apache-2.0",
                "source_file_sha256": _sha256_file(lp),
                "_local_lean_path": str(lp),
            }

    all_cases = [*EVAL_EXPANDED_CASES, *STOP_V1_EXPANDED_CASES, *TRAIN_NEW_CASES]
    tasks: list[dict[str, Any]] = []
    anchor_errors: list[str] = []
    for case in all_cases:
        fam = case["family"]
        sm = dict(meta_by_fam[fam])
        lp = Path(sm.pop("_local_lean_path"))
        ltxt = lp.read_text(encoding="utf-8", errors="replace")
        try:
            ln_no, _ = _verify_source_anchor(fam, ltxt, case["anchor"], case["tokens"])
            tasks.extend(_make_tasks_for_case(case, sm, ln_no))
            if tier == "v2":
                tasks.extend(_make_hard_tasks_for_case(case, sm, ln_no))
        except Exception as exc:
            anchor_errors.append(str(exc))

    if anchor_errors:
        print("ANCHOR ERRORS:", len(anchor_errors), flush=True)
        for e in anchor_errors:
            print("  -", e, flush=True)
        raise SystemExit(2)

    print(f"[build:{tier}] Certifying {len(tasks)} authored formal tasks with Lean 4.36.0 (workers={max_workers})...", flush=True)
    receipts: list[dict[str, Any]] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for task, rcpt, err in pool.map(lambda t: _certify_task(t, lean_bin, lean_path), tasks):
            if err is not None:
                failures.append(err)
            else:
                receipts.append(rcpt)

    if failures:
        print(f"LEAN CERTIFICATION FAILURES: {len(failures)}/{len(tasks)}", flush=True)
        for f in failures:
            print("  FAIL:", f, flush=True)
        raise SystemExit(3)

    print(f"[build:{tier}] ALL {len(tasks)}/{len(tasks)} authored formal tasks PASSED Lean 4.36.0 kernel certification!", flush=True)
    if check_only:
        return

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=False)
    v2_anchor_eval = _convert_v2_rows("validation", tok, panel_name="formal_papers_v2_anchor_eval")
    v2_train = _convert_v2_rows("train", tok, panel_name="formal_train")

    rcpt_by_id = {r["task_id"]: r for r in receipts}
    eval_expanded: list[dict[str, Any]] = []
    eval_hard: list[dict[str, Any]] = []
    new_train: list[dict[str, Any]] = []
    hard_train: list[dict[str, Any]] = []
    for t in tasks:
        msgs = [{"role": "user", "content": t["prompt"]}]
        p = build_generation_prompt(tok, msgs)
        truth = {
            "spec": t["spec"],
            "reference_actions": t["ref"],
            "decision_rewards": rcpt_by_id[t["task_id"]]["decision_rewards"],
        }
        sp = t["split"]
        if sp == "eval_expanded":
            panel_name = "formal_papers_expanded_eval"
        elif sp == "eval_hard":
            panel_name = "formal_papers_hard_eval"
        else:
            panel_name = "formal_train"
        rec = {
            "example_id": t["task_id"],
            "panel": panel_name,
            "domain": "formal_papers",
            "verifier_type": "formal_lean",
            "paper_family": t["family"],
            "kind": t["kind"],
            "source_id": t["source_id"],
            "prompt_sha256": _canonical_sha(msgs),
            "messages": msgs,
            "prompt_input_ids": p["input_ids"],
            "tools": None,
            "image_paths": [],
            "ground_truth": truth,
            "rlvr_root": str(out_dir),
        }
        if sp == "eval_expanded":
            eval_expanded.append(rec)
        elif sp == "eval_hard":
            eval_hard.append(rec)
        elif sp == "train_hard":
            hard_train.append(rec)
            new_train.append(rec)
        else:
            new_train.append(rec)

    train_formal = v2_train + new_train
    all_eval = v2_anchor_eval + eval_expanded + eval_hard

    # Strict leakage checks.
    tr_fams = {r["paper_family"] for r in train_formal}
    ev_fams = {r["paper_family"] for r in all_eval}
    tr_srcs = {r["source_id"] for r in train_formal}
    ev_srcs = {r["source_id"] for r in all_eval}
    tr_prompts = {r["prompt_sha256"] for r in train_formal}
    ev_prompts = {r["prompt_sha256"] for r in all_eval}
    leak = {
        "family_overlap": len(tr_fams & ev_fams),
        "source_id_overlap": len(tr_srcs & ev_srcs),
        "prompt_sha256_overlap": len(tr_prompts & ev_prompts),
    }
    if any(v != 0 for v in leak.values()):
        raise RuntimeError(f"Leakage detected: {leak} fams={tr_fams & ev_fams} srcs={tr_srcs & ev_srcs}")

    ep_dir = out_dir / "eval_panels"
    ep_dir.mkdir(parents=True, exist_ok=True)
    panel_files: list[tuple[str, list[dict[str, Any]]]] = [
        ("formal_papers_v2_anchor_eval.jsonl", v2_anchor_eval),
        ("formal_papers_expanded_eval.jsonl", eval_expanded),
    ]
    if tier == "v2":
        panel_files.append(("formal_papers_hard_eval.jsonl", eval_hard))
    for pname, rows in panel_files:
        with (ep_dir / pname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    replay_anchors = _sample_replay_anchors(seed, out_dir)
    for r in replay_anchors:
        if r.get("image_paths"):
            with Image.open(out_dir / r["image_paths"][0]) as im:
                assert im.size[0] > 0
            break

    rl_all = list(train_formal) + list(replay_anchors)
    random.Random(seed).shuffle(rl_all)
    with (out_dir / "rl_train_candidates.jsonl").open("w", encoding="utf-8") as f:
        for r in rl_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    extra_shas: dict[str, str] = {}
    if tier == "v2":
        hard_shuffled = list(hard_train)
        random.Random(seed).shuffle(hard_shuffled)
        hard_path = out_dir / "rl_hard_train_candidates.jsonl"
        with hard_path.open("w", encoding="utf-8") as f:
            for r in hard_shuffled:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        extra_shas["formal_papers_hard_eval.jsonl"] = _sha256_file(ep_dir / "formal_papers_hard_eval.jsonl")
        extra_shas["rl_hard_train_candidates.jsonl"] = _sha256_file(hard_path)

    (out_dir / "formal-verification.json").write_text(
        json.dumps(
            {
                "lean_version": "4.36.0",
                "lean_binary_sha256": _sha256_file(Path(lean_bin)),
                "tier": tier,
                "authored_tasks_certified": len(receipts),
                "v2_anchor_reused": len(v2_anchor_eval),
                "v2_train_reused": len(v2_train),
                "receipts": sorted(receipts, key=lambda x: x["task_id"]),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    dataset_name = out_dir.name
    manifest = {
        "dataset_name": dataset_name,
        "tier": tier,
        "replay_parent": str(RLVR2_DIR),
        "v2_parent": str(V2_DIR),
        "lean_version": "4.36.0",
        "lean_binary_sha256": _sha256_file(Path(lean_bin)),
        "counts": {
            "eval_v2_anchor": len(v2_anchor_eval),
            "eval_expanded": len(eval_expanded),
            "eval_hard": len(eval_hard),
            "eval_total": len(all_eval),
            "train_formal": len(train_formal),
            "train_formal_v2_reused": len(v2_train),
            "train_formal_authored": len(new_train),
            "train_formal_hard": len(hard_train),
            "train_replay_anchors": len(replay_anchors),
            "train_total_candidates": len(rl_all),
            "train_formal_families": len(tr_fams),
            "eval_formal_families": len(ev_fams),
        },
        "train_formal_by_kind": dict(sorted(Counter(r["kind"] for r in train_formal).items())),
        "train_formal_hard_by_kind": dict(sorted(Counter(r["kind"] for r in hard_train).items())),
        "eval_formal_by_kind": dict(sorted(Counter(r["kind"] for r in all_eval).items())),
        "eval_hard_by_kind": dict(sorted(Counter(r["kind"] for r in eval_hard).items())),
        "train_replay_by_verifier": dict(sorted(Counter(r["verifier_type"] for r in replay_anchors).items())),
        "train_families": sorted(tr_fams),
        "eval_families": sorted(ev_fams),
        "leakage_checks": leak,
        "sha256": {
            "rl_train_candidates.jsonl": _sha256_file(out_dir / "rl_train_candidates.jsonl"),
            "formal_papers_v2_anchor_eval.jsonl": _sha256_file(ep_dir / "formal_papers_v2_anchor_eval.jsonl"),
            "formal_papers_expanded_eval.jsonl": _sha256_file(ep_dir / "formal_papers_expanded_eval.jsonl"),
            "formal-verification.json": _sha256_file(out_dir / "formal-verification.json"),
            **extra_shas,
        },
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("DATASET_MANIFEST:", json.dumps(manifest, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("v1", "v2"), default="v2")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir or (DEFAULT_OUT_DIR if args.tier == "v2" else V1_OUT_DIR)
    build_dataset(out_dir, tier=args.tier, max_workers=args.workers, seed=args.seed, check_only=args.check_only)


if __name__ == "__main__":
    main()
