"""CPU tests for the audited capability ladder.

Run from the audit directory:
    PYTHONPATH=source /opt/venv/bin/python3 -m pytest tests -q
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

import archlab.evaluation.inkling_capability_ladder as ladder
from archlab.data.inkling_posttrain_data import INKLING_EOS_ID, build_generation_prompt
from archlab.evaluation.inkling_capability_ladder import (
    GenParams,
    MemoryModel,
    plan_generation_buckets,
    resolve_gen_params,
    score_eval_item,
    summarize_records,
)
from archlab.evaluation.inkling_verifiers import (
    RUN_PYTHON_TOOL_SPEC,
    verify_docmatix_qa,
    verify_docmatix_qa_v2,
)
from archlab.evaluation.inkling_workplace_env import WorkplaceEpisode, workplace_state_match

AUDIT_DIR = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = Path("/mnt/oss/models/Inkling-2-Mini")
CAMPAIGN = Path("/mnt/nas/evergreen/arch/results/inkling-2-mini-posttrain-20261216")
WORKPLACE_PANEL_FILE = Path(
    "/mnt/oss/evergreen/arch/datasets/inkling-2-mini-math-mm-tools-rlvr-v1/eval_panels/workplace_27tool_eval.jsonl"
)
EOS = "<|content_model_end_sampling|>"
needs_tokenizer = pytest.mark.skipif(not TOKENIZER_DIR.is_dir(), reason="official tokenizer not mounted")
needs_campaign = pytest.mark.skipif(not (CAMPAIGN / "eval_step0_base/per_item.jsonl").is_file(), reason="campaign records not present")


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=False)


def _load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8")]


# --- summary -----------------------------------------------------------------------------------


@needs_campaign
@pytest.mark.parametrize("eval_dir", ["eval_step0_base", "eval_cispo_upd48_full", "eval_cispo_upd48_fast"])
def test_summary_reproduces_campaign_numbers(eval_dir: str) -> None:
    """The new summary must report the same original numbers for the records the campaign produced."""
    stored = json.loads((CAMPAIGN / eval_dir / "summary.json").read_text())
    baseline = None if eval_dir == "eval_step0_base" else CAMPAIGN / "eval_step0_base/per_item.jsonl"
    fresh = summarize_records(_load(CAMPAIGN / eval_dir / "per_item.jsonl"), baseline_per_item_path=baseline)
    assert fresh["macros"] == stored["macros"]
    assert fresh["global_health"] == stored["global_health"]
    for name, panel in stored["panels"].items():
        assert {k: fresh["panels"][name][k] for k in panel} == panel
    for key in ("matched_baseline_macros", "matched_baseline_health", "paired_bootstrap_ci"):
        assert fresh.get(key) == stored.get(key)


def _rec(panel: str, passed: bool, tokens: int, *, truncated: bool = False, budget: int = 4096) -> dict:
    return {
        "example_id": f"{panel}_{tokens}_{passed}",
        "panel": panel,
        "domain": "math",
        "verifier_type": "math",
        "score": float(passed),
        "passed": passed,
        "reason": "",
        "details": {},
        "gen_tokens": tokens,
        "model_tokens": tokens,
        "max_new_tokens": budget,
        "health": {"truncated": truncated, "parse_failed": False, "repetition_loop": False},
    }


def test_summary_splits_finished_from_truncated(tmp_path: Path) -> None:
    recs = [
        _rec("aime25", True, 600),
        _rec("aime25", True, 3000),
        _rec("aime25", False, 900),
        _rec("aime25", False, 4096, truncated=True),
    ]
    panel = summarize_records(recs)["panels"]["aime25"]
    assert panel["accuracy"] == 0.5
    assert panel["n_finished"] == 3
    assert panel["accuracy_given_finished"] == pytest.approx(2 / 3, abs=1e-6)
    assert panel["tokens_per_correct"] == pytest.approx((600 + 3000 + 900 + 4096) / 2)
    curve = panel["complete_accuracy_at_budget"]
    assert curve["512"] == 0.0 and curve["1024"] == 0.25 and curve["1536"] == 0.25 and curve["4096"] == 0.5
    assert "6144" not in curve  # nothing is known beyond the budget that was run

    base = [dict(r, score=0.0, passed=False) for r in recs]
    base_path = tmp_path / "base.jsonl"
    base_path.write_text("".join(json.dumps(r) + "\n" for r in base), encoding="utf-8")
    summary = summarize_records(recs, baseline_per_item_path=base_path)
    assert summary["baseline_panel_headroom"]["aime25"] == {"baseline_accuracy": 0.0, "state": "floor"}
    assert summary["macros"]["math_macro"] == 0.5
    assert summary["open_panel_macros"]["math_macro"] is None


# --- bucket planning ---------------------------------------------------------------------------


def _item(idx: int, prompt_len: int, panel: str = "gsm8k", **extra) -> dict:
    return {"example_id": f"{panel}_{idx}", "panel": panel, "verifier_type": "math", "prompt_input_ids": [1] * prompt_len, **extra}


def test_default_buckets_match_original_length_classes() -> None:
    items = [_item(i, n) for i, n in enumerate([40, 900, 1024, 1025, 2560, 2561, 5500, 70])]
    default = GenParams()
    buckets = plan_generation_buckets(items, lambda it: resolve_gen_params(it, default), batch_size=256, max_seq_len=4096)
    assert [[len(it["prompt_input_ids"]) for it in b["items"]] for b in buckets] == [[40, 70, 900, 1024], [1025, 2560], [2561, 5500]]
    assert [b["seq_len"] for b in buckets] == [1024 + 1536 + 96, 2560 + 1536 + 96, 5500 + 1536 + 96]
    short_only = plan_generation_buckets(items[:1], lambda it: default, batch_size=256, max_seq_len=4096)
    assert short_only[0]["seq_len"] == 2048  # the original floor for short prompts
    assert [b["batch"] for b in buckets] == [4, 2, 2]
    many = [_item(i, 50) for i in range(600)]
    assert plan_generation_buckets(many, lambda it: default, batch_size=256, max_seq_len=4096)[0]["batch"] == 256
    assert plan_generation_buckets(many, lambda it: default, batch_size=64, max_seq_len=4096)[0]["batch"] == 64


def test_per_item_budget_overrides_panel_budget() -> None:
    default = GenParams()
    assert resolve_gen_params(_item(0, 10), default, {"gsm8k": 4096}).max_new_tokens == 4096
    item = _item(1, 10, max_new_tokens=8192)
    assert resolve_gen_params(item, default, {"gsm8k": 4096}) == GenParams(8192, 8192, 512, 3)
    workplace = GenParams(1536, 8192, 1536, 5)
    assert resolve_gen_params({**item, "verifier_type": "workplace_env"}, default, None, workplace) is workplace


def test_memory_model_gives_one_bucket_per_budget() -> None:
    items = [_item(i, n) for i, n in enumerate([40, 900, 3000])] + [_item(9, 200, panel="aime25")]
    default = GenParams()
    mem = MemoryModel(budget_gib=10.0, slot_gib=0.5, token_kib=512.0)
    buckets = plan_generation_buckets(
        items,
        lambda it: resolve_gen_params(it, default, {"aime25": 8192}),
        batch_size=256,
        max_seq_len=4096,
        memory_model=mem,
    )
    assert [(b["params"].max_new_tokens, len(b["items"]), b["seq_len"]) for b in buckets] == [
        (1536, 3, 3000 + 1536 + 96),
        (8192, 1, 200 + 8192 + 96),
    ]
    assert mem.max_batch(4632) == int(10.0 / (0.5 + 4632 * 512 / 1024 / 1024))
    # 600 items that fit 256 at a time run as three equal waves rather than 256 + 256 + 88.
    big = MemoryModel(budget_gib=256 * 0.6, slot_gib=0.5, token_kib=0.1 * 1024 * 1024 / 1682)
    many = [_item(i, 50) for i in range(600)]
    assert plan_generation_buckets(many, lambda it: default, batch_size=512, max_seq_len=4096, memory_model=big)[0]["batch"] == 200


# --- graders -----------------------------------------------------------------------------------


def test_docmatix_v2_accepts_concise_answers_and_rejects_wrong_ones() -> None:
    question = "What is the name of the artist?\nAnswer concisely based strictly on the document."
    ref = "The name of the artist is Kathy Bradshaw."
    assert not verify_docmatix_qa("Kathy Bradshaw", ref).passed  # the original grader rejects the concise answer
    ok = verify_docmatix_qa_v2("Kathy Bradshaw", ref, question)
    assert ok.passed and ok.reason == "docmatix_key_recall_pass" and ok.details["key_recall"] == 1.0
    assert verify_docmatix_qa_v2(ref, ref, question).reason == "docmatix_em"
    assert not verify_docmatix_qa_v2("John Smith", ref, question).passed
    assert not verify_docmatix_qa_v2("Bradshaw Gallery", ref, question).passed
    assert not verify_docmatix_qa_v2("", ref, question).passed

    addr_q = "Where is the address for in-person services mentioned in the document?"
    addr_ref = "The address for in-person services is 333 Park Ave, Plainfield, NJ 07060."
    assert verify_docmatix_qa_v2("333 Park Ave, Plainfield, NJ 07060", addr_ref, addr_q).passed
    wrong_zip = verify_docmatix_qa_v2("333 Park Ave, Plainfield, NJ 07061", addr_ref, addr_q)
    assert not wrong_zip.passed and wrong_zip.details["numeric_ok"] is False

    yes_ref = "Yes, the document mentions a refund policy."
    yes_q = "Does the document mention a refund policy?"
    assert verify_docmatix_qa_v2("Yes.", yes_ref, yes_q).passed
    assert not verify_docmatix_qa_v2("No.", yes_ref, yes_q).passed
    dump = " ".join(["filler"] * 200) + " Kathy Bradshaw"
    assert not verify_docmatix_qa_v2(dump, ref, question).passed


def test_docmatix_item_records_both_graders() -> None:
    item = {
        "verifier_type": "docmatix_qa",
        "ground_truth": "The name of the artist is Kathy Bradshaw.",
        "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is the name of the artist?"}]}],
    }
    raw = f"<|message_model|><|content_text|>Kathy Bradshaw<|end_message|>{EOS}"
    v1, _ = score_eval_item(item, raw)
    assert not v1.passed and v1.details["v2_passed"] is True and v1.details["v1_passed"] is False
    v2, _ = score_eval_item(item, raw, docmatix_grader="v2")
    assert v2.passed


@pytest.fixture(scope="module")
def workplace_rows() -> list[dict]:
    if not WORKPLACE_PANEL_FILE.is_file():
        pytest.skip("workplace panel not mounted")
    return _load(WORKPLACE_PANEL_FILE)


def _as_parsed(calls: list[dict]) -> list[dict]:
    return [{"name": c["name"], "arguments": json.loads(c["arguments"]), "valid_json": True} for c in calls]


def test_workplace_reference_calls_reach_the_reference_state(workplace_rows: list[dict]) -> None:
    rows = workplace_rows[:40]
    assert all(workplace_state_match(_as_parsed(r["ground_truth"]), r["ground_truth"]) for r in rows)
    changing = [r for r in rows if not workplace_state_match([], r["ground_truth"])]
    assert len(changing) >= 30  # doing nothing is wrong for almost every task
    lookup = {"name": "company_directory_find_email_address", "arguments": {"name": "fatima"}, "valid_json": True}
    row = changing[0]
    # Read-only lookups before the right calls do not change the grade; a malformed call is ignored.
    assert workplace_state_match([lookup, *_as_parsed(row["ground_truth"])], row["ground_truth"])
    broken = {"name": "email_delete_email", "arguments": {}, "raw": "{", "valid_json": False}
    assert workplace_state_match([broken, *_as_parsed(row["ground_truth"])], row["ground_truth"])
    assert not workplace_state_match([lookup], row["ground_truth"])


def test_workplace_episode_returns_results_and_errors() -> None:
    ep = WorkplaceEpisode()
    name, text, is_err = ep.execute({"name": "company_directory_find_email_address", "arguments": {"name": "fatima"}, "valid_json": True})
    assert (name, is_err) == ("company_directory_find_email_address", False)
    assert json.loads(text) == {"output": ["fatima.khan@atlas.com"]}
    _, text, is_err = ep.execute({"name": "no_such_tool", "arguments": {}, "valid_json": True})
    assert is_err and text.startswith("Error executing tool 'no_such_tool'")
    _, text, is_err = ep.execute({"name": "email_search_emails", "arguments": {"bogus": 1}, "valid_json": True})
    assert is_err and "bogus" in text
    assert ep.tool_errors == 2 and ep.calls == 3
    short = WorkplaceEpisode(max_result_chars=200)
    _, text, _ = short.execute({"name": "email_search_emails", "arguments": {"query": "update"}, "valid_json": True})
    assert text.endswith("...[truncated]") and len(text) < 240


# --- generation loop with a scripted engine ------------------------------------------------------


class ScriptedEngine:
    """Stands in for the decode engine: every prompt maps to a list of assistant turns (token ids)."""

    scripts: dict[tuple[int, ...], list[list[int]]] = {}
    vocab = 200_064
    fed: list[list[int]] = []
    instances: list[ScriptedEngine] = []

    def __init__(self, model, *, batch_size: int, schedule) -> None:
        self.batch_size = batch_size
        self.max_seq_len = schedule.max_seq_len
        self.slot_pos = torch.zeros((batch_size,), dtype=torch.int32)
        self.state: list[dict | None] = [None] * batch_size
        ScriptedEngine.instances.append(self)

    def reset(self) -> None:
        self.slot_pos.zero_()
        self.state = [None] * self.batch_size

    def close(self) -> None:
        pass

    def _logits(self, rows: list[int | None]) -> torch.Tensor:
        out = torch.zeros((len(rows), 1, self.vocab))
        for i, tok in enumerate(rows):
            if tok is not None:
                out[i, 0, tok] = 1.0
        return out

    @staticmethod
    def _next(st: dict) -> int:
        turn = st["turns"][st["turn"]] if st["turn"] < len(st["turns"]) else [INKLING_EOS_ID]
        tok = turn[st["pos"]] if st["pos"] < len(turn) else turn[-1]  # a turn without EOS repeats its last token
        st["pos"] += 1
        return tok

    def prefill(self, inp, pixel_values=None, image_grid_thw=None) -> torch.Tensor:
        key = tuple(inp[0].tolist())
        self.state[0] = {"turns": self.scripts[key], "turn": 0, "pos": 0}
        self.slot_pos[0] = len(key)
        return self._logits([self._next(self.state[0])])

    def prefill_slots_from_single(self, single, slots) -> None:
        for s in slots:
            self.state[s] = dict(single.state[0])
            self.slot_pos[s] = single.slot_pos[0]

    def copy_slot_to_single(self, src_slot, single) -> None:
        single.state[0] = dict(self.state[src_slot])
        single.slot_pos[0] = self.slot_pos[src_slot]

    def advance_single_tokens(self, token_ids, *, chunk_size: int = 8) -> torch.Tensor:
        ScriptedEngine.fed.append(list(token_ids))
        st = self.state[0]
        st["turn"] += 1
        st["pos"] = 0
        self.slot_pos[0] += len(token_ids)
        assert int(self.slot_pos[0]) <= self.max_seq_len
        return self._logits([self._next(st)])

    def decode_step(self, token_ids, *, active_mask=None) -> torch.Tensor:
        rows: list[int | None] = []
        for s in range(self.batch_size):
            if active_mask is not None and bool(active_mask[s]) and self.state[s] is not None:
                self.slot_pos[s] += 1
                assert int(self.slot_pos[s]) <= self.max_seq_len
                rows.append(self._next(self.state[s]))
            else:
                rows.append(None)
        return self._logits(rows)


def _generate(monkeypatch, tokenizer, items_and_turns, **kwargs) -> dict[str, dict]:
    ScriptedEngine.scripts, ScriptedEngine.fed, ScriptedEngine.instances = {}, [], []
    items = []
    for item, turns in items_and_turns:
        ScriptedEngine.scripts[tuple(item["prompt_input_ids"])] = [tokenizer.encode(t, add_special_tokens=False) for t in turns]
        items.append(item)
    monkeypatch.setattr(ladder, "Inkling2DecodeEngine", ScriptedEngine)
    params = dict(batch_size=8, max_seq_len=4096, max_new_tokens=64, max_tool_turns=3)
    params.update(kwargs)
    recs = ladder._run_batch_generation(types.SimpleNamespace(config=None), tokenizer, items, device=torch.device("cpu"), **params)
    assert len(recs) == len(items)
    return {r["example_id"]: r for r in recs}


def _math_item(tokenizer, idx: int, question: str, answer: str, *, tir: bool = False, panel: str = "gsm8k") -> dict:
    tools = [RUN_PYTHON_TOOL_SPEC] if tir else None
    prompt = build_generation_prompt(tokenizer, [{"role": "user", "content": question}], tools=tools)
    return {
        "example_id": f"{panel}_{idx}",
        "panel": panel,
        "domain": "math",
        "verifier_type": "math",
        "prompt_input_ids": prompt["input_ids"],
        "tools": tools,
        "image_paths": [],
        "ground_truth": answer,
    }


@needs_tokenizer
def test_generation_records_budgets_and_raw_output(monkeypatch, tokenizer) -> None:
    answer = f"<|message_model|><|content_text|>\\boxed{{4}}<|end_message|>{EOS}"
    rambling = "<|message_model|><|content_thinking|>" + "alpha beta gamma " * 40  # longer than the short budget
    tool_turn = (
        '<|message_model|>run_python<|content_invoke_tool_json|>{"name":"run_python","args":{"code":"print(6*7)"}}<|end_message|>'
        + EOS
    )
    final_turn = f"<|message_model|><|content_text|>\\boxed{{42}}<|end_message|>{EOS}"
    recs = _generate(
        monkeypatch,
        tokenizer,
        [
            (_math_item(tokenizer, 0, "What is 2+2?", "4"), [answer]),
            (_math_item(tokenizer, 1, "What is 2+3?", "5"), [rambling]),
            (_math_item(tokenizer, 2, "What is 6*7?", "42", tir=True, panel="math_tir"), [tool_turn, final_turn]),
            (_math_item(tokenizer, 3, "What is 1+3?", "4", panel="aime25"), [rambling + "<|end_message|>" + answer]),
        ],
        max_new_tokens=48,
        panel_max_new_tokens={"aime25": 256},
    )
    def n_tok(text):
        return len(tokenizer.encode(text, add_special_tokens=False))
    assert n_tok(tool_turn) < 48 < n_tok(rambling) < 240
    done = recs["gsm8k_0"]
    assert done["passed"] and not done["health"]["truncated"] and done["turns"] == 1
    assert done["raw_output"] == answer and done["final_text"] == "\\boxed{4}"
    assert done["gen_tokens"] == done["model_tokens"] == len(tokenizer.encode(answer, add_special_tokens=False))
    assert done["max_new_tokens"] == 48 and done["prompt_tokens"] > 0

    cut = recs["gsm8k_1"]
    assert not cut["passed"] and cut["health"]["truncated"] and cut["gen_tokens"] == 48

    tir = recs["math_tir_2"]
    assert tir["passed"] and tir["turns"] == 2 and tir["health"]["tool_calls"] == 1
    assert "<|message_tool|>run_python<|content_text|>42<|end_message|>" in tir["raw_output"]
    assert tir["gen_tokens"] > tir["model_tokens"]  # the tool response is not the model's output

    # The same rambling answer finishes when its panel gets a larger budget.
    long_budget = recs["aime25_3"]
    assert long_budget["passed"] and long_budget["max_new_tokens"] == 256 and 48 < long_budget["gen_tokens"] <= 256


def _workplace_item(tokenizer, row: dict, mode: str) -> dict:
    prompt = build_generation_prompt(tokenizer, [{"role": "user", "content": "task " + row["example_id"]}])
    return {
        "example_id": row["example_id"],
        "panel": "workplace_27tool_eval",
        "domain": "tool_use",
        "verifier_type": "workplace_env" if mode == "env" else "function_call",
        "prompt_input_ids": prompt["input_ids"],
        "tools": row["tools"],
        "image_paths": [],
        "ground_truth": row["ground_truth"],
    }


def _call_text(name: str, args: dict) -> str:
    return f'<|message_model|>{name}<|content_invoke_tool_json|>{json.dumps({"name": name, "args": args})}<|end_message|>'


@needs_tokenizer
def test_workplace_env_runs_lookup_then_action(monkeypatch, tokenizer, workplace_rows: list[dict]) -> None:
    row = next(r for r in workplace_rows if len(r["ground_truth"]) == 1 and not workplace_state_match([], r["ground_truth"]))
    gt = row["ground_truth"][0]
    lookup = _call_text("company_directory_find_email_address", {"name": "fatima"}) + EOS
    action = _call_text(gt["name"], json.loads(gt["arguments"])) + EOS
    done = f"<|message_model|><|content_text|>Done.<|end_message|>{EOS}"
    wp = GenParams(max_new_tokens=256, seq_budget=2048, tool_turn_max_new_tokens=256, max_tool_turns=5)

    env_rec = _generate(monkeypatch, tokenizer, [(_workplace_item(tokenizer, row, "env"), [lookup, action, done])], workplace_params=wp)[
        row["example_id"]
    ]
    assert env_rec["passed"] and env_rec["reason"] == "env_state_match" and env_rec["turns"] == 3
    assert env_rec["details"]["single_turn_exact"] is False  # the original grader fails the lookup-first trajectory
    assert env_rec["details"]["n_calls"] == 2 and env_rec["final_text"] == "Done."
    assert '<|message_tool|>company_directory_find_email_address<|content_text|>{"output": ["fatima.khan@atlas.com"]}' in env_rec["raw_output"]
    assert not env_rec["health"]["truncated"] and env_rec["seq_budget"] == 2048
    assert len(ScriptedEngine.fed) == 2  # one tool response block per executed turn

    # The same transcript start under the original protocol: one turn, graded by exact final calls.
    v1_rec = _generate(monkeypatch, tokenizer, [(_workplace_item(tokenizer, row, "single_turn"), [lookup, action, done])])[row["example_id"]]
    assert not v1_rec["passed"] and v1_rec["reason"] == "tool_name_mismatch" and v1_rec["turns"] == 1
    assert ScriptedEngine.fed == []

    # Six model steps at most: a model that only ever looks things up stops after the sixth turn.
    looping = _generate(monkeypatch, tokenizer, [(_workplace_item(tokenizer, row, "env"), [lookup] * 9)], workplace_params=wp)[row["example_id"]]
    assert looping["turns"] == 6 and not looping["passed"] and looping["details"]["n_calls"] == 6


def test_check_graders_stops_when_symbolic_grader_cannot_run(monkeypatch) -> None:
    """A missing math_verify must stop the run; the math grader would otherwise return failures."""
    import archlab.evaluation.inkling_verifiers as verifiers

    def broken(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'math_verify'")

    monkeypatch.setattr(verifiers, "math_reward", broken)
    with pytest.raises(RuntimeError, match="symbolic math grader"):
        ladder.check_graders()
