from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from archlab.data.inkling_posttrain_data import (
    INKLING_EOS_ID,
    INKLING_IMAGE_PLACEHOLDER_ID,
    INKLING_MODEL_ID,
    build_generation_prompt,
    build_tool_response_tokens,
    canonicalize_tool_calls_in_messages,
    expand_image_placeholders,
    render_sft_conversation,
)
from archlab.evaluation.inkling_capability_ladder import score_eval_item, summarize_records
from archlab.evaluation.inkling_verifiers import (
    RUN_PYTHON_TOOL_SPEC,
    execute_sandboxed_python,
    parse_inkling_response,
    verify_chart_visual_math,
    verify_docmatix_qa,
    verify_function_call,
    verify_ifeval_light,
    verify_inkling_math,
    verify_mbpp_code,
    verify_multiple_choice,
    verify_visual_arc_grid,
)

MODEL_DIR = Path(os.environ.get("ARCHLAB_MODEL_PATH", "__missing__"))


def test_canonicalize_and_expand_image_placeholders() -> None:
    msgs = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Compute."}]},
        {
            "role": "assistant",
            "reasoning_content": "Let me check",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_python", "arguments": '{"code": "print(6*7)"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "42\n"},
        {"role": "assistant", "content": r"\boxed{42}"},
    ]
    canon = canonicalize_tool_calls_in_messages(msgs)
    assert isinstance(canon[1]["tool_calls"][0]["function"]["arguments"], dict)
    assert canon[2]["name"] == "run_python"

    ids = [10, INKLING_IMAGE_PLACEHOLDER_ID, 20, 30, INKLING_IMAGE_PLACEHOLDER_ID, 40]
    mask = [0, 0, 0, 1, 0, 1]
    exp_ids, exp_mask = expand_image_placeholders(ids, [3, 2], loss_mask=mask)
    assert exp_ids == [
        10,
        INKLING_IMAGE_PLACEHOLDER_ID,
        INKLING_IMAGE_PLACEHOLDER_ID,
        INKLING_IMAGE_PLACEHOLDER_ID,
        20,
        30,
        INKLING_IMAGE_PLACEHOLDER_ID,
        INKLING_IMAGE_PLACEHOLDER_ID,
        40,
    ]
    assert exp_mask == [0, 0, 0, 0, 0, 1, 0, 0, 1]

    with pytest.raises(ValueError):
        expand_image_placeholders(ids, [3])


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="model not available")
def test_render_sft_conversation_with_official_tokenizer() -> None:
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=False)
    msgs = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Count and double."}]},
        {
            "role": "assistant",
            "reasoning_content": "Call python.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_python", "arguments": '{"code": "print(14)"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "14\n"},
        {"role": "assistant", "reasoning_content": "Done.", "content": r"\boxed{14}"},
    ]
    rendered = render_sft_conversation(
        tok,
        msgs,
        tools=[RUN_PYTHON_TOOL_SPEC],
        image_token_counts=[6],
        max_seq_len=4096,
    )
    ids = rendered["input_ids"]
    mask = rendered["loss_mask"]
    assert len(ids) == len(mask)
    assert not rendered["over_budget"]
    assert ids.count(INKLING_IMAGE_PLACEHOLDER_ID) == 6
    for idx, tid in enumerate(ids):
        if tid == INKLING_IMAGE_PLACEHOLDER_ID:
            assert mask[idx] == 0
    # Assistant turns use <|message_model|> per thinking/tool/text block and <|content_model_end_sampling|> at turn end
    assert ids.count(INKLING_MODEL_ID) == 4
    assert ids.count(INKLING_EOS_ID) == 2
    for idx, tid in enumerate(ids):
        if tid in (INKLING_MODEL_ID, INKLING_EOS_ID):
            assert mask[idx] == 1

    prompt = build_generation_prompt(
        tok,
        [msgs[0]],
        tools=[RUN_PYTHON_TOOL_SPEC],
        image_token_counts=[6],
    )
    assert prompt["input_ids"].count(INKLING_IMAGE_PLACEHOLDER_ID) == 6

    tresp = build_tool_response_tokens(tok, "run_python", "14\n", is_error=False)
    decoded_tresp = tok.decode(tresp, skip_special_tokens=False)
    assert decoded_tresp == "<|message_tool|>run_python<|content_text|>14\n<|end_message|>"


def test_parse_inkling_response_and_loop_detection() -> None:
    raw = (
        "<|message_model|><|content_thinking|>Let us run Python.<|end_message|>"
        '<|message_model|>run_python<|content_invoke_tool_json|>{"name":"run_python","args":{"code":"print(2+2)"}}<|end_message|>'
        "<|message_model|><|content_text|>The answer is \\boxed{4}.<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    parsed = parse_inkling_response(raw)
    assert parsed.clean_eos
    assert not parsed.truncated
    assert not parsed.has_unclosed_thinking
    assert not parsed.invalid_tool_json
    assert not parsed.has_repetition_loop
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["name"] == "run_python"
    assert parsed.tool_calls[0]["arguments"] == {"code": "print(2+2)"}
    assert r"\boxed{4}" in parsed.final_text

    trunc = parse_inkling_response("<|message_model|><|content_thinking|>still thinking")
    assert trunc.truncated and trunc.has_unclosed_thinking and not trunc.clean_eos

    rep_text = "x " * 10 + ("The quick brown fox jumps over 123456. " * 6)
    assert parse_inkling_response(rep_text).has_repetition_loop


def test_parse_multiturn_inkling_tool_trajectory(tmp_path: Path) -> None:
    multi_turn_raw = (
        "<|message_model|><|content_thinking|>Turn 1 thinking.<|end_message|>"
        '<|message_model|>run_python<|content_invoke_tool_json|>{"name":"run_python","args":{"code":"print(1641)"}}<|end_message|>'
        "<|content_model_end_sampling|>"
        "<|message_tool|>run_python<|content_text|>1641\n<|end_message|>"
        "<|message_model|><|content_thinking|>Turn 2 verifies result.<|end_message|>"
        "<|message_model|><|content_text|>\\boxed{1641}<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    parsed = parse_inkling_response(multi_turn_raw)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["name"] == "run_python"
    assert parsed.final_text == r"\boxed{1641}"
    assert parsed.clean_eos is True
    assert parsed.truncated is False
    assert parsed.has_unclosed_thinking is False
    assert verify_inkling_math(parsed.final_text, "1641").passed is True

    vr, health = score_eval_item({"verifier_type": "math_tir", "ground_truth": "1641"}, multi_turn_raw)
    assert vr.passed is True
    assert health["tool_calls"] == 1
    assert health["truncated"] is False

    turn2_trunc_raw = (
        "<|message_model|>run_python<|content_invoke_tool_json|>{\"name\":\"run_python\",\"args\":{\"code\":\"print(1641)\"}}<|end_message|>"
        "<|content_model_end_sampling|>"
        "<|message_tool|>run_python<|content_text|>1641\n<|end_message|>"
        "<|message_model|><|content_thinking|>still computing..."
    )
    trunc_parsed = parse_inkling_response(turn2_trunc_raw)
    assert trunc_parsed.clean_eos is False
    assert trunc_parsed.truncated is True
    assert trunc_parsed.has_unclosed_thinking is True

    base_rec = {
        "example_id": "gpqa_0",
        "panel": "gpqa_diamond",
        "domain": "retention",
        "verifier_type": "multiple_choice",
        "score": 0.0,
        "passed": False,
        "reason": "wrong",
        "details": {},
        "gen_tokens": 1200,
        "health": {"truncated": True, "parse_failed": True, "repetition_loop": False},
    }
    base_path = tmp_path / "base.jsonl"
    base_path.write_text(json.dumps(base_rec) + "\n", encoding="utf-8")
    cand_rec = dict(base_rec, score=1.0, passed=True, health={"truncated": False, "parse_failed": False, "repetition_loop": False})
    summary = summarize_records([cand_rec], baseline_per_item_path=base_path)
    assert summary["matched_baseline_macros"]["retention_macro"] == 0.0
    assert summary["matched_baseline_health"]["truncation_rate"] == 1.0


def test_execute_sandboxed_python() -> None:
    ok_res = execute_sandboxed_python("import math\nprint(math.factorial(6))", timeout_s=3.0)
    assert ok_res["ok"] and ok_res["stdout"].strip() == "720"

    err_res = execute_sandboxed_python("raise RuntimeError('boom')", timeout_s=3.0)
    assert not err_res["ok"] and "boom" in err_res["stderr"]

    to_res = execute_sandboxed_python("import time\ntime.sleep(2.0)\nprint('late')", timeout_s=0.3)
    assert not to_res["ok"] and to_res["timed_out"]


def test_domain_verifiers() -> None:
    # Math (rational + symbolic fallback)
    assert verify_inkling_math(r"Therefore \boxed{\frac{3}{4}}", "0.75").passed
    assert not verify_inkling_math(r"\boxed{2}", "3").passed
    assert verify_inkling_math(r"\boxed{2\sqrt{3}}", r"2\sqrt{3}").passed

    # Multiple choice
    assert verify_multiple_choice(r"Reason... \boxed{C}", "c").passed
    assert not verify_multiple_choice("Answer: B", "D").passed

    # Visual ARC grid
    grid_gt = [[1, 0, 2], [0, 3, 0]]
    assert verify_visual_arc_grid("Output:\n```json\n[[1, 0, 2], [0, 3, 0]]\n```", grid_gt).passed
    bad_grid = verify_visual_arc_grid("[[1, 0, 2], [0, 9, 0]]", grid_gt)
    assert not bad_grid.passed
    assert bad_grid.details["cell_accuracy"] == pytest.approx(5 / 6, abs=1e-3)

    # Chart visual math
    assert verify_chart_visual_math("Value is 42.3%", "42.3").passed
    assert not verify_chart_visual_math("Value is 50", "42.3").passed

    # Docmatix QA
    assert verify_docmatix_qa("Answer: The total invoice is $1,250.00.", "$1,250").passed or verify_docmatix_qa(
        "Answer: April 14, 2024", "April 14, 2024"
    ).passed
    assert verify_docmatix_qa("April 14, 2024", "April 14, 2024").passed
    assert not verify_docmatix_qa("January 1, 1999", "April 14, 2024").passed

    # Function calls + schema validation + restraint
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query"],
                },
            },
        }
    ]
    assert verify_function_call(
        [{"name": "search_files", "arguments": {"query": "tax", "limit": 5.0}, "valid_json": True}],
        [{"function": {"name": "search_files", "arguments": json.dumps({"query": "tax", "limit": 5})}}],
        schemas,
    ).passed
    assert not verify_function_call(
        [{"name": "search_files", "arguments": {"limit": "bad"}, "valid_json": True}],
        [{"name": "search_files", "arguments": {"query": "tax"}}],
        schemas,
    ).passed
    assert verify_function_call([], [], schemas).passed
    assert not verify_function_call(
        [{"name": "search_files", "arguments": {"query": "x"}, "valid_json": True}], [], schemas
    ).passed

    # MBPP & IFEval
    assert verify_mbpp_code(
        "```python\ndef add_nums(a, b):\n    return a + b\n```",
        ["assert add_nums(2, 3) == 5", "assert add_nums(-1, 1) == 0"],
    ).passed
    assert verify_ifeval_light(
        '{"status": "ok"}',
        ["detectable_format:json_format", "punctuation:no_comma"],
        [{}, {}],
    ).passed
    assert not verify_ifeval_light(
        "hello, world",
        ["punctuation:no_comma"],
        [{}],
    ).passed
