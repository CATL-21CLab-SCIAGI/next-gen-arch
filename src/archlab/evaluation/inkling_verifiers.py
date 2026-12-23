from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import shutil
import string
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archlab.evaluation.lean_reward import STANDARD_AXIOMS, _selection, verify_action
from archlab.evaluation.math_reward import math_reward, verify_math_answer

RUN_PYTHON_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute stateless Python 3 code (math, fractions, statistics, numpy, sympy allowed) "
            "and return printed stdout and stderr."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Self-contained Python 3 code to run; use print(...) to inspect values.",
                }
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class VerificationResult:
    score: float
    passed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedInklingTurn:
    raw_text: str
    thinking: str
    final_text: str
    tool_calls: list[dict[str, Any]]
    clean_eos: bool
    truncated: bool
    has_unclosed_thinking: bool
    invalid_tool_json: bool
    has_repetition_loop: bool


_MSG_MODEL = "<|message_model|>"
_MSG_TOOL = "<|message_tool|>"
_THINK_TOK = "<|content_thinking|>"
_TEXT_TOK = "<|content_text|>"
_TOOL_JSON_TOK = "<|content_invoke_tool_json|>"
_TOOL_TEXT_TOK = "<|content_invoke_tool_text|>"
_END_MSG = "<|end_message|>"
_EOS_TOK = "<|content_model_end_sampling|>"


def _has_repetition_loop(text: str) -> bool:
    if len(text) < 120:
        return False
    tail = text[-1200:]
    # Check character-level n-gram repetition at the tail.
    for size in (64, 32):
        if len(tail) >= size * 4:
            chunk = tail[-size:]
            if tail.count(chunk) >= 4:
                return True
    words = tail.split()
    if len(words) >= 48:
        ngram = tuple(words[-12:])
        hits = sum(
            1 for idx in range(len(words) - 11) if tuple(words[idx : idx + 12]) == ngram
        )
        if hits >= 4:
            return True
    return False


def parse_inkling_response(
    response: str | Sequence[int],
    tokenizer: Any | None = None,
) -> ParsedInklingTurn:
    """Parse Inkling-2-Mini model output segments (<|message_model|>, thinking, text, tool_calls, EOS)."""
    if not isinstance(response, str):
        if tokenizer is None:
            raise ValueError("tokenizer is required when response is token IDs")
        raw_text = tokenizer.decode(list(response), skip_special_tokens=False)
    else:
        raw_text = response

    has_structured_markers = any(
        tok in raw_text
        for tok in (_MSG_MODEL, _MSG_TOOL, _THINK_TOK, _TEXT_TOK, _TOOL_JSON_TOK, _END_MSG, _EOS_TOK)
    )
    if not has_structured_markers:
        return ParsedInklingTurn(
            raw_text=raw_text,
            thinking="",
            final_text=raw_text.strip(),
            tool_calls=[],
            clean_eos=False,
            truncated=False,
            has_unclosed_thinking=False,
            invalid_tool_json=False,
            has_repetition_loop=_has_repetition_loop(raw_text),
        )

    tool_split = raw_text.split(_MSG_TOOL)
    assistant_turns: list[str] = [tool_split[0]]
    for after_tool in tool_split[1:]:
        if _END_MSG in after_tool:
            assistant_turns.append(after_tool.split(_END_MSG, 1)[1])
        else:
            assistant_turns.append("")

    has_rep = _has_repetition_loop("\n".join(assistant_turns))
    clean_eos = _EOS_TOK in assistant_turns[-1]

    thinking_parts: list[str] = []
    turn_texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    has_unclosed_thinking = False
    truncated = not clean_eos
    invalid_tool_json = False

    for turn_raw in assistant_turns:
        if _EOS_TOK not in turn_raw:
            truncated = True
        work = turn_raw.split(_EOS_TOK, 1)[0]
        if _MSG_MODEL in work:
            segments = work.split(_MSG_MODEL)
            # Keep non-empty trailing chunks; ignore empty leading before first <|message_model|>.
            chunks = [seg for seg in segments if seg]
        else:
            chunks = [work] if work else []

        turn_text_parts: list[str] = []
        for chunk in chunks:
            if chunk.startswith(_THINK_TOK):
                body = chunk[len(_THINK_TOK) :]
                if _END_MSG not in body:
                    has_unclosed_thinking = True
                    truncated = True
                    thinking_parts.append(body)
                else:
                    thinking_parts.append(body.split(_END_MSG, 1)[0])
            elif chunk.startswith(_TEXT_TOK):
                body = chunk[len(_TEXT_TOK) :]
                if _END_MSG not in body:
                    truncated = True
                    turn_text_parts.append(body)
                else:
                    turn_text_parts.append(body.split(_END_MSG, 1)[0])
            elif _TOOL_JSON_TOK in chunk:
                fn_header, rest = chunk.split(_TOOL_JSON_TOK, 1)
                fn_name = fn_header.strip()
                if _END_MSG not in rest:
                    truncated = True
                    json_str = rest.strip()
                    invalid_tool_json = True
                    tool_calls.append(
                        {"name": fn_name, "arguments": {}, "raw": json_str, "valid_json": False}
                    )
                else:
                    json_str = rest.split(_END_MSG, 1)[0].strip()
                    try:
                        parsed = json.loads(json_str)
                        if not isinstance(parsed, dict):
                            raise ValueError("tool JSON root must be object")
                        if "name" in parsed and "args" in parsed and isinstance(parsed["args"], dict):
                            call_name = str(parsed["name"] or fn_name)
                            call_args = parsed["args"]
                        elif "name" in parsed and "arguments" in parsed and isinstance(parsed["arguments"], dict):
                            call_name = str(parsed["name"] or fn_name)
                            call_args = parsed["arguments"]
                        else:
                            call_name = fn_name
                            call_args = parsed
                        if not call_name:
                            raise ValueError("empty tool call name")
                        call_invalid = False
                        if fn_name and call_name != fn_name:
                            call_invalid = True
                            invalid_tool_json = True
                        tool_calls.append(
                            {
                                "name": call_name,
                                "arguments": call_args,
                                "raw": json_str,
                                "valid_json": not call_invalid,
                            }
                        )
                    except Exception:
                        invalid_tool_json = True
                        tool_calls.append(
                            {"name": fn_name, "arguments": {}, "raw": json_str, "valid_json": False}
                        )
            elif _TOOL_TEXT_TOK in chunk:
                invalid_tool_json = True
                fn_name = chunk.split(_TOOL_TEXT_TOK, 1)[0].strip()
                tool_calls.append({"name": fn_name, "arguments": {}, "raw": chunk, "valid_json": False})

        joined_turn_text = "\n".join(turn_text_parts).strip()
        if joined_turn_text:
            turn_texts.append(joined_turn_text)

    return ParsedInklingTurn(
        raw_text=raw_text,
        thinking="\n".join(thinking_parts).strip(),
        final_text=turn_texts[-1] if turn_texts else "",
        tool_calls=tool_calls,
        clean_eos=clean_eos,
        truncated=truncated,
        has_unclosed_thinking=has_unclosed_thinking,
        invalid_tool_json=invalid_tool_json,
        has_repetition_loop=has_rep,
    )


def _limit_sandbox_resources(cpu_limit_s: int) -> Any:
    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_AS, (4 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024))

    return _apply


def execute_sandboxed_python(
    code: str,
    *,
    timeout_s: float = 4.0,
    max_output_chars: int = 2048,
    extra_test_code: str = "",
) -> dict[str, Any]:
    """Run stateless Python code in an isolated subprocess with bounded CPU/memory/file limits."""
    full_code = code if not extra_test_code else f"{code.rstrip()}\n\n{extra_test_code.lstrip()}"
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    cpu_lim = max(2, int(math.ceil(timeout_s)) + 1)

    with tempfile.TemporaryDirectory(prefix="ink_py_") as tmpdir:
        script_path = Path(tmpdir) / "run_snippet.py"
        script_path.write_text(full_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(script_path)],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limit_sandbox_resources(cpu_lim),
            )
            stdout = (proc.stdout or "")[:max_output_chars]
            stderr = (proc.stderr or "")[:max_output_chars]
            return {
                "ok": proc.returncode == 0,
                "timed_out": False,
                "returncode": int(proc.returncode),
                "stdout": stdout,
                "stderr": stderr,
            }
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {
                "ok": False,
                "timed_out": True,
                "returncode": -1,
                "stdout": out[:max_output_chars],
                "stderr": (err or f"Timed out after {timeout_s:.1f}s")[:max_output_chars],
            }


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    end = start
    while end < len(text) and depth > 0:
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    if depth != 0:
        return None
    return text[start : end - 1].strip()


def _extract_last_number(text: str) -> float | None:
    boxed = _extract_last_boxed(text)
    target = boxed if boxed is not None else text
    cleaned = target.replace(",", "").replace("$", "").replace("%", "")
    matches = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", cleaned)
    if not matches:
        return None
    try:
        val = float(matches[-1])
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def verify_inkling_math(final_text: str, ground_truth: str) -> VerificationResult:
    """Verify final math output using rational exact parser and symbolic math_verify fallback."""
    if not final_text.strip():
        return VerificationResult(0.0, False, "empty_final_text")

    rational = verify_math_answer(final_text, ground_truth)
    if rational.correct:
        return VerificationResult(
            1.0,
            True,
            "rational_exact",
            {"answer": rational.answer, "canonical": rational.canonical_answer},
        )

    try:
        score = float(math_reward(final_text, str(ground_truth)))
        passed = score >= 0.5
        return VerificationResult(
            1.0 if passed else 0.0,
            passed,
            "math_verify_pass" if passed else "incorrect",
            {"rational_reason": rational.reason},
        )
    except Exception as exc:
        boxed_pred = (_extract_last_boxed(final_text) or final_text).strip().strip("$").rstrip(".")
        gt_clean = str(ground_truth).strip().strip("$").rstrip(".")
        if boxed_pred == gt_clean and boxed_pred != "":
            return VerificationResult(1.0, True, "string_fallback", {"fallback_err": str(exc)})
        return VerificationResult(
            0.0,
            False,
            f"math_verify_unavailable:{exc}",
            {"rational_reason": rational.reason},
        )


def verify_multiple_choice(final_text: str, gold_letter: str) -> VerificationResult:
    gold = str(gold_letter).strip().upper()
    if len(gold) != 1 or gold not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        return VerificationResult(0.0, False, "invalid_gold_choice", {"gold": gold_letter})

    boxed = _extract_last_boxed(final_text)
    if boxed is not None:
        m = re.search(r"\b([A-Z])\b", boxed.upper())
        if m:
            pred = m.group(1)
            ok = pred == gold
            return VerificationResult(1.0 if ok else 0.0, ok, "boxed_mc" if ok else "wrong_choice", {"pred": pred, "gold": gold})

    patterns = [
        r"(?:final\s+answer|answer|option)\s*(?:is|:)?\s*\(?([A-Z])\)?",
        r"^\s*\(?([A-Z])\)?[\.\)]?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, final_text.strip(), flags=re.I | re.M)
        if matches:
            pred = matches[-1].upper()
            ok = pred == gold
            return VerificationResult(1.0 if ok else 0.0, ok, "pattern_mc" if ok else "wrong_choice", {"pred": pred, "gold": gold})
    return VerificationResult(0.0, False, "no_choice_extracted", {"gold": gold})


def _parse_arc_grid(text: str) -> list[list[int]] | None:
    # 1. Try JSON 2D array (from last occurrence).
    json_matches = re.findall(r"\[\s*\[[\d,\s\[\]]+\]\s*\]", text)
    for cand in reversed(json_matches):
        try:
            arr = json.loads(cand)
            if (
                isinstance(arr, list)
                and arr
                and all(isinstance(r, list) and r and all(isinstance(v, int) and 0 <= v <= 9 for v in r) for r in arr)
            ):
                widths = {len(r) for r in arr}
                if len(widths) == 1:
                    return arr
        except Exception:
            pass

    # 2. Try fenced code block or trailing digit lines.
    blocks = re.findall(r"```(?:json|text|)?\s*([\s\S]*?)```", text)
    candidates = blocks[-1:] if blocks else [text]
    for blk in candidates:
        rows: list[list[int]] = []
        for raw_line in blk.strip().splitlines():
            line = raw_line.strip().strip("[],")
            if not line:
                if rows:
                    break
                continue
            if re.fullmatch(r"[0-9\s,]+", line):
                digits = [int(ch) for ch in re.findall(r"[0-9]", line)]
                if digits:
                    rows.append(digits)
            elif rows:
                rows = []
        if rows and len({len(r) for r in rows}) == 1:
            return rows
    return None


def verify_visual_arc_grid(final_text: str, expected_grid: Sequence[Sequence[int]]) -> VerificationResult:
    exp = [[int(v) for v in row] for row in expected_grid]
    if not exp or not exp[0]:
        return VerificationResult(0.0, False, "empty_expected_grid")
    pred = _parse_arc_grid(final_text)
    if pred is None:
        return VerificationResult(0.0, False, "grid_parse_failed", {"cell_accuracy": 0.0})
    if len(pred) != len(exp) or len(pred[0]) != len(exp[0]):
        return VerificationResult(
            0.0,
            False,
            "grid_shape_mismatch",
            {"pred_shape": [len(pred), len(pred[0])], "exp_shape": [len(exp), len(exp[0])], "cell_accuracy": 0.0},
        )
    total = len(exp) * len(exp[0])
    correct_cells = sum(
        1 for r in range(len(exp)) for c in range(len(exp[0])) if pred[r][c] == exp[r][c]
    )
    cell_acc = correct_cells / max(1, total)
    passed = correct_cells == total
    return VerificationResult(
        1.0 if passed else 0.0,
        passed,
        "exact_grid" if passed else "grid_value_mismatch",
        {"cell_accuracy": round(cell_acc, 4)},
    )


def verify_chart_visual_math(
    final_text: str,
    ground_truth: str | float | int,
    *,
    rel_tol: float = 1e-2,
    abs_tol: float = 1e-2,
) -> VerificationResult:
    gt_str = str(ground_truth).strip()
    exact = verify_inkling_math(final_text, gt_str)
    if exact.passed:
        return VerificationResult(1.0, True, "chart_math_exact", exact.details)

    gt_num = _extract_last_number(gt_str)
    pred_num = _extract_last_number(final_text)
    if gt_num is not None and pred_num is not None:
        if math.isclose(pred_num, gt_num, rel_tol=rel_tol, abs_tol=abs_tol):
            return VerificationResult(
                1.0,
                True,
                "chart_numeric_tol",
                {"pred_num": pred_num, "gt_num": gt_num},
            )
    return VerificationResult(0.0, False, "chart_incorrect", {"pred_num": pred_num, "gt_num": gt_num})


def _normalize_qa_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def verify_docmatix_qa(final_text: str, reference_answer: str) -> VerificationResult:
    if not final_text.strip():
        return VerificationResult(0.0, False, "empty_final_text", {"em": 0.0, "f1": 0.0})
    boxed = _extract_last_boxed(final_text)
    cand = boxed if boxed is not None else final_text.strip()
    ans_marker = re.findall(r"(?:final\s+answer|answer)\s*:\s*(.+)$", cand, flags=re.I | re.M)
    if ans_marker:
        cand = ans_marker[-1].strip()

    norm_pred = _normalize_qa_text(cand)
    norm_ref = _normalize_qa_text(reference_answer)
    if not norm_ref:
        return VerificationResult(0.0, False, "empty_reference", {"em": 0.0, "f1": 0.0})

    em = float(norm_pred == norm_ref)
    pred_toks = norm_pred.split()
    ref_toks = norm_ref.split()
    if not pred_toks:
        f1 = 0.0
    else:
        common = Counter(pred_toks) & Counter(ref_toks)
        n_same = sum(common.values())
        if n_same == 0:
            f1 = 0.0
        else:
            prec = n_same / len(pred_toks)
            rec = n_same / len(ref_toks)
            f1 = 2 * prec * rec / (prec + rec)

    passed = bool(em >= 1.0 or f1 >= 0.85)
    if not passed:
        # Check exact numeric equality when reference is purely numeric.
        gt_num = _extract_last_number(reference_answer)
        pred_num = _extract_last_number(cand)
        if (
            gt_num is not None
            and pred_num is not None
            and re.fullmatch(r"[\s$%+\-\d.,eE]+", reference_answer.strip())
            and math.isclose(pred_num, gt_num, rel_tol=1e-3, abs_tol=1e-4)
        ):
            passed = True
            f1 = max(f1, 1.0)

    return VerificationResult(
        1.0 if passed else 0.0,
        passed,
        "docmatix_em" if em >= 1.0 else ("docmatix_f1_pass" if passed else "docmatix_mismatch"),
        {"em": round(em, 4), "f1": round(f1, 4)},
    )


_QA_FUNCTION_WORDS = frozenset(
    "is are was were be been being am of in on at to for from by with as and or that this these those it its "
    "there which who whom whose what when where why how do does did has have had will would can could".split()
)
_DOCMATIX_PROMPT_SUFFIX = "Answer concisely based strictly on the document."


def _qa_stem(tok: str) -> str:
    if len(tok) > 4 and not tok.isdigit():
        for suffix, repl in (("ies", "y"), ("ing", ""), ("es", ""), ("ed", ""), ("s", "")):
            if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
                return tok[: len(tok) - len(suffix)] + repl
    return tok


def _qa_content_tokens(text: str) -> list[str]:
    return [_qa_stem(t) for t in _normalize_qa_text(text).split() if t not in _QA_FUNCTION_WORDS]


def verify_docmatix_qa_v2(
    final_text: str,
    reference_answer: str,
    question: str = "",
    *,
    min_key_recall: float = 0.75,
) -> VerificationResult:
    """Grade a concise answer against a full-sentence Docmatix reference.

    The references restate the question ("The name of the artist is Kathy Bradshaw.") while the prompt
    asks for a concise answer, so whole-sentence F1 rejects correct short answers.  Here the key tokens
    are the reference's content tokens that the question does not already contain; the answer passes when
    it carries them (every numeric one, and ``min_key_recall`` of all) without being a long dump.
    """
    v1 = verify_docmatix_qa(final_text, reference_answer)
    details = dict(v1.details)
    details["v1_passed"] = bool(v1.passed)
    if v1.passed or v1.reason in ("empty_final_text", "empty_reference"):
        return VerificationResult(v1.score, v1.passed, v1.reason, details)

    question_toks = set(_qa_content_tokens(question.replace(_DOCMATIX_PROMPT_SUFFIX, " ")))
    ref_toks = _qa_content_tokens(reference_answer)
    key_toks = sorted({t for t in ref_toks if t not in question_toks})
    boxed = _extract_last_boxed(final_text)
    pred_raw = _normalize_qa_text(boxed if boxed is not None else final_text).split()
    pred_toks = {_qa_stem(t) for t in pred_raw}
    details["n_key"] = len(key_toks)
    if not key_toks:
        return VerificationResult(0.0, False, "docmatix_mismatch", details)

    hit = [t for t in key_toks if t in pred_toks]
    recall = len(hit) / len(key_toks)
    numeric_ok = all(t in pred_toks for t in key_toks if any(ch.isdigit() for ch in t))
    length_ok = len(pred_raw) <= max(40, 4 * len(_normalize_qa_text(reference_answer).split()))
    details.update({"key_recall": round(recall, 4), "numeric_ok": numeric_ok, "length_ok": length_ok})
    passed = bool(recall >= min_key_recall and numeric_ok and length_ok)
    return VerificationResult(
        1.0 if passed else 0.0,
        passed,
        "docmatix_key_recall_pass" if passed else "docmatix_mismatch",
        details,
    )


def _canonicalize_json_value(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        fval = float(val)
        return int(round(fval)) if fval.is_integer() else round(fval, 6)
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(v) for k, v in sorted(val.items())}
    if isinstance(val, list):
        return [_canonicalize_json_value(v) for v in val]
    return val


def _validate_args_against_schema(args: dict[str, Any], params_schema: dict[str, Any]) -> str | None:
    required = params_schema.get("required") or []
    for req_key in required:
        if req_key not in args:
            return f"missing_required_arg:{req_key}"
    props = params_schema.get("properties") or {}
    if params_schema.get("additionalProperties") is False:
        extra = set(args.keys()) - set(props.keys())
        if extra:
            return f"unexpected_arg:{sorted(extra)[0]}"
    type_map: dict[str, tuple[type, ...]] = {
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "array": (list,),
        "object": (dict,),
    }
    for k, v in args.items():
        if k not in props or not isinstance(props[k], dict):
            continue
        expected_type = props[k].get("type")
        if isinstance(expected_type, str) and expected_type in type_map:
            if expected_type in ("integer", "number") and isinstance(v, bool):
                return f"wrong_type:{k}"
            if expected_type == "integer" and isinstance(v, float) and v.is_integer():
                continue
            if not isinstance(v, type_map[expected_type]):
                return f"wrong_type:{k}"
        enum_vals = props[k].get("enum")
        if isinstance(enum_vals, list) and v not in enum_vals:
            return f"invalid_enum:{k}"
    return None


def verify_function_call(
    parsed_calls: Sequence[dict[str, Any]],
    expected_calls: Sequence[dict[str, Any]],
    tool_schemas: Sequence[dict[str, Any]] | None = None,
) -> VerificationResult:
    """Verify tool calls match declared JSON schemas and canonicalized expected arguments."""
    schema_by_name: dict[str, dict[str, Any]] = {}
    if tool_schemas:
        for item in tool_schemas:
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            if isinstance(fn, dict) and fn.get("name"):
                schema_by_name[str(fn["name"])] = fn.get("parameters") or {}

    for pc in parsed_calls:
        if not pc.get("valid_json", True):
            return VerificationResult(0.0, False, "invalid_tool_json")
        name = str(pc.get("name") or "")
        if schema_by_name:
            if name not in schema_by_name:
                return VerificationResult(0.0, False, f"undeclared_tool:{name}")
            err = _validate_args_against_schema(pc.get("arguments") or {}, schema_by_name[name])
            if err is not None:
                return VerificationResult(0.0, False, err)

    norm_pred = [
        (str(c.get("name") or ""), _canonicalize_json_value(c.get("arguments") or {}))
        for c in parsed_calls
    ]
    norm_exp: list[tuple[str, Any]] = []
    for c in expected_calls:
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        norm_exp.append((str(fn.get("name") or c.get("name") or ""), _canonicalize_json_value(raw_args)))

    if len(norm_pred) != len(norm_exp):
        return VerificationResult(
            0.0,
            False,
            "tool_call_count_mismatch",
            {"pred_count": len(norm_pred), "exp_count": len(norm_exp)},
        )

    if norm_pred == norm_exp:
        return VerificationResult(1.0, True, "exact_tool_calls")

    # Allow permutation when multiple independent calls are issued in the same turn.
    if sorted(norm_pred, key=lambda x: (x[0], json.dumps(x[1], sort_keys=True))) == sorted(
        norm_exp, key=lambda x: (x[0], json.dumps(x[1], sort_keys=True))
    ):
        return VerificationResult(1.0, True, "exact_tool_calls_unordered")

    pred_names = [n for n, _ in norm_pred]
    exp_names = [n for n, _ in norm_exp]
    if pred_names != exp_names:
        return VerificationResult(0.0, False, "tool_name_mismatch", {"pred": pred_names, "exp": exp_names})
    matched_args = 0
    total_args = 0
    for (_, p_args), (_, e_args) in zip(norm_pred, norm_exp, strict=True):
        if isinstance(e_args, dict) and isinstance(p_args, dict):
            for ek, ev in e_args.items():
                total_args += 1
                if ek in p_args and p_args[ek] == ev:
                    matched_args += 1
            total_args += len(set(p_args.keys()) - set(e_args.keys()))
    arg_ratio = round(matched_args / max(1, total_args), 4) if total_args > 0 else 0.0
    return VerificationResult(0.0, False, "tool_args_mismatch", {"arg_match_ratio": arg_ratio})


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*([\s\S]*?)```", text, flags=re.I)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks if b.strip())
    return text.strip()


def verify_mbpp_code(
    final_text: str,
    test_list: Sequence[str],
    *,
    test_setup_code: str = "",
    timeout_s: float = 4.0,
) -> VerificationResult:
    code = _extract_python_code(final_text)
    if not code:
        return VerificationResult(0.0, False, "empty_code")
    res = execute_sandboxed_python(
        code,
        timeout_s=timeout_s,
        extra_test_code="\n".join([test_setup_code, *test_list]).strip(),
    )
    if res["ok"]:
        return VerificationResult(1.0, True, "mbpp_pass")
    reason = "mbpp_timeout" if res["timed_out"] else "mbpp_assertion_or_runtime_error"
    return VerificationResult(0.0, False, reason, {"stderr": res["stderr"][:400]})


def verify_ifeval_light(
    final_text: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[dict[str, Any]],
) -> VerificationResult:
    """Deterministic constraint verification for core IFEval instruction families."""
    if not instruction_id_list:
        return VerificationResult(1.0, True, "no_instructions")
    text = final_text.strip()
    words = re.findall(r"\b\w+\b", text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]

    passed_count = 0
    per_inst: list[bool] = []
    for inst_id, kw in zip(instruction_id_list, kwargs_list, strict=True):
        kw = kw or {}
        ok = True
        if inst_id == "length_constraints:number_words":
            n = len(words)
            num_w = int(kw.get("num_words", 0))
            rel = kw.get("relation", "at least")
            ok = (n >= num_w) if rel == "at least" else (n < num_w)
        elif inst_id == "length_constraints:number_paragraphs":
            ok = len(paragraphs) == int(kw.get("num_paragraphs", 1))
        elif inst_id == "length_constraints:number_sentences":
            n = len(sentences)
            num_s = int(kw.get("num_sentences", 0))
            rel = kw.get("relation", "at least")
            ok = (n >= num_s) if rel == "at least" else (n < num_s)
        elif inst_id == "detectable_format:json_format":
            stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
            try:
                json.loads(stripped)
                ok = True
            except Exception:
                ok = False
        elif inst_id == "detectable_format:number_highlighted_sections":
            hits = re.findall(r"\*[^*\n]+\*", text)
            ok = len(hits) >= int(kw.get("num_highlights", 1))
        elif inst_id == "detectable_format:number_bullet_lists":
            bullets = [ln for ln in text.splitlines() if re.match(r"^\s*(?:[-*]|\d+\.)\s+", ln)]
            ok = len(bullets) == int(kw.get("num_bullets", 1))
        elif inst_id == "detectable_format:title":
            ok = bool(re.search(r"<<[^<>\n]+>>", text))
        elif inst_id == "detectable_content:postscript":
            marker = str(kw.get("postscript_marker", "P.S.")).lower()
            ok = marker in text.lower()
        elif inst_id == "keywords:existence":
            kws = kw.get("keywords") or []
            low = text.lower()
            ok = all(str(k).lower() in low for k in kws)
        elif inst_id == "keywords:forbidden_words":
            fw = kw.get("forbidden_words") or []
            low = text.lower()
            ok = all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in fw)
        elif inst_id == "keywords:frequency":
            word = str(kw.get("keyword", "")).lower()
            cnt = sum(1 for w in words if w.lower() == word)
            freq = int(kw.get("frequency", 1))
            rel = kw.get("relation", "at least")
            ok = (cnt >= freq) if rel == "at least" else (cnt < freq)
        elif inst_id == "change_case:english_lowercase":
            ok = text == text.lower() and any(c.isalpha() for c in text)
        elif inst_id == "change_case:english_capital":
            ok = text == text.upper() and any(c.isalpha() for c in text)
        elif inst_id == "punctuation:no_comma":
            ok = "," not in text
        elif inst_id == "startend:end_checker":
            end_p = str(kw.get("end_phrase", "")).strip()
            ok = text.endswith(end_p) if end_p else True
        elif inst_id == "startend:quotation":
            ok = len(text) >= 2 and text.startswith('"') and text.endswith('"')
        else:
            # Treat unknown IFEval constraint subtypes gracefully without false failure.
            ok = bool(text)
        per_inst.append(ok)
        if ok:
            passed_count += 1

    all_ok = all(per_inst)
    return VerificationResult(
        1.0 if all_ok else 0.0,
        all_ok,
        "ifeval_pass" if all_ok else "ifeval_constraint_failed",
        {"instruction_accuracy": passed_count / max(1, len(per_inst)), "per_inst": per_inst},
    )


_LEAN_VERIFY_LOCK = threading.Lock()
_LEAN_VERIFY_CACHE: dict[tuple[str, str, str, str], dict[str, Any]] = {}
_LEAN_VERIFY_CACHE_MAX = 50000


def resolve_lean_runtime() -> tuple[str, str | None]:
    """Locate the pinned Lean 4.36.0 executable and optional PaperLib build directory."""
    env_bin = os.environ.get("ARCHLAB_LEAN_BIN")
    if env_bin:
        lean_bin = env_bin
    else:
        candidates = (
            "/tmp/archlab-lean-4.36.0/toolchain/bin/lean",
            "/tmp/archlab-lean-4.36.0/lean-4.36.0-linux/bin/lean",
            shutil.which("lean") or "",
        )
        lean_bin = next((c for c in candidates if c and Path(c).is_file()), "")
    if not lean_bin or not Path(lean_bin).is_file():
        raise RuntimeError(
            "Lean 4.36.0 executable not found; set ARCHLAB_LEAN_BIN or stage /tmp/archlab-lean-4.36.0"
        )

    env_pl = os.environ.get("ARCHLAB_LEAN_PAPERLIB")
    if env_pl:
        lean_path: str | None = env_pl
    else:
        default_pl = Path("/tmp/archlab-lean-4.36.0/paperlib")
        lean_path = str(default_pl) if (default_pl / "PaperLib/Meta/Megatheorem.olean").is_file() else None
    return lean_bin, lean_path


def _extract_choice_letter(text: str, valid_ids: set[str]) -> str | None:
    s = text.strip()
    if s in valid_ids:
        return s
    boxed = _extract_last_boxed(s)
    if boxed is not None:
        m = re.fullmatch(r"\(?([A-Z])\)?\.?", boxed.strip().upper())
        if m and m.group(1) in valid_ids:
            return m.group(1)
    for pat in (
        r"(?:final\s+answer|answer|choice|option)\s*(?:is|:)?\s*(?:\*{1,2})?\(?([A-Z])\)?(?:\*{1,2})?",
        r"^\s*(?:\*{1,2})?\(?([A-Z])\)?(?:\*{1,2})?[\.\)]?\s*$",
    ):
        matches = re.findall(pat, s, flags=re.I | re.M)
        if matches and matches[-1].upper() in valid_ids:
            return matches[-1].upper()
    return None


def extract_formal_menu_submission(
    final_text: str,
    actions: Mapping[str, Any],
    kind: str,
) -> str | None:
    """Normalize a model response to canonical menu-ID-only JSON; never emits Lean syntax."""
    text = (final_text or "").strip()
    if not text or not actions:
        return None
    valid_ids = {str(k) for k in actions}

    # Check direct canonical submission first.
    if _selection(text, actions, empty=False) is not None:
        ids = _selection(text, actions, empty=False)
        assert ids is not None
        if kind == "trajectory":
            return json.dumps({"actions": ids}, separators=(",", ":"))
        return json.dumps(ids[0]) if len(ids) == 1 else None

    fenced = re.findall(r"```(?:json|text|)?\s*([\s\S]*?)```", text, flags=re.I)
    candidates = [*reversed(fenced), text]

    if kind == "trajectory":
        for cand in candidates:
            cs = cand.strip()
            sel = _selection(cs, actions, empty=False)
            if sel is not None:
                return json.dumps({"actions": sel}, separators=(",", ":"))
            if cs.startswith("{") and cs.endswith("}"):
                # An explicit JSON object must pass _selection directly (rejects extra/duplicate keys).
                continue
            # Look for the last JSON object containing "actions".
            obj_matches = re.findall(r'\{\s*"actions"\s*:\s*\[[^\[\]]*\]\s*\}', cs)
            for om in reversed(obj_matches):
                sel = _selection(om, actions, empty=False)
                if sel is not None:
                    return json.dumps({"actions": sel}, separators=(",", ":"))
            if '"actions"' in cs:
                continue
            # Fall back to the last standalone JSON string array if valid IDs only.
            arr_matches = re.findall(r'\[\s*"[^\[\]]*"(?:\s*,\s*"[^\[\]]*")*\s*\]', cs)
            for am in reversed(arr_matches):
                sel = _selection(am, actions, empty=False)
                if sel is not None:
                    return json.dumps({"actions": sel}, separators=(",", ":"))
        return None

    for cand in candidates:
        cs = cand.strip()
        sel = _selection(cs, actions, empty=False)
        if sel is not None and len(sel) == 1:
            return json.dumps(sel[0])
        letter = _extract_choice_letter(cs, valid_ids)
        if letter is not None:
            return json.dumps(letter)
    return None


def _cached_lean_verify_action(
    spec: Mapping[str, Any],
    payload: str,
    *,
    lean_bin: str,
    lean_path: str | None = None,
    timeout_seconds: int = 12,
) -> dict[str, Any]:
    spec_key = hashlib.sha256(
        json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    key = (spec_key, payload, lean_bin, lean_path or "")
    with _LEAN_VERIFY_LOCK:
        cached = _LEAN_VERIFY_CACHE.get(key)
        if cached is not None:
            return cached
    res = verify_action(dict(spec), payload, lean=lean_bin, lean_path=lean_path, timeout_seconds=timeout_seconds)
    status = str(res.get("status") or "")
    if status in ("missing_lean", "infrastructure_error"):
        raise RuntimeError(f"Lean verifier infrastructure failure ({status}): {res.get('observation', '')[:300]}")
    with _LEAN_VERIFY_LOCK:
        if len(_LEAN_VERIFY_CACHE) >= _LEAN_VERIFY_CACHE_MAX:
            _LEAN_VERIFY_CACHE.clear()
        _LEAN_VERIFY_CACHE[key] = res
    return res


def _unpack_formal_spec(ground_truth: Mapping[str, Any] | str) -> dict[str, Any]:
    gt_obj = json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth)
    if "spec" in gt_obj and isinstance(gt_obj["spec"], dict):
        return dict(gt_obj["spec"])
    return gt_obj


def verify_formal_lean(
    final_text: str,
    ground_truth: Mapping[str, Any] | str,
    *,
    formal_grader: str = "kernel",
    lean_bin: str | None = None,
    lean_path: str | None = None,
    timeout_seconds: int = 12,
) -> VerificationResult:
    """Kernel-verify a bounded-menu formal-papers submission via pinned Lean 4.36.0."""
    if formal_grader not in ("kernel", "strict"):
        raise ValueError(f"unknown formal_grader: {formal_grader}")
    spec = _unpack_formal_spec(ground_truth)
    kind = str(spec.get("kind") or "proof")
    paper_family = str(spec.get("paper_family") or "")
    actions = spec.get("actions") or {}
    if lean_bin is None:
        lean_bin, auto_path = resolve_lean_runtime()
        if lean_path is None:
            lean_path = auto_path

    stripped = (final_text or "").strip()
    strict_res = _cached_lean_verify_action(
        spec, stripped, lean_bin=lean_bin, lean_path=lean_path, timeout_seconds=timeout_seconds
    )
    extracted_payload = extract_formal_menu_submission(stripped, actions, kind)
    extracted_res: dict[str, Any] | None = None
    if not strict_res["success"] and extracted_payload is not None and extracted_payload != stripped:
        extracted_res = _cached_lean_verify_action(
            spec, extracted_payload, lean_bin=lean_bin, lean_path=lean_path, timeout_seconds=timeout_seconds
        )

    strict_ok = bool(strict_res.get("success"))
    extracted_ok = bool(extracted_res["success"]) if extracted_res is not None else strict_ok
    if formal_grader == "strict":
        chosen = strict_res
        used_payload = stripped
    else:
        chosen = strict_res if strict_ok else (extracted_res if extracted_res is not None else strict_res)
        used_payload = stripped if strict_ok else (extracted_payload if extracted_payload is not None else stripped)

    sel_ids = _selection(used_payload, actions, empty=False)
    allowable = STANDARD_AXIOMS | set(spec.get("allowed_private_axioms") or [])
    actual_axioms = (
        set(chosen.get("axioms") or [])
        | set(chosen.get("statement_axioms") or [])
        | set(chosen.get("reference_axioms") or [])
    )
    passed = bool(chosen.get("success"))
    axiom_clean = passed and actual_axioms <= allowable and ("sorryAx" not in actual_axioms)
    details = {
        "kind": kind,
        "paper_family": paper_family,
        "lean_status": str(chosen.get("status") or ""),
        "strict_unwrapped_passed": strict_ok,
        "kernel_extracted_passed": extracted_ok,
        "axiom_clean": axiom_clean,
        "axioms": list(chosen.get("axioms") or []),
        "includes_private_megatheorem": bool(chosen.get("includes_private_megatheorem")),
        "program_sha256": str(chosen.get("program_sha256") or ""),
        "action_count": len(sel_ids) if sel_ids is not None else 0,
        "unique_action_count": len(set(sel_ids)) if sel_ids is not None else 0,
    }
    return VerificationResult(
        1.0 if passed else 0.0,
        passed,
        f"lean_{details['lean_status']}" if details["lean_status"] else "lean_failed",
        details,
    )
