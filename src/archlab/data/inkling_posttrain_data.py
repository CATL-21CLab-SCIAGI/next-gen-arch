from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

INKLING_PAD_ID = 199999
INKLING_USER_ID = 200000
INKLING_MODEL_ID = 200001
INKLING_SYSTEM_ID = 200002
INKLING_TOOL_ID = 200003
INKLING_TEXT_ID = 200004
INKLING_IMAGE_ID = 200005
INKLING_EOS_ID = 200006
INKLING_THINK_ID = 200008
INKLING_END_MSG_ID = 200010
INKLING_TOOL_ERROR_ID = 200022
INKLING_XML_ID = 200024
INKLING_BOS_ID = 200028
INKLING_INVOKE_TOOL_JSON_ID = 200049
INKLING_INVOKE_TOOL_TEXT_ID = 200050
INKLING_IMAGE_PLACEHOLDER_ID = 200054


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return copy.deepcopy(raw_args)
    if isinstance(raw_args, str):
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments JSON must decode to a dict, got {type(parsed).__name__}")
        return parsed
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


def canonicalize_tools(tools: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Normalize tool declarations for Inkling-2-Mini's chat_template.jinja."""
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for raw in tools:
        fn_raw = raw.get("function") if isinstance(raw.get("function"), dict) else raw
        name = fn_raw.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Tool declaration missing function.name: {raw!r}")
        params = fn_raw.get("parameters")
        if isinstance(params, str):
            params = json.loads(params) if params.strip() else {}
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError(f"Tool {name} parameters must be a dict, got {type(params).__name__}")
        desc = fn_raw.get("description") or ""
        out.append(
            {
                "type": raw.get("type") or "function",
                "function": {
                    "name": name,
                    "description": str(desc),
                    "parameters": copy.deepcopy(params),
                },
            }
        )
    return out


def canonicalize_tool_calls_in_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize messages so tool_calls[*].function.arguments are dicts and roles/parts match jinja invariants."""
    call_id_to_name: dict[str, str] = {}
    normalized: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"Unsupported message role: {role!r}")

        entry: dict[str, Any] = {"role": role}
        content = msg.get("content")
        if isinstance(content, list):
            clean_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, str):
                    clean_parts.append({"type": "text", "text": part})
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text"):
                        clean_parts.append({"type": "text", "text": str(part.get("text") or "")})
                    elif ptype in ("image", "input_image", "image_url"):
                        if role not in ("user", "tool"):
                            raise ValueError(f"Image content only valid for user/tool, got role={role!r}")
                        clean_parts.append({"type": "image"})
                    else:
                        raise ValueError(f"Unsupported content part type: {ptype!r}")
                else:
                    raise ValueError(f"Unsupported content part object: {type(part).__name__}")
            entry["content"] = clean_parts
        elif content is None:
            entry["content"] = ""
        else:
            entry["content"] = str(content)

        if role == "assistant":
            reasoning = msg.get("reasoning_content")
            if reasoning is not None and reasoning != "":
                entry["reasoning_content"] = str(reasoning)

            raw_calls = msg.get("tool_calls") or []
            if raw_calls:
                clean_calls: list[dict[str, Any]] = []
                for idx, tc in enumerate(raw_calls):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fn_name = fn.get("name")
                    if not isinstance(fn_name, str) or not fn_name:
                        raise ValueError(f"Assistant tool_call missing function.name: {tc!r}")
                    args_dict = _parse_tool_arguments(fn.get("arguments"))
                    call_id = tc.get("id") or f"call_{len(normalized)}_{idx}"
                    call_id_to_name[str(call_id)] = fn_name
                    clean_calls.append(
                        {
                            "id": str(call_id),
                            "type": tc.get("type") or "function",
                            "function": {
                                "name": fn_name,
                                "arguments": args_dict,
                            },
                        }
                    )
                entry["tool_calls"] = clean_calls
                # chat_template.jinja forbids assistant.name != tc.function.name across multi-tool turns.
                if msg.get("name") and all(c["function"]["name"] == msg["name"] for c in clean_calls):
                    entry["name"] = str(msg["name"])
            elif msg.get("name"):
                entry["name"] = str(msg["name"])

        elif role == "tool":
            tname = msg.get("name")
            if not tname and msg.get("tool_call_id") is not None:
                tname = call_id_to_name.get(str(msg["tool_call_id"]))
            if tname:
                entry["name"] = str(tname)
            if msg.get("tool_call_id") is not None:
                entry["tool_call_id"] = str(msg["tool_call_id"])

        normalized.append(entry)
    return normalized


def expand_image_placeholders(
    input_ids: Sequence[int],
    image_token_counts: Sequence[int],
    loss_mask: Sequence[int] | None = None,
    *,
    image_token_id: int = INKLING_IMAGE_PLACEHOLDER_ID,
) -> tuple[list[int], list[int] | None]:
    """Expand each single image placeholder token into its per-image merged visual token count."""
    if loss_mask is not None and len(input_ids) != len(loss_mask):
        raise ValueError(f"len(input_ids)={len(input_ids)} != len(loss_mask)={len(loss_mask)}")

    out_ids: list[int] = []
    out_mask: list[int] | None = [] if loss_mask is not None else None
    img_idx = 0

    for pos, tok in enumerate(input_ids):
        tok_int = int(tok)
        if tok_int == image_token_id:
            if img_idx >= len(image_token_counts):
                raise ValueError(
                    f"More image placeholder tokens than entries in image_token_counts ({len(image_token_counts)})"
                )
            n_vis = int(image_token_counts[img_idx])
            if n_vis <= 0:
                raise ValueError(f"image_token_counts[{img_idx}] must be > 0, got {n_vis}")
            out_ids.extend([image_token_id] * n_vis)
            if out_mask is not None:
                out_mask.extend([0] * n_vis)
            img_idx += 1
        else:
            out_ids.append(tok_int)
            if out_mask is not None and loss_mask is not None:
                out_mask.append(int(loss_mask[pos]))

    if img_idx != len(image_token_counts):
        raise ValueError(
            f"Expected {len(image_token_counts)} image placeholders, found {img_idx}"
        )
    return out_ids, out_mask


def _fallback_assistant_mask(input_ids: Sequence[int]) -> list[int]:
    """Compute assistant turn mask from Inkling special tokens when HF return_assistant_tokens_mask is unavailable."""
    mask = [0] * len(input_ids)
    in_assistant = False
    for idx, tok in enumerate(input_ids):
        if tok == INKLING_MODEL_ID:
            in_assistant = True
        if in_assistant:
            mask[idx] = 1
        if in_assistant and tok == INKLING_EOS_ID:
            in_assistant = False
    return mask


def render_sft_conversation(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    image_token_counts: Sequence[int] | None = None,
    reasoning_effort: float | str = 0.9,
    image_token_id: int = INKLING_IMAGE_PLACEHOLDER_ID,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Render a conversation using Inkling's official chat template with exact turn-level loss masks."""
    canon_msgs = canonicalize_tool_calls_in_messages(messages)
    canon_tools = canonicalize_tools(tools)

    try:
        rendered = tokenizer.apply_chat_template(
            canon_msgs,
            tools=canon_tools,
            reasoning_effort=reasoning_effort,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        input_ids = [int(x) for x in rendered["input_ids"]]
        raw_mask = rendered.get("assistant_masks")
        loss_mask = [int(x) for x in raw_mask] if raw_mask is not None else _fallback_assistant_mask(input_ids)
    except TypeError:
        text = tokenizer.apply_chat_template(
            canon_msgs,
            tools=canon_tools,
            reasoning_effort=reasoning_effort,
            tokenize=False,
        )
        input_ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        loss_mask = _fallback_assistant_mask(input_ids)

    if image_token_counts is not None:
        input_ids, expanded_mask = expand_image_placeholders(
            input_ids,
            image_token_counts,
            loss_mask=loss_mask,
            image_token_id=image_token_id,
        )
        assert expanded_mask is not None
        loss_mask = expanded_mask
    elif image_token_id in input_ids:
        raise ValueError("Rendered sequence contains image placeholder token but image_token_counts=None")

    has_assistant = any(m["role"] == "assistant" for m in canon_msgs)
    if has_assistant and sum(loss_mask) == 0:
        raise ValueError("Assistant message rendered zero supervised tokens in loss_mask")

    over_budget = max_seq_len is not None and len(input_ids) > max_seq_len
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "seq_len": len(input_ids),
        "supervised_tokens": sum(loss_mask),
        "over_budget": over_budget,
    }


def build_generation_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    image_token_counts: Sequence[int] | None = None,
    reasoning_effort: float | str = 0.9,
    image_token_id: int = INKLING_IMAGE_PLACEHOLDER_ID,
) -> dict[str, Any]:
    """Render an inference/RLVR prompt ending cleanly at the assistant turn boundary."""
    canon_msgs = canonicalize_tool_calls_in_messages(messages)
    canon_tools = canonicalize_tools(tools)

    rendered = tokenizer.apply_chat_template(
        canon_msgs,
        tools=canon_tools,
        reasoning_effort=reasoning_effort,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )
    if isinstance(rendered, Mapping) or hasattr(rendered, "input_ids"):
        input_ids = [int(x) for x in rendered["input_ids"]]
    else:
        input_ids = [int(x) for x in rendered]

    if image_token_counts is not None:
        input_ids, _ = expand_image_placeholders(
            input_ids,
            image_token_counts,
            loss_mask=None,
            image_token_id=image_token_id,
        )
    elif image_token_id in input_ids:
        raise ValueError("Prompt contains image placeholder token but image_token_counts=None")

    return {
        "input_ids": input_ids,
        "prompt_len": len(input_ids),
    }


def build_tool_response_tokens(
    tokenizer: Any,
    tool_name: str,
    result_text: str,
    *,
    is_error: bool = False,
) -> list[int]:
    """Tokenize a single tool execution response turn for multi-turn TIR / agentic rollouts."""
    content_tok = "<|content_tool_error|>" if is_error else "<|content_text|>"
    text = f"<|message_tool|>{tool_name}{content_tok}{result_text}<|end_message|>"
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
