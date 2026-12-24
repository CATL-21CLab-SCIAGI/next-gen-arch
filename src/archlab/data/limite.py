"""Native Limite chat-template filtering for supervised data preparation."""

from __future__ import annotations

from jinja2.exceptions import TemplateError

TOOL_CALL_FIELDS = ("tool_calls", "function_call")


def clean_messages(messages):
    cleaned = []
    for message in messages:
        row = dict(message)
        for field in TOOL_CALL_FIELDS:
            if not row.get(field):
                row.pop(field, None)
        cleaned.append(row)
    return cleaned


def exclusion_reason(row, tokenizer=None):
    messages = row["messages"]
    if row.get("tools") or any(
        m.get("role") == "tool" or any(m.get(field) for field in TOOL_CALL_FIELDS) for m in messages
    ):
        return "tools_unsupported_by_native_template"
    if tokenizer is None:
        return None
    try:
        tokenizer.apply_chat_template(
            clean_messages(messages), tokenize=False, add_generation_prompt=False
        )
    except TemplateError as error:
        if "custom system messages" in str(error):
            return "system_prompt_unsupported_by_native_template"
        raise
    return None


def render_row(tokenizer, row):
    reason = exclusion_reason(row, tokenizer)
    if reason is not None:
        raise ValueError(f"Limite template excluded row ({reason}); account for it in the exclusion manifest")
    text = tokenizer.apply_chat_template(
        clean_messages(row["messages"]), tokenize=False, add_generation_prompt=False
    )
    return text, [], False, False
