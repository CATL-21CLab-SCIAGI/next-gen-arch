"""Stateful grading for the Nemotron workplace_assistant panel.

The panel comes from NVIDIA NeMo Gym's ``workplace_assistant`` resources server, a multi-step
environment: the agent looks records up with read-only tools, then changes state, for at most six
model steps, and the reward compares the final database state with the state the reference calls
produce.  This adapter runs that protocol in process, using the upstream tool classes and the
upstream ``is_correct`` state comparison unmodified.

The upstream package is not a dependency of archlab.  It is looked up at
``$ARCHLAB_NEMO_GYM_ROOT`` or ``<repo>/third_party/nemo_gym`` and must contain
``resources_servers/workplace_assistant``.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

WORKPLACE_TOOLKITS = ["email", "calendar", "analytics", "project_management", "customer_relationship_manager"]
WORKPLACE_MAX_STEPS = 6  # upstream configs/workplace_assistant.yaml: simple_agent.max_steps
_UPSTREAM: Any = None


def nemo_gym_root() -> Path:
    env_root = os.environ.get("ARCHLAB_NEMO_GYM_ROOT")
    return Path(env_root) if env_root else Path(__file__).resolve().parents[3] / "third_party" / "nemo_gym"


def _upstream() -> Any:
    global _UPSTREAM
    if _UPSTREAM is None:
        root = nemo_gym_root()
        if not (root / "resources_servers" / "workplace_assistant" / "utils.py").is_file():
            raise FileNotFoundError(
                f"NeMo Gym workplace_assistant not found under {root}; set ARCHLAB_NEMO_GYM_ROOT"
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from resources_servers.workplace_assistant import utils  # type: ignore[import-not-found]

        _UPSTREAM = utils
    return _UPSTREAM


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("arguments") or {}
    return {str(k): v for k, v in args.items() if v is not None} if isinstance(args, dict) else {}


def calls_to_actions(parsed_calls: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert parsed tool calls to the upstream action format; malformed calls cannot execute and are dropped."""
    return [
        {"name": str(c.get("name") or ""), "arguments": json.dumps(_call_arguments(c))}
        for c in parsed_calls
        if c.get("valid_json", True) and c.get("name")
    ]


class WorkplaceEpisode:
    """One task's live tool environment; tool responses mirror the upstream resources server."""

    def __init__(self, *, max_result_chars: int = 8000) -> None:
        self.tool_env = _upstream().get_tools(WORKPLACE_TOOLKITS)
        self.max_result_chars = int(max_result_chars)
        self.tool_errors = 0
        self.calls = 0

    def execute(self, call: dict[str, Any]) -> tuple[str, str, bool]:
        """Run one parsed tool call and return ``(tool_name, response_text, is_error)``."""
        name = str(call.get("name") or "")
        self.calls += 1
        if not call.get("valid_json", True):
            self.tool_errors += 1
            return name or "unknown_tool", f"Error executing tool '{name}': arguments are not a valid JSON object", True
        try:
            result = self.tool_env["functions"][name](**_call_arguments(call))
        except Exception as exc:  # upstream returns the error text so the model can correct itself
            self.tool_errors += 1
            return name or "unknown_tool", f"Error executing tool '{name}': {exc}", True
        text = json.dumps({"output": _jsonable(result)}, ensure_ascii=False)
        if len(text) > self.max_result_chars:
            text = text[: self.max_result_chars] + " ...[truncated]"
        return name, text, False


def workplace_state_match(parsed_calls: Sequence[dict[str, Any]], ground_truth: Sequence[dict[str, Any]]) -> bool:
    """Upstream reward: replay predicted and reference calls on fresh environments and compare the tables."""
    expected = []
    for c in ground_truth:
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        raw_args = fn.get("arguments", {})
        expected.append(
            {
                "name": str(fn.get("name") or ""),
                "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
            }
        )
    with contextlib.redirect_stdout(io.StringIO()):
        return bool(_upstream().is_correct(calls_to_actions(parsed_calls), expected, None))
