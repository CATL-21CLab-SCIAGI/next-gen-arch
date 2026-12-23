"""Kernel rewards for immutable reviewed Lean tasks and bounded public action menus.

Only a row author supplies Lean code. A model response consists exclusively of menu IDs.
Source-paper attribution is kept separate from the axioms of the compiled local theorem.
"""

import hashlib
import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

LEAN_VERSION = "4.36.0"
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
KINDS = {"proof", "repair", "trajectory", "premise", "formalize", "counterexample"}
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}\Z")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z0-9_'][A-Za-z0-9_']*)*\Z")
_MARK = "ARCHLAB_LEAN_CERT "
_REACHES = """
open Lean in
private def archlabDependencies (env : Environment) (start : Name)
    (forbidden : List Name) : List Name := Id.run do
  if forbidden.isEmpty then return []
  let mut pending := [start]
  let mut seen : NameSet := {}
  let mut found := []
  while let next :: rest := pending do
    pending := rest
    unless seen.contains next do
      seen := seen.insert next
      if forbidden.contains next then found := next :: found
      if let some info := env.find? next then
        pending := info.getUsedConstantsAsSet.toList ++ pending
  return found
"""


def _names(values):
    if not isinstance(values, list) or not all(
        isinstance(n, str) and _NAME.fullmatch(n) for n in values
    ):
        raise ValueError("expected qualified Lean names")
    return values


def _selection(response, menu, *, empty):
    if not isinstance(response, str) or len(response) > 1024:
        return None
    raw = response.strip()
    if _ID.fullmatch(raw):
        ids = [raw]
    else:

        def unique_object(pairs):
            value = dict(pairs)
            if len(value) != len(pairs):
                raise ValueError("duplicate response field")
            return value

        try:
            data = json.loads(raw, object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return None
        if isinstance(data, dict) and set(data) == {"actions"}:
            data = data["actions"]
        ids = [data] if isinstance(data, str) else data
    if (
        not isinstance(ids, list)
        or not (0 if empty else 1) <= len(ids) <= 24
        or not all(isinstance(i, str) and i in menu for i in ids)
    ):
        return None
    return ids


def _source(spec, ids):
    kind, menu = spec["kind"], spec["actions"]
    if kind not in KINDS or not isinstance(menu, dict) or not 1 <= len(menu) <= 64:
        raise ValueError("invalid trusted task kind or action menu")
    if any(
        not _ID.fullmatch(k) or not isinstance(v, str) or not 0 < len(v) <= 4096
        for k, v in menu.items()
    ):
        raise ValueError("invalid trusted menu entry")
    imports = _names(spec.get("imports", ["Init"]))
    blocked = _names(spec.get("forbidden_constants", []))
    required = _names(spec.get("required_constants", []))
    reference_name = spec.get("reference_theorem")
    if reference_name is not None:
        blocked = [*blocked, *_names([reference_name])]
    private = _names(spec.get("allowed_private_axioms", []))
    if any(
        not n.startswith("_private.PaperLib.") or not n.endswith(".megatheoremAx") for n in private
    ):
        raise ValueError("expected exact private PaperLib megatheorem axiom names")
    if private and "PaperLib.Meta.Megatheorem" not in imports:
        imports = [*imports, "PaperLib.Meta.Megatheorem"]
    goal = spec["statement"]
    preamble = spec.get("preamble", "")
    if not isinstance(goal, str) or not 0 < len(goal) <= 16384 or len(preamble) > 32768:
        raise ValueError("invalid trusted theorem context")
    lines = [
        "import Lean",
        *(f"import {n}" for n in imports),
        "set_option autoImplicit false",
        "set_option maxHeartbeats 300000",
        preamble,
        _REACHES,
        'elab "archlabRequireOpenGoal" : tactic => do',
        '  if (← Lean.Elab.Tactic.getUnsolvedGoals).isEmpty then throwError "action after a closed proof"',
        f"def ArchlabFixedGoal : Prop := ({goal})",
    ]
    if kind == "formalize":
        # Definitional equality fixes the proposition, including binder domains and quantifiers.
        lines.append(
            f"theorem ArchlabCandidate : ({menu[ids[0]]} : Prop) = ArchlabFixedGoal := rfl"
        )
    else:
        lines.append(f"theorem ArchlabCandidate : ({goal}) := by")
        # Insert fully trusted menu fragments; response strings never become Lean syntax.
        for fragment in [menu[i] for i in ids] or ["skip"]:
            lines.append("  archlabRequireOpenGoal")
            lines.extend("  " + line for line in fragment.splitlines())
    if reference_name and spec.get("reference_proof"):
        raise ValueError("use one fixed reference theorem or proof term")
    reference = reference_name or spec.get("reference_proof")
    if reference is not None:
        if not isinstance(reference, str) or not 0 < len(reference) <= 16384:
            raise ValueError("invalid trusted reference proof term")
        lines.append("theorem ArchlabReference : ArchlabFixedGoal := " + reference)
    names = ", ".join(json.dumps(n) + ".toName" for n in sorted(set(blocked + required)))
    lines.extend(
        [
            "run_cmd do",
            "  let n := ``ArchlabCandidate",
            "  let axs ← Lean.collectAxioms n",
            "  let target ← Lean.collectAxioms ``ArchlabFixedGoal",
            "  let reference ← Lean.collectAxioms ``ArchlabReference"
            if reference
            else "  let reference : Array Lean.Name := #[]",
            f"  let tracked := archlabDependencies (← Lean.getEnv) n [{names}]",
            "  let env ← Lean.getEnv",
            "  let mega := (axs ++ target ++ reference).filter (isValidMegatheoremAxiom env)"
            if private
            else "  let mega : Array Lean.Name := #[]",
            '  let obj := Lean.Json.mkObj [("axioms", Lean.toJson (axs.map toString)),'
            ' ("target", Lean.toJson (target.map toString)),'
            ' ("reference", Lean.toJson (reference.map toString)),'
            ' ("validated_mega", Lean.toJson (mega.map toString)),'
            ' ("tracked", Lean.toJson (tracked.map toString))]',
            f'  Lean.logInfo m!"{_MARK}{{obj.compress}}"',
        ]
    )
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=16)
def _version(binary, size, mtime_ns):
    result = subprocess.run([binary, "--version"], text=True, capture_output=True, timeout=10)
    if result.returncode or not re.search(r"\bversion 4\.36\.0(?:,|\s|\))", result.stdout):
        raise RuntimeError("expected the pinned Lean 4.36.0 executable")
    return result.stdout.strip()


def _verify(spec, response, lean, lean_path, timeout_seconds, *, prefix):
    result = dict(
        score=0.0,
        success=False,
        status="invalid_action",
        axioms=[],
        statement_axioms=[],
        reference_axioms=None,
        forbidden_constants=[],
        missing_required_constants=[],
        source_axioms=spec.get("source_axioms", []),
        source_fidelity=spec.get("source_fidelity", "unassessed"),
        source_fidelity_checked_by_lean=False,
        includes_private_megatheorem=False,
        observation="",
    )
    ids = _selection(response, spec["actions"], empty=prefix)
    if ids is None or (spec["kind"] == "formalize" and len(ids) != 1):
        return result
    if not 0 < timeout_seconds <= 60:
        raise ValueError("Lean timeout must be positive and at most 60 seconds")
    program = _source(spec, ids)
    binary = Path(lean).resolve(strict=True)
    stat = binary.stat()
    result["lean_version"] = _version(str(binary), stat.st_size, stat.st_mtime_ns)
    result["program_sha256"] = hashlib.sha256(program.encode()).hexdigest()
    env = {"PATH": str(binary.parent), "LC_ALL": "C.UTF-8", "LEAN_NUM_THREADS": "1"}
    if lean_path:
        env["LEAN_PATH"] = os.fspath(lean_path)
    try:
        with TemporaryDirectory(prefix="archlab-lean-") as work:
            reply = subprocess.run(
                [str(binary), "-j1", "-M8192", "--json", "--stdin"],
                input=program,
                cwd=work,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
            )
    except subprocess.TimeoutExpired:
        return dict(result, status="timeout")
    messages = []
    for line in reply.stdout.splitlines():
        try:
            messages.append(json.loads(line))
        except ValueError:
            raise RuntimeError("unrecognized Lean diagnostic output") from None
    diagnostics = [m for m in messages if m.get("severity") == "error"]
    errors = [m["data"] for m in diagnostics]
    if errors:
        if any(
            "excessive memory consumption" in e or "maximum number of heartbeats" in e
            for e in errors
        ):
            return dict(
                result, status="resource_limit", observation="Lean exceeded the checker budget"
            )
        lines = program.splitlines()
        begin = next(
            i for i, s in enumerate(lines, start=1) if s.startswith("theorem ArchlabCandidate :")
        )
        end = next(
            i
            for i, s in enumerate(lines, start=1)
            if i > begin and (s.startswith("theorem ArchlabReference :") or s == "run_cmd do")
        )
        if any(m["pos"]["line"] < begin for m in diagnostics) or not any(
            begin <= m["pos"]["line"] < end for m in diagnostics
        ):
            raise RuntimeError("trusted Lean context or checker failed: " + errors[0][:512])
        open_goals = all(error.startswith("unsolved goals") for error in errors)
        return dict(
            result,
            status="open_goals" if open_goals else "rejected",
            observation="\n".join(errors)[:4096],
        )
    if reply.returncode:
        raise RuntimeError(f"Lean checker failed ({reply.returncode}): {reply.stderr[-512:]}")
    certs = [
        m["data"][len(_MARK) :]
        for m in messages
        if m.get("severity") == "information" and m.get("data", "").startswith(_MARK)
    ]
    if len(certs) != 1:
        raise RuntimeError("missing or ambiguous Lean audit certificate")
    cert = json.loads(certs[0])
    private = set(spec.get("allowed_private_axioms", [])) & set(cert["validated_mega"])
    deps = set(cert["axioms"]) | set(cert["target"]) | set(cert["reference"])
    seen = set(cert["tracked"])
    forbidden = set(spec.get("forbidden_constants", [])) & seen
    if spec.get("reference_theorem") in seen:
        forbidden.add(spec["reference_theorem"])
    missing = set(spec.get("required_constants", [])) - seen
    permitted = not (deps - STANDARD_AXIOMS - private or "sorryAx" in deps or forbidden or missing)
    return dict(
        result,
        score=float(permitted),
        success=permitted,
        status="proved" if permitted else "forbidden_dependency",
        axioms=cert["axioms"],
        statement_axioms=cert["target"],
        reference_axioms=cert["reference"]
        if spec.get("reference_proof") or spec.get("reference_theorem")
        else None,
        forbidden_constants=sorted(forbidden),
        missing_required_constants=sorted(missing),
        includes_private_megatheorem=bool(private.intersection(cert["axioms"])),
        observation="no goals" if permitted else "proof failed its dependency audit",
    )


def verify_action(spec, response, *, lean, lean_path=None, timeout_seconds=12):
    """Score a terminal action. Infrastructure errors are distinct from rejected solutions."""
    return _verify(spec, response, lean, lean_path, timeout_seconds, prefix=False)


def observe_prefix(spec, response, *, lean, lean_path=None, timeout_seconds=12):
    """Return native remaining goals. Only a complete, audited proof earns reward."""
    return _verify(spec, response, lean, lean_path, timeout_seconds, prefix=True)
