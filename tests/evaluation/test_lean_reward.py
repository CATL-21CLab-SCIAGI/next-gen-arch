import os
import shutil
import subprocess
from pathlib import Path

import pytest

from archlab.evaluation.lean_reward import observe_prefix, verify_action


@pytest.fixture
def lean():
    binary = os.environ.get("ARCHLAB_LEAN_BIN") or shutil.which("lean")
    if not binary:
        pytest.skip("set ARCHLAB_LEAN_BIN to a verified Lean 4.36.0 executable")
    return binary


def test_response_never_supplies_lean_syntax():
    spec = {"kind": "proof", "statement": "True", "actions": {"A": "trivial"}}
    for response in (
        "by trivial",
        "A\n#eval IO.println 1",
        '{"actions":["A"],"extra":1}',
        '{"actions":["A"],"actions":["A"]}',
        "[1]",
        '["B"]',
        "A" * 1025,
    ):
        assert verify_action(spec, response, lean="/missing")["status"] == "invalid_action"


def test_partial_complete_and_extra_actions(lean):
    spec = {
        "kind": "trajectory",
        "statement": "∀ n : Nat, n + 0 = n",
        "actions": {"A": "intro n", "B": "exact Nat.add_zero n", "C": "all_goals skip"},
    }
    start = observe_prefix(spec, "[]", lean=lean)
    next_ = observe_prefix(spec, '"A"', lean=lean)
    assert start["score"] == next_["score"] == 0
    assert start["status"] == next_["status"] == "open_goals"
    assert start["observation"] != next_["observation"]
    result = verify_action(spec, '{"actions":["A","B"]}', lean=lean)
    assert result["success"] and result["axioms"] == []
    assert not verify_action(spec, '["A","B","C"]', lean=lean)["success"]


def test_axioms_and_transitive_reference_shortcuts(lean):
    spec = {
        "kind": "repair",
        "statement": "True",
        "preamble": "axiom unreviewed : True",
        "actions": {"A": "exact unreviewed", "B": "sorry", "C": "trivial"},
        "source_axioms": ["externalAttributionOnly"],
    }
    for letter, ax in [("A", "unreviewed"), ("B", "sorryAx")]:
        bad = verify_action(spec, letter, lean=lean)
        assert bad["status"] == "forbidden_dependency" and ax in bad["axioms"]
    clean = verify_action(spec, "C", lean=lean)
    assert clean["success"] and clean["axioms"] == []
    assert clean["source_axioms"] == ["externalAttributionOnly"]
    assert clean["source_fidelity_checked_by_lean"] is False
    spec.update(
        statement="∀ n : Nat, n + 0 = n",
        preamble="theorem aliasOfRef : ∀ n : Nat, n + 0 = n := Nat.add_zero",
        reference_theorem="Nat.add_zero",
        actions={"A": "exact aliasOfRef", "B": "intro n\nrfl"},
    )
    assert verify_action(spec, "A", lean=lean)["forbidden_constants"] == ["Nat.add_zero"]
    assert verify_action(spec, "B", lean=lean)["success"]


def test_fixed_formalization_witness_and_premise(lean):
    statement = "∀ n : Nat, n + 0 = n"
    spec = {"kind": "formalize", "statement": statement, "actions": {"A": statement, "B": "True"}}
    assert verify_action(spec, '"A"', lean=lean)["success"]
    assert not verify_action(spec, "B", lean=lean)["success"]
    spec = {
        "kind": "counterexample",
        "statement": "∃ n : Nat, n ≠ 0",
        "actions": {"A": "exact ⟨1, by decide⟩", "B": "exact ⟨0, by decide⟩"},
    }
    assert verify_action(spec, "A", lean=lean)["success"]
    assert not verify_action(spec, "B", lean=lean)["success"]
    spec = {
        "kind": "premise",
        "statement": statement,
        "required_constants": ["Nat.add_zero"],
        "actions": {"A": "exact Nat.add_zero", "B": "intro n\nrfl"},
    }
    assert verify_action(spec, "A", lean=lean)["success"]
    assert verify_action(spec, "B", lean=lean)["missing_required_constants"] == ["Nat.add_zero"]


def test_traceable_private_megatheorem_control(lean, tmp_path):
    paperlib = os.environ.get("ARCHLAB_LEAN_PAPERLIB")
    if not paperlib:
        pytest.skip("set ARCHLAB_LEAN_PAPERLIB to the prepared PaperLib.Meta.Megatheorem build")
    folder = tmp_path / "PaperLib"
    folder.mkdir()
    (folder / "Meta").symlink_to(
        Path(paperlib).resolve() / "PaperLib/Meta", target_is_directory=True
    )
    src = folder / "ArchlabAuditFixture.lean"
    src.write_text(
        "module\npublic meta import PaperLib.Meta.Megatheorem\n"
        "namespace ArchlabTest\nmegatheorem sampleExternal (p : Prop) (h : p) : p\n"
        "private axiom fake.megatheoremAx : True\n"
        "public theorem fake : True := fake.megatheoremAx\n"
        "public theorem importedRefAlias : ∀ n : Nat, n + 0 = n := Nat.add_zero\n"
        "end ArchlabTest\n"
    )
    subprocess.run(
        [lean, "-j1", "-M8192", "-o", str(src.with_suffix(".olean")), str(src)],
        cwd=tmp_path,
        env={**os.environ, "LEAN_PATH": str(tmp_path)},
        check=True,
        timeout=15,
    )
    spec = {
        "kind": "proof",
        "statement": "True",
        "imports": ["PaperLib.ArchlabAuditFixture"],
        "actions": {"A": "exact ArchlabTest.sampleExternal True True.intro"},
    }
    rejected = verify_action(spec, "A", lean=lean, lean_path=tmp_path)
    assert rejected["status"] == "forbidden_dependency"
    (private,) = rejected["axioms"]
    spec["allowed_private_axioms"] = [private]
    allowed = verify_action(spec, "A", lean=lean, lean_path=tmp_path)
    assert allowed["success"] and allowed["includes_private_megatheorem"]
    assert allowed["axioms"] == [private]
    spec["actions"] = {"A": "exact ArchlabTest.fake"}
    (impostor,) = verify_action(spec, "A", lean=lean, lean_path=tmp_path)["axioms"]
    spec["allowed_private_axioms"] = [impostor]
    assert not verify_action(spec, "A", lean=lean, lean_path=tmp_path)["success"]
    spec.update(
        statement="∀ n : Nat, n + 0 = n",
        actions={"A": "exact ArchlabTest.importedRefAlias"},
        reference_theorem="Nat.add_zero",
        allowed_private_axioms=[],
    )
    assert verify_action(spec, "A", lean=lean, lean_path=tmp_path)["forbidden_constants"] == [
        "Nat.add_zero"
    ]
