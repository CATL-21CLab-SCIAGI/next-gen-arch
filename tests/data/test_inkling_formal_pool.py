import json

import pytest

from archlab.data.inkling_formal import LABELS, bodies, decision_view
from archlab.data.inkling_formal_cases import CASES
from archlab.data.inkling_visual_formal_pool import verify_files


def test_fidelity_requires_the_pinned_passage_and_keeps_private_review_out_of_prompts():
    case = CASES[0]
    source = {"lean_source": "Abel.lean", "artifacts": {"Abel.lean": "a" * 64}}
    anchor = case["anchor"]
    with pytest.raises(ValueError, match="source evidence missing"):
        list(bodies(case, source, anchor, []))
    raw = "\n".join([anchor, *case["fidelity_tokens"], *case["counter_tokens"]])
    tasks = list(bodies(case, source, raw, []))
    assert len(tasks) == 6
    _, spec, prompt, ref, _ = tasks[0]
    assert spec["paper_family"] == "abel"
    assert spec["source_fidelity"] == "reviewed proof slice"
    assert spec["actions"][ref[0]] == case["statement"]
    assert prompt.count(case["statement"]) == 1
    assert spec["reference_proof"] not in prompt
    assert "fidelity_review" not in prompt


def test_public_decision_only_contains_action_information():
    row = {
        "reward_model": {
            "ground_truth": json.dumps(
                {
                    "decision_prompt": "Choose a tactic",
                    "decision_rewards": [0, 0, 1, 0],
                    "reference_actions": ["C"],
                    "spec": {"statement": "private target"},
                }
            )
        }
    }
    public, labels, scores = decision_view(row)
    assert labels == LABELS and scores == (0, 0, 1, 0)
    assert public == {
        "data_source": "inkling_formal",
        "images": [],
        "prompt": [{"role": "user", "content": "Choose a tactic"}],
    }


def test_source_check_rejects_tampered_bytes(tmp_path):
    (tmp_path / "LICENSE").write_text("altered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_files(tmp_path, {"LICENSE": "0" * 64})
