"""Build and score Inkling's bounded Lean proof-assistant exercises."""

import hashlib
import json
import random
import re
import string

from archlab.evaluation.lean_reward import observe_prefix, verify_action

LABELS = tuple("ABCD")
STANDARD = ["propext", "Classical.choice", "Quot.sound"]
MEGA = "PaperLib.FourColor.IsWagnerPlanar.colorable_four.megatheoremAx"


def decision_view(row):
    truth = json.loads(row["reward_model"]["ground_truth"])
    public = {
        "data_source": "inkling_formal",
        "images": [],
        "prompt": [{"role": "user", "content": truth["decision_prompt"]}],
    }
    return public, LABELS, tuple(truth["decision_rewards"])


def full_score(row, text, *, lean, lean_path=None):
    truth = json.loads(row["reward_model"]["ground_truth"])
    result = verify_action(truth["spec"], text, lean=lean, lean_path=lean_path)
    if result["status"] == "timeout":
        raise TimeoutError("formal verifier exceeded its time budget")
    return result


def menu(options, key):
    indices = list(range(len(options)))
    rng = random.Random(hashlib.sha256(key.encode()).digest())
    rng.shuffle(indices)
    return {string.ascii_uppercase[j]: options[i] for j, i in enumerate(indices)}


def items(options):
    return "\n".join(f"{label}. {value}" for label, value in options.items())


def base_spec(case, kind, statement, source, review, *, dependency):
    return dict(
        kind=kind,
        preamble=case["preamble"],
        statement=statement,
        imports=["Std"],
        source_axioms=dependency,
        source_fidelity="reviewed proof slice",
        fidelity_review=review,
        source=source,
        allowed_private_axioms=[],
    )


def bodies(case, source, raw, extras, *, trajectory_suffix=None):
    fam = case["family"]
    source_blob = source["artifacts"][source["lean_source"]]
    base = case["preamble"] + "\n" if case["preamble"] else ""
    steps = case["steps"]
    tasks = [
        ("formalize", None),
        ("premise", None),
        *(("repair", i) for i in case["repair_indices"]),
        ("trajectory", None),
        ("counterexample", None),
        *((x["kind"], "extra" + str(i)) for i, x in enumerate(extras)),
    ]
    if trajectory_suffix is not None:
        tasks = [("trajectory", None)]
    for kind, moment in tasks:
        suffix = "" if moment is None else "-" + str(moment)
        key = f"formal-{fam}-{kind}{trajectory_suffix or suffix}"
        counter = kind == "counterexample"
        ext = extras[int(moment[5:])] if isinstance(moment, str) else {}
        anchor = ext.get("anchor", case["counter_anchor" if counter else "anchor"])
        tokens = ext.get("tokens", case["counter_tokens" if counter else "fidelity_tokens"])
        # Anchor at a declaration, independently verify its reviewed source passage.
        matches = [
            i
            for i, ln in enumerate(raw.splitlines())
            if re.sub(r"^(?:@\[[^]]+\]\s*)+", "", ln.strip()).startswith(anchor)
        ]
        if len(matches) != 1:
            raise ValueError(f"ambiguous source anchor {fam}: {anchor}")
        context = "\n".join(raw.splitlines()[matches[0] :]).split("\n\n", 1)[0]
        if any(t not in context for t in tokens):
            raise ValueError(
                f"source evidence missing in {fam}: {[t for t in tokens if t not in context]}"
            )
        scope = ext.get("scope", case["counter_scope"] if counter else case["scope"])
        mega = fam == "four-color" and not counter
        dependency = source.get("reported_project_axioms", STANDARD)
        if mega:
            dependency = [*STANDARD, MEGA]
        review = dict(
            declaration_anchor=anchor,
            line=matches[0] + 1,
            sha256=source_blob,
            matched_source_terms=tokens,
            scope=scope,
            source_has_megatheorem=mega,
            megatheorem_name_scope="user-facing name of private backing declaration"
            if mega
            else None,
            source_axiom_scope=(
                "upstream project manifest"
                if "reported_project_axioms" in source
                else "reported upstream declaration audit"
                if anchor
                in (
                    "theorem abelFracIterate_add (h",
                    "theorem IsWagnerPlanar.colorable_four_general",
                )
                else "standard axioms permitted by the source section; exact declaration dependencies unmeasured"
            ),
            attribution="Pinned formalization and reviewed adaptation; local kernel certifies the encoded task.",
        )
        q = case["concept"]
        statement = case["statement"]
        decision = None
        if ext or kind in ("premise", "counterexample"):
            task = ext or case["counter" if counter else "premise"]
            q, statement, choices = task["question"], task["statement"], task["choices"]
            actions = menu(choices, key)
            ref = [next(k for k, v in actions.items() if v == choices[0])]
            public = base + q + "\nLean goal\n" + statement + "\n" + items(actions)
        elif kind == "formalize":
            actions = menu([statement, *case["alternatives"]], key)
            ref = [next(k for k, v in actions.items() if v == statement)]
            public = (
                base
                + q
                + "\nSelect the Lean proposition encoding this statement.\n"
                + items(actions)
            )
        elif kind == "repair":
            choices = [steps[moment], *case["wrong_steps"][moment]]
            options = menu(choices, key)
            actions = {
                k: "\n".join([*steps[:moment], v, *steps[moment + 1 :]]) for k, v in options.items()
            }
            ref = [next(k for k, v in options.items() if v == choices[0])]
            skeleton = "\n".join([*steps[:moment], "<missing tactic>", *steps[moment + 1 :]])
            public = (
                base
                + q
                + "\nLean goal\n"
                + statement
                + "\nRepair the missing tactic.\n"
                + skeleton
                + "\n"
                + items(options)
            )
        else:
            i = case["repair_indices"][0]
            options = menu([steps[i], *case["wrong_steps"][i]], key + "/decision")
            actions = menu(list(dict.fromkeys([*steps, *case["wrong_steps"][i]])), key)
            ref = [next(k for k, v in actions.items() if v == s) for s in steps]
            decision = (i, options)
            public = (
                base
                + q
                + "\nLean goal\n"
                + statement
                + "\nChoose the tactics in order to close the proof.\n"
                + items(actions)
            )
        spec = base_spec(case, kind, statement, source, review, dependency=dependency)
        spec["paper_family"] = fam
        if kind == "formalize":
            spec["reference_proof"] = "by\n" + "\n".join(
                "  " + ln for step in steps for ln in step.splitlines()
            )
        spec["actions"] = actions
        hint = (
            '\nReturn JSON with an "actions" array of tactic IDs in execution order.'
            if kind == "trajectory"
            else "\nReply with one choice letter."
        )
        yield key, spec, public + hint, ref, decision


def validated(task, lean):
    key, spec, prompt, ref, decision = task

    def evaluate(ids):
        r = verify_action(spec, json.dumps({"actions": ids}), lean=lean)
        if r["status"] == "timeout":
            raise TimeoutError(key)
        return r

    cert = evaluate(ref)
    if not cert["success"]:
        raise ValueError(f"{key} reference: {cert['status']} {cert['observation']}")
    trace = []
    if decision is None:
        result = {k: (cert if ref == [k] else evaluate([k])) for k in LABELS}
        decision_prompt = prompt
    else:
        i, options = decision
        trace = [
            observe_prefix(spec, json.dumps({"actions": ref[:n]}), lean=lean)
            for n in range(len(ref))
        ]
        if any(x["status"] != "open_goals" for x in trace):
            raise ValueError(
                f"{key} has invalid prefix: {[(s['status'], s['observation'][:100]) for s in trace]}"
            )
        lookup = {v: k for k, v in spec["actions"].items()}
        result = {k: evaluate([*ref[:i], lookup[v], *ref[i + 1 :]]) for k, v in options.items()}
        decision_prompt = (
            ((spec["preamble"] + "\n") if spec["preamble"] else "")
            + "Lean goal state\n"
            + trace[i]["observation"]
            + "\nSelect the next tactic that allows the proof to close with the planned continuation.\nRemaining tactics\n"
            + "\n".join(spec["actions"][t] for t in ref[i + 1 :])
            + "\n"
            + items(options)
            + "\nReply with one choice letter."
        )
    rewards = [result[k]["score"] for k in LABELS]
    if sum(rewards) != 1:
        raise ValueError(f"{key} decision lacks unique verified action: {rewards}")
    truth = dict(
        spec=spec, reference_actions=ref, decision_prompt=decision_prompt, decision_rewards=rewards
    )
    src = spec["source"]
    fam = spec["paper_family"]
    row = dict(
        data_source="inkling_formal",
        images=[],
        prompt=[{"role": "user", "content": prompt}],
        reward_model=dict(
            style="rule", ground_truth=json.dumps(truth, ensure_ascii=False, sort_keys=True)
        ),
        extra_info=dict(
            group_id="paper/" + fam,
            source_id=src["repository"] + "@" + src["commit"] + "/" + src["lean_source"],
            task_id=key,
            index=0,
        ),
    )
    receipt = dict(
        task_id=key,
        kind=spec["kind"],
        reference=ref,
        reference_verdict=cert,
        decision_status={k: r["status"] for k, r in result.items()},
        source_review=spec["fidelity_review"],
        trajectory=[dict(actions=ref[:n], state=s["observation"]) for n, s in enumerate(trace)],
    )
    return row, receipt
