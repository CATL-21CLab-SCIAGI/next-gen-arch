"""Generate the visual-only v2 additions to Inkling's immutable v1 pool."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from archlab.artifacts import sha256_file
from archlab.data.inkling_navigation import PROMPT, compute_score, distances, neighbors
from archlab.data.inkling_visual_actions import (
    ACTIONS,
    WORK_INSTRUCTION,
    board_group,
    board_image,
    digest,
    directory_image,
    encode,
    make_row,
    png,
)

NAME = "inkling-mini-visual-actions-expansion-v2"
SEED = 643
PARENT_SHA = "96e9128a617a83407adcf24b84efd64ed4cc5c4ee37279209ad4864c7c4c102e"
WORK_ARGS = {
    **ACTIONS,
    "calendar_create_event": ("participant_email", "event_name", "event_start", "duration"),
    "email_forward_email": ("recipient", "email_id"),
    "project_management_update_task": ("new_value", "task_id", "field"),
    "customer_relationship_manager_update_customer": ("new_value", "customer_id", "field"),
}
WORK_V2_INSTRUCTION = (
    "<image>\nUse the pictured directory for this simulated workplace. Complete the request by "
    'submitting just one JSON object with keys "name" and "arguments". All argument values are '
    "strings. Use the pictured person's mailbox for recipients, participants, and assignees. "
    "For reassignment use field assigned_to_email and put the mailbox in new_value. "
    "Use YYYY-MM-DD for due dates, YYYY-MM-DD HH:MM:SS for event start, and minutes for duration. "
    "The available functions are:\n"
    + "\n".join(f"{name}({', '.join(args)})" for name, args in WORK_ARGS.items())
    + "\nRequest: "
)
_PEOPLE = "Adele Arun Cara Dana Elena Farah Hana Hugo Imani Inez Iris Jaya Kira Leo Mara Nia Noor Otis Owen Remy Rina Sam Tess Vera".split()
_MODIFIERS = "Amber April Arctic Aspen Atlas Auburn Autumn Birch Blue Cedar Coral Copper Crystal Delta Echo Elm Golden Green Hazel Indigo Iris Ivory Jade Juniper Lilac Maple Mist Olive Pearl Pine Plum River Rose Ruby Silver Sky Slate Solar Spring Spruce Stone Summer Teal Violet Willow Winter".split()
_NOUNS = "Archive Beacon Bridge Brook Canvas Circuit Compass Creek Deck Docket Dock Field Gallery Garden Grove Harbor Hill Journal Lake Lane Lodge Maple Meadow Orchard Parcel Park Path Pier Pond Portal Ridge Room Route Square Station Summit Terrace Trail Valley Way".split()
_BOARDS = ("Design", "Events", "Operations", "Planning")
_BODIES = (
    "Please review the draft.",
    "The notes are ready.",
    "Please confirm the count.",
    "The file is ready for review.",
)


def _rng(*parts):
    return random.Random(encode([SEED, *parts]))


def _normalize(text):
    return " ".join(text.casefold().split())


def _route(board, start, goal, rng):
    d = distances(board, goal)
    pos, plan = start, ""
    while pos != goal:
        label, pos = rng.choice([(m, q) for m, q in neighbors(board, pos) if d[q] == d[pos] - 1])
        plan += label
    return plan


def _route_choices(route, position, rng):
    # Rotate the whole route to keep length, bends, reversals and repetition identical.
    # Its displacement is nonzero, so only one rotation can reach the pictured goal.
    clockwise = str.maketrans("URDL", "RDLU")
    others = []
    rotated = route
    for _ in range(3):
        rotated = rotated.translate(clockwise)
        others.append(rotated)
    rng.shuffle(others)
    others.insert(position, route)
    return others


def navigation(blocked, train_groups=384, validation_groups=180):
    """One validation case per canonical wall layout; related endpoint variants stay together."""
    used = set(blocked)
    accepted, trial = 0, 0
    while accepted < train_groups + validation_groups:
        trial += 1
        rng = _rng("board", trial)
        height, width = rng.randint(4, 7), rng.randint(4, 7)
        density = rng.uniform(0.19, 0.35)
        board = [
            "".join("#" if rng.random() < density else "." for _ in range(width))
            for _ in range(height)
        ]
        group = board_group(board)
        if group in used:
            continue
        groups = defaultdict(list)
        held = accepted >= train_groups
        index = accepted - train_groups if held else accepted
        counter = index // 4 if held else index
        direction = "UDLR"[counter % 4]
        for r, line in enumerate(board):
            for c, cell in enumerate(line):
                if cell != ".":
                    continue
                origin = (r, c)
                for dest, distance in distances(board, origin).items():
                    if distance == 1:
                        if dict(neighbors(board, origin)).get(direction) == dest:
                            groups[0].append((origin, dest))
                    elif distance == 2:
                        groups[1].append((origin, dest))
                    elif 3 <= distance <= 4:
                        groups[2].append((origin, dest))
                    elif 5 <= distance <= 8:
                        manhattan = abs(r - dest[0]) + abs(c - dest[1])
                        if counter % 2 or distance > manhattan:
                            groups[3].append((origin, dest))
        if len(groups) != 4:
            continue
        used.add(group)
        split = "validation" if held else "train"
        for bucket in [index % 4] if held else range(4):
            origin, goal = rng.choice(groups[bucket])
            truth = {"board": board, "start": origin, "goal": goal}
            route = _route(board, origin, goal, _rng("route", group, bucket))
            prompt = PROMPT
            choices = None
            if not held and (index // 4 + bucket) % 2 == 0:
                choices = _route_choices(route, (index // 8 + bucket) % 4, rng)
                prompt += (
                    "\nCandidate routes: " + ", ".join(choices) + ". "
                    "Submit the complete move string that reaches the orange square."
                )
            row = make_row(
                "inkling_navigation",
                prompt,
                board_image(board, origin, goal),
                truth,
                f"nav2-{group[:20]}-{bucket}",
                group,
                f"procedural-board-{trial}",
                route,
            )
            # A valid plan must terminate when the goal is reached.
            if (
                compute_score(
                    "inkling_navigation", route + "U", row["reward_model"]["ground_truth"]
                )["score"]
                != 0
            ):
                raise ValueError("nonterminal navigation response received full-episode reward")
            if (
                choices
                and sum(
                    compute_score("inkling_navigation", plan, row["reward_model"]["ground_truth"])[
                        "success"
                    ]
                    for plan in choices
                )
                != 1
            ):
                raise ValueError("complete-route actions did not distinguish the pictured goal")
            yield split, row
        accepted += 1


def _request(name, title, contact, i, rng):
    mail_key = WORK_ARGS[name][0]
    board = rng.choice(_BOARDS)
    date = f"2027-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"
    # The operation identifier is visible when a tool needs one.
    record = f"{i + 170142:08d}"
    if name == "email_send_email":
        body = rng.choice(_BODIES)
        args = dict(subject=title, body=body)
        question = rng.choice(
            [
                f'Email {contact} with subject "{title}" and body "{body}"',
                f'Send "{body}" to {contact}. Use "{title}" as the subject.',
            ]
        )
    elif name == "calendar_create_event":
        time = f"{rng.randrange(8, 18):02d}:{rng.choice(['00', '15', '30', '45'])}"
        minutes = str(rng.choice([15, 30, 45, 60, 90]))
        args = dict(event_name=title, event_start=f"{date} {time}:00", duration=minutes)
        question = rng.choice(
            [
                f'Invite {contact} to "{title}" on {date} at {time} for {minutes} minutes.',
                f'Create the {minutes}-minute event "{title}" at {time} on {date}, with {contact}.',
            ]
        )
    elif name == "project_management_create_task":
        lane = rng.choice(["Backlog", "Ready", "Review"])
        args = dict(board=board, list_name=lane, task_name=title, due_date=date)
        question = rng.choice(
            [
                f'Create task "{title}" in {board} under {lane}. Assign it to {contact}, due {date}.',
                f'{contact} needs a new task named "{title}", due {date}, on the {board} board in {lane}.',
            ]
        )
    elif name == "customer_relationship_manager_add_customer":
        status = rng.choice(["Lead", "Prospect", "Active"])
        args = dict(customer_name=title, status=status)
        question = rng.choice(
            [
                f'Add "{title}" to the CRM with status {status} and assign it to {contact}.',
                f'Register "{title}" as a new CRM customer. Set status to {status} and {contact} as assignee.',
            ]
        )
    elif name == "email_forward_email":
        args = dict(email_id=record)
        question = rng.choice(
            [
                f'Forward the "{title}" email with ID {record} to {contact}.',
                f'{contact} needs a forwarded copy of email {record} about "{title}".',
            ]
        )
    else:
        kind, id_key = (
            ("task", "task_id")
            if name == "project_management_update_task"
            else ("CRM customer", "customer_id")
        )
        args = {id_key: record, "field": "assigned_to_email"}
        question = rng.choice(
            [
                f'Reassign the existing {kind} "{title}" with ID {record} to {contact}.',
                f'Make {contact} the new assignee for {kind} {record}, "{title}".',
            ]
        )
    return question, args, mail_key


def workplace(train_groups=672, validation_groups=140):
    """A situation has one request and 3 independently addressed train directories."""
    titles = [f"{a} {b}" for a in _MODIFIERS for b in _NOUNS]
    _rng("titles").shuffle(titles)
    if train_groups + validation_groups > len(titles):
        raise ValueError("requested more independent workplace situations than available")
    for i, title in enumerate(titles[: train_groups + validation_groups]):
        held = i >= train_groups
        index = i - train_groups if held else i
        name = tuple(WORK_ARGS)[index % len(WORK_ARGS)]
        rng = _rng("situation", title)
        contact = rng.choice(_PEOPLE)
        question, args, mail_key = _request(name, title, contact, i, rng)
        group = digest(encode(["office-situation-v2", title]).encode())
        positions = rng.sample(range(4), 3)
        for variant in range(1 if held else 3):
            rng = _rng("directory", group, variant)
            names = rng.sample([p for p in _PEOPLE if p != contact], 3)
            names.insert(positions[variant], contact)
            addresses = [f"staff{n:03d}@example.test" for n in rng.sample(range(1000), 4)]
            picture = png(directory_image(zip(names, addresses, strict=True)))
            truth = {"name": name, "arguments": {**args, mail_key: addresses[positions[variant]]}}
            yield (
                ("validation" if held else "train"),
                make_row(
                    "inkling_workplace",
                    WORK_V2_INSTRUCTION + question,
                    picture,
                    truth,
                    f"work2-{group[:20]}-{variant}",
                    group,
                    f"procedural-office-{i}",
                    encode(truth),
                ),
            )


def _keys(row):
    info = row["extra_info"]
    keys = {
        ("task", info["task_id"]),
        ("group", info["group_id"]),
        ("png", digest(row["images"][0]["bytes"])),
        ("source", row["data_source"], info["source_id"]),
    }
    if row["data_source"] == "inkling_navigation":
        keys.add(("walls", board_group(json.loads(row["reward_model"]["ground_truth"])["board"])))
    else:
        prompt = row["prompt"][0]["content"]
        prefix = WORK_V2_INSTRUCTION if prompt.startswith(WORK_V2_INSTRUCTION) else WORK_INSTRUCTION
        if not prompt.startswith(prefix):
            raise ValueError("unrecognized workplace prompt")
        keys.add(("request", _normalize(prompt[len(prefix) :])))
    return keys


def build(prior_pool, nanoarch_panels, output):
    from archlab.data.inkling_decisions import decision_view

    if sha256_file(prior_pool / "manifest.json") != PARENT_SHA:
        raise ValueError("unexpected v1 manifest")
    prior = json.loads((prior_pool / "manifest.json").read_text())
    blocked = set()
    for filename, props in prior["files"].items():
        if sha256_file(prior_pool / filename) != props["sha256"]:
            raise ValueError(f"v1 data changed: {filename}")
        for row in pq.read_table(prior_pool / filename).to_pylist():
            blocked.update(_keys(row))
    hold_prompts, hold_funcs = set(), set()
    for name, props in prior["nanoarch_panels"].items():
        file = nanoarch_panels / f"{name}.jsonl"
        if sha256_file(file) != props["sha256"]:
            raise ValueError(f"prior panel changed: {name}")
        for line in file.read_text().splitlines():
            entry = json.loads(line)
            hold_prompts.add(_normalize(entry["prompt"]))
            if entry.get("image_sha256"):
                blocked.add(("png", entry["image_sha256"]))
            if entry["task"] == "tools":
                hold_funcs.add(entry["gold"]["name"])
    if set(WORK_ARGS) & hold_funcs:
        raise ValueError("workplace call overlaps an upstream retention tool")
    rows = {"train": [], "validation": []}
    keys = {split: set() for split in rows}
    for generator in (navigation({k[1] for k in blocked if k[0] == "walls"}), workplace()):
        for split, row in generator:
            ids = _keys(row)
            if (
                ids & blocked
                or _normalize(row["prompt"][0]["content"].removeprefix("<image>")) in hold_prompts
            ):
                raise ValueError("generated visual example collides with earlier data")
            if any(k in keys[split] for k in ids if k[0] in ("task", "png")):
                raise ValueError("duplicate generated task or image")
            public, labels, rewards = decision_view(row)
            if (
                public["images"] is not row["images"]
                or len(set(labels)) != 4
                or set(rewards) != {0.0, 1.0}
            ):
                raise ValueError("invalid decision view")
            keys[split].update(ids)
            rows[split].append(row)
    if keys["train"] & keys["validation"]:
        raise ValueError("generated train and validation overlap")
    output.mkdir(parents=True, exist_ok=False)
    files, stats = {}, {}
    for split, examples in rows.items():
        _rng("shuffle", split).shuffle(examples)
        for index, row in enumerate(examples):
            row["extra_info"]["index"] = index
        path = output / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(examples), path, compression="zstd")
        files[path.name] = dict(
            rows=len(examples), sha256=sha256_file(path), bytes=path.stat().st_size
        )
        stats[split] = dict(
            tasks=dict(Counter(r["data_source"] for r in examples)),
            groups=len({r["extra_info"]["group_id"] for r in examples}),
            navigation_with_complete_route_choices=sum(
                "\nCandidate routes: " in r["prompt"][0]["content"] for r in examples
            ),
            workplace_calls=dict(
                Counter(
                    json.loads(r["reward_model"]["ground_truth"])["name"]
                    for r in examples
                    if r["data_source"] == "inkling_workplace"
                )
            ),
        )
    manifest = dict(
        dataset=NAME,
        seed=SEED,
        parent_manifest_sha256=PARENT_SHA,
        nanoarch_panels=prior["nanoarch_panels"],
        files=files,
        splits=stats,
        reference_successes=sum(len(v) for v in rows.values()),
        provenance="New synthetic layouts, directory states and office requests. Workplace tool signatures follow the v1 catalog source Nemotron-RL-agent-workplace_assistant; generated requests and data are original.",
        generator_sha256=sha256_file(__file__),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-pool", type=Path, required=True)
    parser.add_argument("--nanoarch-panels", type=Path, required=True)
    parser.add_argument("--scratch-output", type=Path, required=True)
    options = parser.parse_args()
    print(
        json.dumps(
            build(options.prior_pool, options.nanoarch_panels, options.scratch_output), indent=2
        )
    )
