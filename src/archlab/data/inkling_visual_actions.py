"""Build the v1 image-grounded RL pool from the SCIAGI catalog's pinned training data."""

import argparse
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from archlab.artifacts import sha256_file
from archlab.data.inkling_navigation import PROMPT, compute_score, distances, neighbors

NAME = "inkling-mini-visual-actions-v1"
SEED = 639
SOURCES = {
    "ad41f06665d6": (
        "ad2c929b2dfd64ca30afb4d60e2f69a5a1919c4d",
        {"data/train.jsonl": "ebc81871f5640607c1b4fdd0c57ab35102c630de7bfbbc07b96fa512aa33ae59"},
    ),
    "1b5562f79de6": (
        "c86a908379e0a361a573c395e175d3c1aa128e6c",
        {
            "train.jsonl": "cb64a4eca977c049f5b64a5d3346fcb560ed20cdf186b31135a9b332320c26c8",
            "validation.jsonl": "6cce92f9cd8807983c4aa8f1006d5fab5e8c4f16ae28b90222739d98905df01b",
        },
    ),
}
# These narrow mock actions have enough visible context to reconstruct every argument.
ACTIONS = {
    "email_send_email": ("recipient", "subject", "body"),
    "project_management_create_task": (
        "assigned_to_email",
        "board",
        "list_name",
        "task_name",
        "due_date",
    ),
    "customer_relationship_manager_add_customer": ("assigned_to_email", "customer_name", "status"),
}
WORK_INSTRUCTION = (
    "<image>\nThis is the current staff directory for a simulated workplace. "
    "Use its mailboxes. Today is November 30, 2023. Output only one JSON object "
    'with keys "name" and "arguments". All arguments are strings. Use YYYY-MM-DD for dates. '
    'Use "Backlog" for the backlog and "Lead" for a new lead. Available functions:\n'
    + "\n".join(f"{name}({', '.join(args)})" for name, args in ACTIONS.items())
    + "\nRequest: "
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


BOARD_CELL_PIXELS = 32
BOARD_COLORS = {".": "#ffffff", "#": "#303741", "start": "#008354", "goal": "#f07d13"}


def board_image(board, start, goal):
    cell = BOARD_CELL_PIXELS
    image = Image.new("RGB", (len(board[0]) * cell, len(board) * cell), "white")
    draw = ImageDraw.Draw(image)
    for r, row in enumerate(board):
        for c, tile in enumerate(row):
            x, y = c * cell, r * cell
            draw.rectangle(
                (x, y, x + cell - 1, y + cell - 1),
                fill=BOARD_COLORS["#" if tile == "#" else "."],
                outline="#abb3bd",
            )
            marker = x + 5, y + 5, x + cell - 6, y + cell - 6
            if (r, c) == start:
                draw.ellipse(marker, fill=BOARD_COLORS["start"])
            if (r, c) == goal:
                draw.rectangle(marker, fill=BOARD_COLORS["goal"])
    return png(image)


def board_group(board):
    # Group rotations and reflections of the same walls before allocating any endpoints.
    orientations = []
    for _ in range(4):
        orientations.extend(("/".join(board), "/".join(row[::-1] for row in board)))
        board = ["".join(row) for row in zip(*board[::-1], strict=True)]
    return digest(min(orientations).encode())


def normalize_board(meta):
    if meta["source_dataset"] == "maze":
        grid = meta["grid"]
        start, goal, wall = (meta[k] for k in ("start", "goal", "wall"))
    else:
        grid = meta["matrix"]
        start, goal, wall = "*", "#", "X"
    positions = {
        tile: (r, c)
        for r, row in enumerate(grid)
        for c, tile in enumerate(row)
        if tile in (start, goal)
    }
    board = ["".join("#" if cell == wall else "." for cell in row) for row in grid]
    return board, positions[start], positions[goal]


def make_row(family, prompt, picture, truth, task_id, group, source_id, oracle):
    ground_truth = encode(truth)
    if compute_score(family, oracle, ground_truth)["success"] != 1:
        raise ValueError(f"reference failed for {task_id}")
    return {
        "data_source": family,
        "prompt": [{"role": "user", "content": prompt}],
        "images": [{"bytes": picture}],
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {"task_id": task_id, "group_id": group, "source_id": source_id},
    }


def navigation_rows(path):
    seen = set()
    for line in path.open():
        row = json.loads(line)
        meta = row["metadata"]
        kind = meta["source_dataset"]
        if kind not in ("maze", "shortest_path"):
            continue
        board, start, goal = normalize_board(meta)
        distance = distances(board, goal)
        if start not in distance:
            if kind != "shortest_path" or row["answer"] != "infeasible":
                raise ValueError(f"source disagrees on reachability: {row['uuid']}")
            continue
        length = meta["shortest_path_length"] if kind == "maze" else len(meta["solution"])
        if length != distance[start]:
            raise ValueError(f"source disagrees on optimal distance: {row['uuid']}")
        group = board_group(board)
        if group in seen:
            continue
        seen.add(group)
        rng = random.Random(f"{SEED}:{group}")
        split = "validation" if int(group[:8], 16) % 8 == 0 else "train"
        # Keep the source endpoints, then sample up to three unique pairs per distance bucket.
        pairs = [(start, goal)]
        buckets = defaultdict(list)
        for dest in sorted(distance):
            for origin, n in sorted(distances(board, dest).items()):
                if 1 <= n <= 12 and (origin, dest) != (start, goal):
                    buckets[sum(n > bound for bound in (1, 3, 6))].append((origin, dest))
        for bucket in buckets.values():
            pairs.extend(rng.sample(bucket, k=min(len(bucket), 3)))
        for i, (origin, dest) in enumerate(pairs):
            d = distances(board, dest)
            p, plan = origin, ""
            while p != dest:
                move, p = next((m, q) for m, q in neighbors(board, p) if d[q] == d[p] - 1)
                plan += move
            truth = {"board": board, "start": origin, "goal": dest}
            yield (
                split,
                make_row(
                    "inkling_navigation",
                    PROMPT,
                    board_image(board, origin, dest),
                    truth,
                    f"nav-{group[:20]}-{i}",
                    group,
                    row["uuid"],
                    plan,
                ),
            )


def workplace_tasks(path):
    for line in path.open():
        row = json.loads(line)
        calls = row["ground_truth"]
        if len(calls) != 1 or calls[0]["name"] not in ACTIONS:
            continue
        name, args = calls[0]["name"], json.loads(calls[0]["arguments"])
        if set(args) != set(ACTIONS[name]) or not all(isinstance(v, str) for v in args.values()):
            continue
        inputs = row["responses_create_params"]["input"]
        if [m["role"] for m in inputs] != ["system", "user"]:
            continue
        email = args[ACTIONS[name][0]]
        contact = email.partition(".")[0]
        question = inputs[1]["content"]
        if not email.endswith("@atlas.com") or not re.search(
            rf"\b{re.escape(contact)}\b", question, re.I
        ):
            continue
        yield row["id"], question, name, args, contact


DIRECTORY_SIZE = (414, 160)
DIRECTORY_ROW_HEIGHT = 38
DIRECTORY_MAILBOX_X = 140


def directory_image(entries):
    """Render the v1 directory at its published pixel positions."""
    image = Image.new("RGB", DIRECTORY_SIZE, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    for i, (person, mailbox) in enumerate(entries):
        y = 5 + DIRECTORY_ROW_HEIGHT * i
        draw.text((8, y), person.title(), font=font, fill="black")
        draw.text((DIRECTORY_MAILBOX_X, y), mailbox, font=font, fill="black")
    return image


def workplace_rows(root):
    train = list(workplace_tasks(root / "train.jsonl"))
    validation = list(workplace_tasks(root / "validation.jsonl"))
    contacts = sorted({task[-1] for task in train})
    used_groups, used_prompts = set(), set()
    # Reserve the publisher's held-out tasks before admitting a training action or paraphrase.
    for split, tasks in (("validation", validation), ("train", train)):
        for index, question, name, args, contact in tasks:
            group = digest(encode([name, args]).encode())
            prompt_key = " ".join(question.casefold().split())
            if group in used_groups or prompt_key in used_prompts:
                continue
            used_groups.add(group)
            used_prompts.add(prompt_key)
            # Change the mailbox on each rendering so the photograph carries necessary state.
            for variant in range(3 if split == "train" else 1):
                rng = random.Random(f"{SEED}:{group}:{variant}")
                staff = [contact, *rng.sample([c for c in contacts if c != contact], 3)]
                rng.shuffle(staff)
                mail = {
                    person: f"staff{n:03d}@example.test"
                    for person, n in zip(staff, rng.sample(range(1000), 4), strict=True)
                }
                image = directory_image([(person, mail[person]) for person in staff])
                truth = {"name": name, "arguments": {**args, ACTIONS[name][0]: mail[contact]}}
                yield (
                    split,
                    make_row(
                        "inkling_workplace",
                        WORK_INSTRUCTION + question,
                        png(image),
                        truth,
                        f"work-{group[:20]}-{variant}",
                        group,
                        f"{split}:{index}",
                        encode(truth),
                    ),
                )


def build(catalog, evaluation, output):
    html = catalog.read_bytes()
    embedded = re.search(
        rb'<script id="catalog-data" type="application/json">(.*?)</script>', html, re.S
    )
    records = {r["id"]: r for r in json.loads(embedded[1])["records"]}
    roots, provenance = {}, {}
    for record_id, (rev, hashes) in SOURCES.items():
        entry = records[record_id]
        root = Path(
            next(loc["local_path"] for loc in entry["locations"] if loc["check"] == "present")
        )
        receipt = json.loads((root / "_DOWNLOAD_COMPLETE.json").read_text())
        if receipt["hf_revision"] != rev or any(
            sha256_file(root / name) != h for name, h in hashes.items()
        ):
            raise ValueError(f"source identity mismatch for {entry['name']}")
        roots[record_id] = root
        provenance[record_id] = {
            "publisher": "NVIDIA",
            "name": entry["name"],
            "license": "CC BY 4.0",
            "url": entry["sources"][0],
            "revision": rev,
            "sha256": hashes,
        }
    rows = {"train": [], "validation": []}
    for split, row in navigation_rows(roots["ad41f06665d6"] / "data/train.jsonl"):
        rows[split].append(row)
    for split, row in workplace_rows(roots["1b5562f79de6"]):
        rows[split].append(row)

    holdout_prompts, holdout_images, holdout_tools = set(), set(), set()
    panels = {}
    for name in ("selection", "confirmation"):
        panel = evaluation / f"{name}.jsonl"
        panel_rows = [json.loads(line) for line in panel.read_text().splitlines()]
        panels[name] = {"rows": len(panel_rows), "sha256": sha256_file(panel)}
        for sample in panel_rows:
            holdout_prompts.add(" ".join(sample["prompt"].casefold().split()))
            holdout_images.add(sample.get("image_sha256", ""))
            if sample["task"] == "tools":
                holdout_tools.add(sample["gold"]["name"])
    if holdout_tools & ACTIONS.keys():
        raise ValueError("tool name overlaps a Nanoarch holdout")
    groups, images, summary = {}, {}, {}
    for split, records in rows.items():
        random.Random(SEED).shuffle(records)
        groups[split] = {r["extra_info"]["group_id"] for r in records}
        images[split] = {digest(r["images"][0]["bytes"]) for r in records}
        prompts = {
            " ".join(r["prompt"][0]["content"].removeprefix("<image>").casefold().split())
            for r in records
        }
        if images[split] & holdout_images or prompts & holdout_prompts:
            raise ValueError("training pool overlaps a Nanoarch holdout")
        for i, row in enumerate(records):
            row["extra_info"]["index"] = i
        summary[split] = {
            "tasks": dict(Counter(r["data_source"] for r in records)),
            "groups": len(groups[split]),
        }
    if groups["train"] & groups["validation"] or images["train"] & images["validation"]:
        raise ValueError("split overlap")
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, records in rows.items():
        path = output / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(records), path, compression="zstd")
        files[path.name] = {
            "sha256": sha256_file(path),
            "rows": len(records),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "dataset": NAME,
        "seed": SEED,
        "sources": provenance,
        "catalog_sha256": digest(html),
        "nanoarch_panels": panels,
        "files": files,
        "splits": summary,
        "reference_successes": sum(map(len, rows.values())),
        "modifications": "Re-rendered train grids with original and resampled reachable endpoints. Adapted three single-call workplace tasks with a visible synthetic staff directory and replaced recipient mailboxes.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--nanoarch-evaluation", type=Path, required=True)
    parser.add_argument(
        "--scratch-output", type=Path, required=True, help="New node-local staging directory"
    )
    args = parser.parse_args()
    print(json.dumps(build(args.catalog, args.nanoarch_evaluation, args.scratch_output), indent=2))


if __name__ == "__main__":
    main()
