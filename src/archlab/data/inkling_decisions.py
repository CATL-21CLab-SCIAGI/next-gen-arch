"""Four-action training view of the immutable Inkling Mini visual-action pool."""

import io
import json
import re

from PIL import Image

from archlab.data.inkling_navigation import MOVES, PROMPT, compute_score, distances, neighbors
from archlab.data.inkling_visual_actions import (
    ACTIONS,
    DIRECTORY_MAILBOX_X,
    DIRECTORY_ROW_HEIGHT,
    DIRECTORY_SIZE,
    WORK_INSTRUCTION,
    directory_image,
)

MOVE_PROMPT = (
    "<image>\nMove the green circle one cell toward the orange square along a shortest route. "
    "White cells are open and dark cells are walls. Commit one move by replying with a single "
    "letter: U (up), D (down), L (left), or R (right)."
)
_ROUTE = (
    "<image>\nRoute the following simulated workplace request to the staff member who should "
    "receive the email or be assigned the work. The four staff directory rows are A, B, C, D "
    "from top to bottom. Commit the routing action by replying with just the row letter.\nRequest: "
)


def _mailbox_row(picture: bytes, mailbox: str) -> int:
    if not re.fullmatch(r"staff[0-9]{3}@example\.test", mailbox):
        raise ValueError("unexpected v1 staff mailbox")
    width, _ = DIRECTORY_SIZE
    height = DIRECTORY_ROW_HEIGHT
    reference = directory_image([("", mailbox)]).crop((DIRECTORY_MAILBOX_X, 0, width, height))
    pixels = reference.tobytes()
    with Image.open(io.BytesIO(picture)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != DIRECTORY_SIZE:
            raise ValueError("unexpected v1 directory image")
        matches = [
            row
            for row in range(4)
            if image.crop((DIRECTORY_MAILBOX_X, row * height, width, (row + 1) * height)).tobytes()
            == pixels
        ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one matching mailbox row, found {len(matches)}")
    return matches[0]


def decision_view(row: dict) -> tuple[dict, tuple[str, ...], tuple[float, ...]]:
    """Return a public prompt with its original image, four fixed actions and private rewards."""
    family = row["data_source"]
    truth = json.loads(row["reward_model"]["ground_truth"])
    text = row["prompt"][0]["content"]
    if family == "inkling_navigation" and "\nCandidate routes: " in text:
        match = re.fullmatch(
            re.escape(PROMPT) + r"\nCandidate routes: ([UDLR]+(?:, [UDLR]+){3})\. "
            r"Submit the complete move string that reaches the orange square\.",
            text,
        )
        if not match:
            raise ValueError("invalid complete-route menu")
        routes = match[1].split(", ")
        labels = tuple("ABCD")
        rewards = tuple(
            float(compute_score(family, plan, row["reward_model"]["ground_truth"])["success"])
            for plan in routes
        )
        if len(set(routes)) != 4 or sum(rewards) != 1:
            raise ValueError("expected exactly one successful complete route")
        prompt = (
            "<image>\nSelect a shortest complete route from the green circle to the orange square. "
            "White cells are open and dark cells are walls. U, D, L, R mean up, down, left, right. "
            "Reply with the choice letter.\n"
            + "\n".join(f"{label}. {route}" for label, route in zip(labels, routes, strict=True))
        )
    elif family == "inkling_navigation":
        board, start, goal = truth["board"], tuple(truth["start"]), tuple(truth["goal"])
        distance = distances(board, goal)
        if distance.get(start, 0) <= 0:
            raise ValueError("expected distinct reachable endpoints")
        optimal = {
            move for move, dst in neighbors(board, start) if distance[dst] == distance[start] - 1
        }
        labels = tuple(MOVES)
        rewards = tuple(float(move in optimal) for move in labels)
        prompt = MOVE_PROMPT
    elif family == "inkling_workplace":
        (message,) = row["prompt"]
        prefix, schemas, instruction = WORK_INSTRUCTION, ACTIONS, _ROUTE
        if not message["content"].startswith(prefix):
            from archlab.data.inkling_visual_expansion import WORK_ARGS, WORK_V2_INSTRUCTION

            prefix, schemas = WORK_V2_INSTRUCTION, WORK_ARGS
            instruction = (
                "<image>\nWhich staff member should receive the email, attend the event, or "
                "be assigned the work requested below? Directory rows are A, B, C, D from "
                "top to bottom. Commit the routing action by replying with just the row letter.\nRequest: "
            )
        if message["role"] != "user" or not message["content"].startswith(prefix):
            raise ValueError("unexpected workplace request")
        prompt = instruction + message["content"][len(prefix) :]
        mailbox = truth["arguments"][schemas[truth["name"]][0]]
        (picture,) = row["images"]
        match = _mailbox_row(picture["bytes"], mailbox)
        labels = tuple("ABCD")
        rewards = tuple(float(i == match) for i in range(4))
    else:
        raise ValueError(f"unsupported visual-action family {family!r}")
    public = {
        "data_source": family,
        "prompt": [{"role": "user", "content": prompt}],
        "images": row["images"],
        "extra_info": {
            k: row["extra_info"][k]
            for k in ("task_id", "group_id", "source_id", "index")
            if k in row["extra_info"]
        },
    }
    return public, labels, rewards
