"""Rule reward for the image-grounded Inkling Mini navigation experiment."""

import json
import re
from collections import deque

MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
PROMPT = (
    "<image>\nMove from the green circle to the orange square along a shortest route. "
    "White cells are open and dark cells are walls. Move one cell per letter: "
    "U (up), D (down), L (left), R (right). Reply with only the move letters."
)


def neighbors(board, position):
    row, col = position
    for move, (dr, dc) in MOVES.items():
        r, c = row + dr, col + dc
        if 0 <= r < len(board) and 0 <= c < len(board[r]) and board[r][c] == ".":
            yield move, (r, c)


def distances(board, goal):
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        pos = queue.popleft()
        for _, other in neighbors(board, pos):
            if other not in distance:
                distance[other] = distance[pos] + 1
                queue.append(other)
    return distance


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Score a visual action against private state without invoking external tools."""
    metrics = {"score": 0.0, "success": 0, "acc": 0, "goal_reached": 0, "legal": 0}
    extra_info = extra_info or {}
    if (
        extra_info.get("termination_reason") == "truncated"
        or extra_info.get("finish_reason") == "length"
    ):
        return metrics
    if data_source == "inkling_workplace":
        try:
            call = json.loads(solution_str, object_pairs_hook=_unique_keys)
        except (ValueError, RecursionError):
            return metrics
        expected = json.loads(ground_truth)
        if (
            not isinstance(call, dict)
            or set(call) != {"name", "arguments"}
            or call["name"] != expected["name"]
        ):
            return metrics
        args = call["arguments"]
        target = expected["arguments"]
        if (
            not isinstance(args, dict)
            or set(args) != set(target)
            or not all(isinstance(v, str) for v in args.values())
        ):
            return metrics
        matches = sum(args[key].strip() == value for key, value in target.items())
        exact = int(matches == len(target))
        metrics.update(
            score=1.0 if exact else 0.25 * matches / len(target),
            success=exact,
            acc=exact,
            goal_reached=exact,
            legal=1,
        )
        return metrics
    if data_source != "inkling_navigation":
        raise ValueError(f"unexpected data source {data_source!r}")
    plan = solution_str.strip().upper()
    if re.fullmatch(r"[UDLR]{1,32}", plan) is None:
        return metrics
    task = json.loads(ground_truth)
    board, start, goal = task["board"], tuple(task["start"]), tuple(task["goal"])
    distance = distances(board, goal)
    position = start
    for move in plan:
        if position == goal:
            return metrics
        position = dict(neighbors(board, position)).get(move)
        if position is None:
            return metrics
    metrics["legal"] = 1
    if position == goal:
        optimal = int(len(plan) == distance[start])
        metrics.update(score=1.0 if optimal else 0.75, success=optimal, acc=optimal, goal_reached=1)
    else:
        progress = max(0, distance[start] - distance[position]) / distance[start]
        metrics["score"] = 0.25 * progress
    return metrics


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate argument")
        result[key] = value
    return result
