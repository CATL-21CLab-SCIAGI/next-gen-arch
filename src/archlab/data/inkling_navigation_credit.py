"""Bounded partial credit for training on complete shortest-route attempts."""

import json
import re

from archlab.data.inkling_navigation import distances, neighbors


def shortest_prefix_credit(solution: str, ground_truth: str, *, ended: bool) -> float:
    """Return auxiliary credit only for a legal shortest prefix of a failed route.

    Use the same letter normalization as the task verifier. An attempt must use
    exactly the shortest-route length. Retracing, passing the goal, or continuing
    past a collision disqualifies the entire attempt. A successful route earns
    its binary task reward separately.
    """
    route = solution.strip().upper()
    if not ended or re.fullmatch(r"[UDLR]{1,32}", route) is None:
        return 0.0
    task = json.loads(ground_truth)
    board = task["board"]
    position = tuple(task["start"])
    goal = tuple(task["goal"])
    distance = distances(board, goal)
    required = distance.get(position)
    if len(route) != required:
        return 0.0

    seen = {position}
    prefix = 0
    for index, move in enumerate(route):
        if position == goal:
            return 0.0
        following = dict(neighbors(board, position)).get(move)
        if following is None:
            if index + 1 < len(route):
                return 0.0
            break
        if following in seen:
            return 0.0
        if index == prefix and distance.get(following) == distance[position] - 1:
            prefix += 1
        position = following
        seen.add(position)

    return 0.0 if position == goal else 0.20 * prefix / len(route)
