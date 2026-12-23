import json

import pytest

from archlab.data.inkling_navigation_credit import shortest_prefix_credit


BOARD = json.dumps({"board": ["....", "...."], "start": [0, 0], "goal": [0, 3]})


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        (" rrD ", 0.2 * 2 / 3),
        ("RRU", 0.2 * 2 / 3),
        ("RDR", 0.2 / 3),
        ("RRR", 0.0),
        ("RR", 0.0),
        ("RRRR", 0.0),
        ("RRL", 0.0),
        ("RUR", 0.0),
        ("R D", 0.0),
    ],
)
def test_prefix_credit_requires_complete_attempt(route, expected):
    assert shortest_prefix_credit(route, BOARD, ended=True) == pytest.approx(expected)
    assert shortest_prefix_credit(route, BOARD, ended=False) == 0.0
