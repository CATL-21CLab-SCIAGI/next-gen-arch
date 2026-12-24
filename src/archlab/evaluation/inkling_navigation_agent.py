"""Execute native move choices against the public Inkling Mini grid image."""

import io
import math
from collections.abc import Callable, Sequence
from typing import Literal

from PIL import Image, ImageColor

from archlab.data.inkling_navigation import MOVES, neighbors
from archlab.data.inkling_visual_actions import BOARD_CELL_PIXELS, BOARD_COLORS, board_image


def read_board(picture: bytes):
    """Read the documented lossless v1/v2 renderer format from the visible pixels."""
    cell = BOARD_CELL_PIXELS
    colors = {ImageColor.getrgb(rgb): symbol for symbol, rgb in BOARD_COLORS.items()}
    board, markers = [], {}
    with Image.open(io.BytesIO(picture)) as image:
        if (
            image.format != "PNG"
            or image.mode != "RGB"
            or image.width % cell
            or image.height % cell
        ):
            raise ValueError("expected a lossless Inkling RGB board with whole grid cells")
        for r in range(image.height // cell):
            tiles = []
            for c in range(image.width // cell):
                symbol = colors.get(image.getpixel((c * cell + cell // 2, r * cell + cell // 2)))
                if symbol is None:
                    raise ValueError("unrecognized grid tile")
                if symbol in ("start", "goal"):
                    if symbol in markers:
                        raise ValueError(f"duplicate {symbol} marker")
                    markers[symbol] = (r, c)
                    symbol = "."
                tiles.append(symbol)
            board.append("".join(tiles))
    if set(markers) != {"start", "goal"}:
        raise ValueError("expected one start and one goal")
    return board, markers["start"], markers["goal"]


def rollout(
    picture: bytes,
    logits_for_image: Callable[[bytes], Sequence[float]],
    *,
    mode: Literal["greedy", "legal_unvisited"],
    max_moves: int = 32,
) -> dict:
    """Greedily execute UDLR logits. The public tool can forbid walls and repeat visits."""
    if mode not in ("greedy", "legal_unvisited") or not 1 <= max_moves <= 32:
        raise ValueError("invalid navigation mode or move budget")
    board, position, goal = read_board(picture)
    visited = {position}
    route, steps = "", []
    status = "move_limit"
    for _ in range(max_moves):
        adjacent = dict(neighbors(board, position))
        choices = (
            list(MOVES)
            if mode == "greedy"
            else [move for move, dest in adjacent.items() if dest not in visited]
        )
        if not choices:
            status = "dead_end"
            break
        logits = list(map(float, logits_for_image(picture)))
        if len(logits) != len(MOVES) or not all(map(math.isfinite, logits)):
            raise ValueError("expected four finite native UDLR logits")
        scores = dict(zip(MOVES, logits, strict=True))
        move = max(choices, key=scores.__getitem__)
        steps.append(dict(position=position, choices=choices, move=move, logits=logits))
        route += move
        if move not in adjacent:
            status = "collision"
            break
        position = adjacent[move]
        if position == goal:
            status = "reached_goal"
            break
        if position in visited:
            # A repeated position on a deterministic stationary greedy policy forms a cycle.
            status = "cycle"
            break
        visited.add(position)
        picture = board_image(board, position, goal)
    return dict(route=route, status=status, calls=len(steps), steps=steps)


def native_rollout(picture, model, head, processor, cfg, device, *, mode, max_moves=32):
    """Execute the selected native response protocol on the public PNG."""
    from archlab.data.inkling_decisions import MOVE_PROMPT
    from archlab.data.inkling_navigation import PROMPT
    from archlab.training.inkling_rl import generate_final_text, visual_label_prefill, visual_prompt

    if mode == "single_response":
        if max_moves != 32:
            raise ValueError(
                "the single-response protocol uses the recipe's generated-token budget"
            )
        public = {"prompt": [{"role": "user", "content": PROMPT}], "images": [{"bytes": picture}]}
        inputs = visual_prompt(processor, public, cfg, device)
        ids, ended, action = generate_final_text(model, head, processor, inputs, cfg)
        return dict(
            route=action, status="submitted" if ended else "truncated", calls=1, tokens=len(ids)
        )

    def scores(frame):
        public = {
            "prompt": [{"role": "user", "content": MOVE_PROMPT}],
            "images": [{"bytes": frame}],
        }
        inputs = visual_prompt(processor, public, cfg, device)
        logits, *_ = visual_label_prefill(model, head, processor, inputs, tuple(MOVES))
        return logits.tolist()

    return rollout(picture, scores, mode=mode, max_moves=max_moves)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="Rank-8 safetensors head from the run")
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument(
        "--mode", choices=("single_response", "greedy", "legal_unvisited"), required=True
    )
    parser.add_argument("--max-moves", type=int, choices=range(1, 33), metavar="1..32", default=32)
    args = parser.parse_args()

    import yaml
    from safetensors.torch import load_file

    from archlab.training.inkling_mix_screen import load_model

    cfg = yaml.safe_load(args.recipe.read_text())
    device, model, processor, head = load_model(args, cfg, 0)
    if args.adapter:
        head.load_state_dict(load_file(args.adapter))
    head.eval().requires_grad_(False)
    output = native_rollout(
        args.picture.read_bytes(),
        model,
        head,
        processor,
        cfg,
        device,
        mode=args.mode,
        max_moves=args.max_moves,
    )
    print(json.dumps(output))


if __name__ == "__main__":
    main()
