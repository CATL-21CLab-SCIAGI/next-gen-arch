"""Run one public native Inkling request with an optional named visual tool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file

from archlab.artifacts import sha256_file
from archlab.data.inkling_navigation import PROMPT
from archlab.training import inkling_rl as rl
from archlab.training.inkling_mix_screen import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-sha256", help="Expected SHA256 of the adapter file")
    parser.add_argument(
        "--tool",
        choices=[rl.NAVIGATION_TOOL, rl.WORKPLACE_TOOL],
        help="Application-selected operation",
    )
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt", help="A single public user turn")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    if bool(args.adapter) != bool(args.adapter_sha256):
        parser.error("supply both --adapter and --adapter-sha256 to load a policy")
    if args.tool and (not args.adapter or not args.image):
        parser.error("a visual tool requires a signed adapter and image")
    if not args.prompt and args.tool != rl.NAVIGATION_TOOL:
        parser.error("provide --prompt for a general or workplace request")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    text = args.prompt if args.prompt is not None else PROMPT
    if args.image and "<image>" not in text:
        text = "<image>\n" + text
    images = [{"bytes": args.image.read_bytes()}] if args.image else []
    messages = [{"role": "user", "content": text}]
    cfg = dict(
        adapter_rank=8,
        max_prompt_tokens=4096,
        max_new_tokens=args.max_new_tokens,
        reasoning_effort="none",
    )
    if args.adapter and sha256_file(args.adapter) != args.adapter_sha256:
        parser.error("adapter digest differs from --adapter-sha256")
    device, model, processor, head = load_model(args, cfg, args.gpu)
    if args.adapter:
        head.load_state_dict(load_file(args.adapter))
        head.eval()
    else:
        head = None
    workplace = args.tool == rl.WORKPLACE_TOOL
    selector = rl.workplace_adapter_for_request if workplace else rl.navigation_adapter_for_request
    active = selector(head, tool=args.tool, messages=messages, images=images)
    ids, ended, content = rl.generate_request(
        model,
        None if workplace else head,
        processor,
        messages,
        images,
        cfg,
        device,
        tool=args.tool,
        workplace_adapter=head if workplace else None,
    )
    print(
        json.dumps(
            dict(
                content=content,
                ended=ended,
                token_ids=ids,
                applied_adapter_sha256=args.adapter_sha256 if active is not None else None,
            )
        )
    )


if __name__ == "__main__":
    main()
