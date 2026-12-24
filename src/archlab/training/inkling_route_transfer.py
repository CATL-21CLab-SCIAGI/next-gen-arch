"""Train Inkling's navigation head on frozen native observations and checked route targets."""

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import torch
from filelock import FileLock
from omegaconf import OmegaConf
from safetensors.torch import load_file
from transformers import LogitsProcessor
from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap

from archlab.artifacts import atomic_write_json, sha256_file
from archlab.data.inkling_navigation import MOVES, compute_score, neighbors
from archlab.training import inkling_rl as rl
from archlab.training.inkling_episode import grpo_loss, navigation_tree, route_distillation_loss
from archlab.training.inkling_mix_screen import hash_order, save_adapter
from archlab.training.storage import require_oss_mount


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


class PrefixTokens(LogitsProcessor):
    def __init__(self, prompt_length, tokens):
        self.offset = prompt_length
        self.tokens = tokens

    def __call__(self, input_ids, scores):
        j = input_ids.size(-1) - self.offset
        forced = torch.full_like(scores, -torch.inf)
        forced[:, self.tokens[j]] = 0.0
        return forced


@torch.no_grad()
def capture_route(model, head, processor, inputs, route, truth, generation_config):
    tok = processor.tokenizer
    end = tok.convert_tokens_to_ids("<|end_message|>")
    ids = tok.encode(route, add_special_tokens=False) + [end]
    prefix = inputs.input_ids[0].tolist()
    require(
        rl.submitted_action(tok, ids, prefix, end) == route
        and compute_score("inkling_navigation", route, truth)["success"],
        "target tokens must decode to a verified complete route",
    )
    hidden = []
    base = []

    def hook(_m, args, raw):
        hidden.append(args[0][:, -1, :].detach().cpu())
        base.append(raw[:, -1, :].detach().cpu())
        return raw.float() + head(args[0])

    with model.lm_head.register_forward_hook(hook):
        gen = model.generate(
            **inputs,
            generation_config=generation_config(len(ids)),
            logits_processor=[PrefixTokens(len(prefix), ids)],
        )
    require(
        gen.sequences[0, len(prefix) :].tolist() == ids and len(gen.logits) == len(ids),
        "native teacher forcing changed the target sequence",
    )
    # Check each native unprocessed full vocabulary prior to teacher-forcing.
    delta = max(
        float(
            (native - model.logit_softcap(bb.to(native.device).float() + head(h.to(native.device))))
            .abs()
            .max()
        )
        for native, bb, h in zip(gen.logits, base, hidden, strict=True)
    )
    require(delta < 1e-4, f"native route logit replay error {delta}")
    return torch.cat(hidden), torch.cat(base), torch.tensor(ids), delta


def draw(tree, logp, board_case, step, seed, group_size):
    cdf = logp.detach().double().exp().cumsum(-1)
    cdf[:, -1] = 1
    generator = torch.Generator().manual_seed(
        int.from_bytes(hash_order("route-transfer/" + str(seed), step)[:8], "big") % (2**63 - 1)
    )
    tapes = torch.rand(group_size, board_case["distance"], generator=generator, dtype=torch.float64)
    state_index = {position: index for index, position in enumerate(tree.positions)}
    leaves = {r: i for i, r in enumerate(tree.routes)}
    samples = []
    for tape in tapes:
        position = tuple(board_case["start"])
        route = ""
        for uniform in tape:
            action = tuple(MOVES)[
                int(torch.searchsorted(cdf[state_index[position]], uniform, right=True))
            ]
            route += action
            if route in leaves:
                break
            position = dict(neighbors(board_case["board"], position))[action]
        samples.append(leaves[route])
    return samples


def train(args):
    directory = args.output / f"{args.arm}-{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".training.lock", timeout=0):
        receipt = directory / ("admission.json" if args.phase == "admission" else "train.json")
        if receipt.is_file():
            completed = read(receipt)
            require(
                completed["contract_sha256"] == sha256_file(args.contract)
                and completed["cohort_sha256"] == sha256_file(args.cohort)
                and sha256_file(completed["adapter"]) == completed["adapter_sha256"]
                and sha256_file(completed["optimizer"]) == completed["optimizer_sha256"]
                and sha256_file(directory / f"{args.phase}-updates.jsonl")
                == completed["log_sha256"],
                "completed training receipt differs from inputs or outputs",
            )
            return completed
        return _train_phase(args, directory)


def _train_phase(args, directory):
    seed, arm, phase = args.seed, args.arm, args.phase
    output = args.output
    if phase not in ("admission", "continuation") or arm not in ("exact", "transfer"):
        raise ValueError("unknown training phase or objective")
    contract = read(args.contract)
    cohort = read(args.cohort)
    if sha256_file(args.cohort) != contract["cohort_sha256"] or seed not in contract["seeds"]:
        raise ValueError("training cohort differs from the contract")
    rows = cohort["train"][str(seed)]
    base = {"decision_epsilon": contract["epsilon"], "temperature": contract["temperature"]}
    checkpoint_root = Path(read(args.storage_layout)["checkpoints"])
    init = checkpoint_root / contract["init"]
    require(
        sha256_file(init) == contract["initial_adapter_sha256"], "initial adapter checksum mismatch"
    )
    weights = load_file(init)
    vocab, rank = weights["up.weight"].shape
    head = rl.OutputAdapter(weights["down.weight"].size(1), vocab, rank)
    head.load_state_dict(weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=contract["learning_rate"], weight_decay=0)
    softcap = Inkling2Softcap(
        read(args.parent / "config.json")["text_config"]["final_logit_softcapping"]
    )
    clip = OmegaConf.create(
        dict(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2, global_batch_info={})
    )
    first, end = (
        (0, contract["admission_updates"])
        if phase == "admission"
        else (contract["admission_updates"], contract["updates"])
    )
    if first:
        gate = read(output / "admission.json")
        receipt = read(directory / "admission.json")
        require(
            gate["passed"]
            and gate["receipts"][directory.name] == sha256_file(directory / "admission.json")
            and receipt["log_sha256"] == sha256_file(directory / "admission-updates.jsonl")
            and receipt["contract_sha256"] == sha256_file(args.contract),
            "continuation requires this contract’s completed admission",
        )
        require(
            sha256_file(receipt["optimizer"]) == receipt["optimizer_sha256"]
            and sha256_file(receipt["adapter"]) == receipt["adapter_sha256"],
            "admission checkpoint mismatch",
        )
        head.load_state_dict(load_file(receipt["adapter"]))
        optimizer.load_state_dict(
            torch.load(receipt["optimizer"], map_location="cpu", weights_only=True)
        )
        require(
            all(float(s["step"]) == first for s in optimizer.state.values()),
            "unexpected restored optimizer step",
        )
    receipts = []
    attempt = uuid4().hex
    drawfile = directory / f"{phase}-{attempt}.partial.jsonl"
    with drawfile.open("x") as out:
        for i in range(first, end):
            board_case = rows[i]
            meta = read(output / "census" / f"{seed}-{i:02}.json")
            feature_file = args.features / Path(meta["path"]).name
            require(
                board_case["task_id"] == meta["task_id"]
                and board_case["group_id"] == meta["group_id"]
                and sha256_file(feature_file) == meta["sha256"],
                "frozen feature identity mismatch",
            )
            features = load_file(feature_file)
            tree = navigation_tree(
                board_case["board"],
                board_case["start"],
                board_case["goal"],
                horizon=board_case["distance"],
            )
            require(
                tree.positions == tuple(map(tuple, meta["positions"])),
                "reachable states differ from native captures",
            )
            ids = meta["choice_ids"]
            logits = softcap(
                features["base"]
                + torch.nn.functional.linear(
                    head.down(features["hidden"].float()), head.up.weight[ids]
                )
            )
            replay_error = None
            if i == 0:
                replay_error = float((logits.detach() - features["native"]).abs().max())
                require(replay_error < 1e-4, f"initial native logit replay error {replay_error}")
            logp = rl.decision_log_probs(logits, base)
            selected = draw(tree, logp, board_case, i + 1, seed, contract["group_size"])
            rl_loss, success_probability = grpo_loss(
                tree, logp, clip_config=clip, group_size=contract["group_size"]
            )
            route_logits = {}
            targets = {}
            # Both arms compute the public-format likelihood diagnostic on identical verified targets.
            with torch.set_grad_enabled(arm == "transfer"):
                for route in meta["native_tokens"]:
                    route_logits[route] = softcap(
                        features[route + ".base"].float() + head(features[route + ".hidden"])
                    )
                    targets[route] = features[route + ".targets"]
                auxiliary_loss = route_distillation_loss(tree, logp, route_logits, targets)
            loss = (
                rl_loss + contract["distillation_weight"] * auxiliary_loss
                if arm == "transfer"
                else rl_loss
            )
            require(
                torch.isfinite(loss) and 0 < success_probability < 1,
                "board has no finite mixed outcome distribution",
            )
            optimizer.zero_grad(set_to_none=True)
            rl_norm = auxiliary_norm = None
            if i < contract["admission_updates"]:

                def gradient_norm(term):
                    gradients = torch.autograd.grad(
                        term, tuple(head.parameters()), retain_graph=True
                    )
                    return float(
                        torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
                    )

                rl_norm = gradient_norm(rl_loss)
                if arm == "transfer":
                    auxiliary_norm = gradient_norm(auxiliary_loss)
            loss.backward()
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), contract["grad_clip"], error_if_nonfinite=True
                )
            )
            optimizer.step()
            sampled = tree.success[selected].int().tolist()
            rec = dict(
                step=i + 1,
                task_id=board_case["task_id"],
                distance=board_case["distance"],
                seed=seed,
                arm=arm,
                p_success=success_probability,
                successes=sampled,
                routes=[tree.routes[j] for j in selected],
                terminals=len(tree.routes),
                winning_routes=int(tree.success.sum()),
                native_replay_error=replay_error,
                aux_nll=float(auxiliary_loss.detach()),
                grpo=float(rl_loss.detach()),
                loss=float(loss.detach()),
                aux_tokens=meta["route_token_budget"],
                gradient_norm=norm,
                rl_gradient_norm=rl_norm,
                auxiliary_gradient_norm=auxiliary_norm,
            )
            out.write(json.dumps(rec, allow_nan=False) + "\n")
            out.flush()
            receipts.append(rec)
            print(
                "step",
                i + 1,
                "reward",
                sum(sampled),
                "/4",
                "p",
                round(success_probability, 4),
                "aux",
                round(float(auxiliary_loss.detach()), 3),
                "grad",
                round(norm, 3),
                flush=True,
            )
    dest = checkpoint_root / contract["name"] / directory.name / f"checkpoint-{end}"
    if dest.exists():
        # A previously interrupted OSS upload may have left partial files.
        dest = dest / f"retry-{attempt}"
    require_oss_mount(dest)
    adapter = dest / "adapter.safetensors"
    adapter_sha256 = save_adapter(head, adapter)
    optimizer_file = dest / "optimizer.pt"
    with tempfile.TemporaryDirectory() as temp:
        staged = Path(temp) / "optim.pt"
        torch.save(optimizer.state_dict(), staged)
        optimizer_sha256 = sha256_file(staged)
        with staged.open("rb") as source, optimizer_file.open("xb") as published:
            shutil.copyfileobj(source, published)
        require(
            sha256_file(optimizer_file) == optimizer_sha256, "optimizer readback checksum mismatch"
        )
    prior = (
        [json.loads(x) for x in (directory / "admission-updates.jsonl").read_text().splitlines()]
        if first
        else []
    )
    records = prior + receipts
    require(
        len(records) == end and all(float(s["step"]) == end for s in optimizer.state.values()),
        "optimizer update count mismatch",
    )
    journal = directory / f"{phase}-updates.jsonl"
    drawfile.replace(journal)
    changed_parameters = {k: not torch.equal(weights[k], v) for k, v in head.state_dict().items()}
    admission = records[: contract["admission_updates"]]
    summary = dict(
        seed=seed,
        arm=arm,
        phase=phase,
        updates=end,
        adapter=str(adapter),
        adapter_sha256=adapter_sha256,
        optimizer=str(optimizer_file),
        optimizer_sha256=optimizer_sha256,
        changed=all(changed_parameters.values()),
        changed_parameters=changed_parameters,
        positive=sum(sum(receipt["successes"]) for receipt in records),
        sampled=contract["group_size"] * end,
        nonzero_gradients=sum(receipt["gradient_norm"] > 0 for receipt in records),
        admission_nonzero_rl_gradients=sum(
            math.isfinite(r["rl_gradient_norm"]) and r["rl_gradient_norm"] > 0 for r in admission
        ),
        admission_nonzero_auxiliary_gradients=sum(
            r["auxiliary_gradient_norm"] is not None
            and math.isfinite(r["auxiliary_gradient_norm"])
            and r["auxiliary_gradient_norm"] > 0
            for r in admission
        ),
        aux_finite=all(
            receipt["aux_nll"] > 0 and math.isfinite(receipt["aux_nll"]) for receipt in records
        ),
        mean_p_success=sum(receipt["p_success"] for receipt in records) / end,
        mean_nll=sum(receipt["aux_nll"] for receipt in records) / end,
        sample_mixed=sum(len(set(receipt["successes"])) > 1 for receipt in records),
        init_sha256=sha256_file(init),
        contract_sha256=sha256_file(args.contract),
        cohort_sha256=contract["cohort_sha256"],
        log_sha256=sha256_file(journal),
    )
    atomic_write_json(directory / ("train.json" if first else "admission.json"), summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("contract", "cohort", "features", "storage-layout", "parent", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=("exact", "transfer"), required=True)
    p.add_argument("--phase", choices=("admission", "continuation"), required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
