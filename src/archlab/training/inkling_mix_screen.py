"""Matched two-seed decision-GRPO screen starting from the same released run adapter."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import yaml
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForMultimodalLM,
    AutoProcessor,
    GenerationConfig,
    set_seed,
)

from archlab.artifacts import atomic_write_json, sha256_file
from archlab.training import inkling_rl as rl

VISUAL = {"inkling_navigation": "navigation", "inkling_workplace": "workplace"}
STRATA = ("v1_navigation", "v1_workplace", "v2_navigation", "v2_workplace", "formal")


def task_id(row):
    return row["extra_info"]["task_id"]


def group_id(row):
    return row["extra_info"]["group_id"]


def hash_order(seed, key):
    return hashlib.sha256(f"{seed}/{key}".encode()).digest()


def rotate_groups(rows, count, salt):
    """Use unseen groups first, with no replacement of tasks."""
    pools = defaultdict(list)
    for row in rows:
        pools[group_id(row)].append(row)
    keys = sorted(pools, key=lambda key: hash_order(salt, key))
    for key in keys:
        pools[key].sort(key=lambda row: hash_order(salt, task_id(row)), reverse=True)
    selected = []
    while keys and len(selected) < count:
        for key in keys:
            selected.append(pools[key].pop())
            if len(selected) == count:
                break
        keys = [key for key in keys if pools[key]]
    if len(selected) != count:
        raise ValueError(f"{salt}: need {count} unique tasks, found {len(selected)}")
    return selected


def verified_rows(pool, split):
    path = pool / f"{split}.parquet"
    manifest = json.loads((pool / "manifest.json").read_text())
    if sha256_file(path) != manifest["files"][path.name]["sha256"]:
        raise ValueError(f"dataset split checksum mismatch: {path}")
    return pq.read_table(path).to_pylist()


def stratify(base, extra):
    buckets = defaultdict(list)
    known = {task_id(row) for row in base}
    if len(known) != len(base):
        raise ValueError("duplicate tasks in retained split")
    for row in base:
        buckets["v1_" + VISUAL[row["data_source"]]].append(row)
    for row in extra:
        key = task_id(row)
        if key in known:
            continue
        known.add(key)
        source = row["data_source"]
        stratum = "formal" if source == "inkling_formal" else "v2_" + VISUAL[source]
        buckets[stratum].append(row)
    return buckets


def training_plan(buckets, cfg, arm, seed):
    cycle = cfg[f"{arm}_cycle"]
    n = cfg["updates"] // len(cycle)
    if n * len(cycle) != cfg["updates"] or len(cycle) != 6:
        raise ValueError("invalid matched cycle")
    v1 = {key: rotate_groups(buckets[key], 3 * n, f"train/{seed}/{key}") for key in STRATA[:2]}
    other = {
        k: iter(rotate_groups(buckets[k], cycle.count(k) * n, f"train/{seed}/{k}"))
        for k in set(cycle) - set(v1)
    }
    extras = {key: iter(rows[n:]) for key, rows in v1.items()}
    plan = []
    for i in range(n):
        for slot, key in enumerate(cycle):
            if slot < 2:
                row = v1[key][i]
            elif key in extras:
                row = next(extras[key])
            else:
                row = next(other[key])
            plan.append((key, row))
    if len(set(task_id(r) for _, r in plan)) != len(plan):
        raise ValueError("training selection repeated a task")
    return plan


def evaluation_panel(buckets, cfg):
    return [
        (s, row)
        for s in STRATA
        for row in rotate_groups(
            buckets[s], cfg["eval_per_stratum"], f"eval/{cfg['panel_seed']}/{s}"
        )
    ]


def describe(stratum, row):
    return {"stratum": stratum, "task_id": task_id(row), "group_id": group_id(row)}


def load_model(args, cfg, gpu):
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("unexpected GPU compute capability")
    parent = AutoConfig.from_pretrained(args.parent, local_files_only=True)
    del parent.quantization_config
    model, info = AutoModelForMultimodalLM.from_pretrained(
        args.parent,
        config=parent,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        local_files_only=True,
        use_kernels=False,
        experts_implementation="grouped_mm",
        output_loading_info=True,
    )
    if any(
        info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"incomplete parent: {info}")
    model.eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(args.parent, local_files_only=True)
    head = rl.OutputAdapter(
        model.lm_head.in_features, model.lm_head.out_features, cfg["adapter_rank"]
    ).to(device)
    return device, model, processor, head


def formal_prompt(processor, row, cfg, device):
    (turn,) = row["prompt"]
    if row["images"] or turn["role"] != "user" or "<image>" in turn["content"]:
        raise ValueError("formal tasks require a text-only user turn")
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": turn["content"]}]}],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        reasoning_effort=cfg["reasoning_effort"],
    )
    tokenizer = processor.tokenizer
    prefix = tokenizer.convert_tokens_to_ids(["<|message_model|>", "<|content_text|>"])
    if inputs.input_ids[0, -1].item() != tokenizer.convert_tokens_to_ids(
        "<|end_message|>"
    ) or prefix != [200001, 200004]:
        raise ValueError("invalid publisher prompt boundary")
    inputs["input_ids"] = torch.cat(
        [inputs.input_ids, inputs.input_ids.new_tensor([prefix])], dim=1
    )
    inputs["attention_mask"] = torch.cat(
        [inputs.attention_mask, inputs.attention_mask.new_ones((1, 2))], dim=1
    )
    if inputs.input_ids.size(1) > cfg["max_prompt_tokens"]:
        raise ValueError("formal prompt exceeds the predeclared token budget")
    return inputs.to(device)


def formal_decision(model, head, processor, row, cfg, device, generator):
    from archlab.data.inkling_formal import decision_view

    public, labels, rewards = decision_view(row)
    if tuple(labels) != tuple("ABCD") or len(rewards) != 4:
        raise ValueError("expected four public labels and private outcome table")
    inputs = formal_prompt(processor, public, cfg, device)
    tokenizer = processor.tokenizer
    encoded = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if any(len(ids) != 1 for ids in encoded) or [tokenizer.decode(x) for x in encoded] != list(
        labels
    ):
        raise ValueError("formal actions must be distinct native label tokens")
    ids = torch.tensor([x[0] for x in encoded], device=device)
    captured = []

    def capture(_module, args, raw):
        captured.append((args[0][:, -1, :].detach(), raw[:, -1, :].float().detach()))
        return raw.float() + head(args[0])

    gen = GenerationConfig(
        max_new_tokens=1,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.no_grad(), model.lm_head.register_forward_hook(capture):
        native = model.generate(**inputs, generation_config=gen).logits[0][0, ids]
        behavior = rl.decision_log_probs(native, cfg)
        draws = torch.multinomial(
            behavior.exp(), cfg["decision_group_size"], replacement=True, generator=generator
        )
        old = behavior[draws, None]
    ((hidden, base),) = captured
    replay = model.logit_softcap((base + head(hidden)).index_select(-1, ids))[0]
    head_error = (native - replay.detach()).abs().max().item()
    if not math.isfinite(head_error) or head_error > 1e-4:
        raise ValueError(f"formal logit replay mismatch: {head_error}")
    scores = [float(rewards[i]) for i in draws.tolist()]
    current = rl.decision_log_probs(replay, cfg)[draws, None]
    loss, error = rl.clipped_group_loss(
        current, old, torch.ones_like(old, dtype=torch.bool), scores, cfg
    )
    return (
        loss,
        error,
        scores,
        dict(
            labels=list(labels),
            label_token_ids=ids.tolist(),
            reward_table=list(rewards),
            action_indices=draws.tolist(),
            sampled_log_probs=old[:, 0].tolist(),
            mixture_probabilities=behavior.exp().tolist(),
            native_label_logits=native.tolist(),
            max_native_head_error=head_error,
            prompt_tokens=inputs.input_ids.size(1),
        ),
    )


def save_adapter(head, target):
    from archlab.training.storage import require_oss_mount

    require_oss_mount(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "adapter.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(src)
        )
        with src.open("rb") as source, target.open("xb") as dest:
            shutil.copyfileobj(source, dest, 8 * 1024 * 1024)
        digest = sha256_file(src)
    restored = load_file(target, device="cpu")
    if sha256_file(target) != digest or any(
        not torch.equal(restored[k], v.cpu()) for k, v in head.state_dict().items()
    ):
        raise OSError("adapter readback mismatch")
    return digest


def train(args, cfg, basecfg, plan, directory):
    anchor = args.checkpoint_root / cfg["initial_checkpoint"]
    init = anchor / "model.safetensors"
    if (
        sha256_file(anchor / "complete.json") != cfg["checkpoint_marker_sha256"]
        or sha256_file(init) != cfg["initial_adapter_sha256"]
    ):
        raise ValueError("initial adapter lineage mismatch")
    experiment = {
        "arm": args.arm,
        "seed": args.seed,
        "rows": [describe(s, r) for s, r in plan],
        "cfg_sha256": sha256_file(args.recipe),
        "init_sha256": sha256_file(init),
        "input_manifests": manifests(args),
        "trainer_sha256": sha256_file(__file__),
    }
    marker = directory / "train-plan.json"
    if marker.exists():
        raise FileExistsError(marker)
    atomic_write_json(marker, experiment)
    set_seed(args.seed)
    device, model, processor, head = load_model(args, basecfg, args.gpu)
    head.load_state_dict(load_file(init, device="cpu"))
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["learning_rate"], weight_decay=0.0)
    groups, positives, mixed, max_error, max_gradient, input_tokens = 0, 0, 0, 0.0, 0.0, 0
    with (directory / "train-draws.jsonl").open("x") as log:
        for step, (stratum, row) in enumerate(plan, 1):
            draw_seed = int.from_bytes(hash_order(f"actions/{args.seed}", step)[:8], "big") % (
                2**63 - 1
            )
            rng = torch.Generator(device=device).manual_seed(draw_seed)
            if stratum == "formal":
                loss, error, scores, evidence = formal_decision(
                    model, head, processor, row, basecfg, device, rng
                )
            else:
                loss, error, traces, evidence = rl.decision_group(
                    head, head, model, processor, row, basecfg, device, generator=rng
                )
                scores = [t["score"] for t in traces]
            if len(scores) != cfg["draws_per_group"] or not loss.isfinite().item():
                raise ValueError("invalid GRPO group")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
                )
            )
            optimizer.step()
            groups += 1
            input_tokens += evidence["prompt_tokens"]
            positives += sum(s > 0 for s in scores)
            mixed += len(set(scores)) > 1
            max_error = max(max_error, error)
            max_gradient = max(max_gradient, grad)
            log.write(
                json.dumps(
                    dict(
                        step=step,
                        **describe(stratum, row),
                        scores=scores,
                        seed=draw_seed,
                        gradient_norm=grad,
                        replay_error=error,
                        **evidence,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            log.flush()
    if groups != cfg["updates"] or not mixed or not positives or not max_gradient:
        raise ValueError("matched run failed its learning-signal gate")
    path = args.checkpoint_root / args.output.name / directory.name / "adapter.safetensors"
    digest = save_adapter(head, path)
    if all(torch.equal(v.cpu(), load_file(init)[k]) for k, v in head.state_dict().items()):
        raise ValueError("adapter parameters did not change")
    atomic_write_json(
        directory / "train.json",
        dict(
            groups=groups,
            sampled_action_tokens=groups * cfg["draws_per_group"],
            prompt_tokens=input_tokens,
            positive=positives,
            mixed=mixed,
            max_grad_norm=max_gradient,
            max_replay_error=max_error,
            plan_sha256=sha256_file(marker),
            draws_sha256=sha256_file(directory / "train-draws.jsonl"),
            init_sha256=sha256_file(init),
            adapter=str(path),
            adapter_sha256=digest,
            passed=True,
        ),
    )


def evaluate(args, cfg, basecfg, panel, directory):
    marker = directory / "train.json"
    result = json.loads(marker.read_text())
    path = Path(result["adapter"])
    if not result["passed"] or sha256_file(path) != result["adapter_sha256"]:
        raise ValueError("unverified screen adapter")
    panel_digest = hashlib.sha256(
        json.dumps([describe(s, r) for s, r in panel], sort_keys=True).encode()
    ).hexdigest()
    target = directory / f"eval-{args.shard:02d}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    set_seed(cfg["panel_seed"])
    device, model, processor, head = load_model(args, basecfg, args.gpu)
    head.load_state_dict(load_file(path, device="cpu"))
    with target.open("x") as log:
        for i in range(args.shard, len(panel), args.shards):
            stratum, row = panel[i]
            if stratum == "formal":
                inputs = formal_prompt(processor, row, basecfg, device)
                ids, ended, content = rl.generate_final_text(
                    model, head, processor, inputs, basecfg
                )
            else:
                inputs = rl.visual_prompt(processor, row, basecfg, device)
                trace = rl.sample(model, head, processor, inputs, row, basecfg, train=False)
                ids, ended, content = trace["tokens"].tolist(), trace["ended"], trace["content"]
            log.write(
                json.dumps(
                    dict(
                        panel_index=i,
                        **describe(stratum, row),
                        sampled_ids=ids,
                        ended=ended,
                        content=content,
                        prompt_tokens=inputs.input_ids.size(1),
                    )
                )
                + "\n"
            )
            log.flush()
    atomic_write_json(
        directory / f"eval-{args.shard:02d}.json",
        dict(
            panel_sha256=panel_digest,
            train_sha256=sha256_file(marker),
            transcript_sha256=sha256_file(target),
            manifests=manifests(args),
            shard=args.shard,
            shards=args.shards,
            rows=len(range(args.shard, len(panel), args.shards)),
        ),
    )


def manifests(args):
    return {
        key: sha256_file(path / "manifest.json")
        for key, path in [("baseline", args.baseline_data), ("expanded", args.expanded_data)]
        if path is not None
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    for k in ("baseline-data", "output", "parent", "checkpoint-root", "recipe", "base-recipe"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--expanded-data", type=Path)
    parser.add_argument("--arm", choices=["baseline", "expanded"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.recipe.read_text())
    basecfg = yaml.safe_load(args.base_recipe.read_text())
    expected = (
        cfg["draws_per_group"],
        cfg["epsilon"],
        cfg["learning_rate"],
        cfg["max_prompt_tokens"],
        cfg["max_eval_tokens"],
    )
    actual = tuple(
        basecfg[k]
        for k in (
            "decision_group_size",
            "decision_epsilon",
            "learning_rate",
            "max_prompt_tokens",
            "max_new_tokens",
        )
    )
    if actual != expected or args.seed not in cfg["seeds"] or not 0 <= args.shard < args.shards:
        raise ValueError("screen config disagrees with native contract")
    if sha256_file(args.baseline_data / "manifest.json") != cfg["baseline_manifest_sha256"]:
        raise ValueError("baseline pool changed")
    if (args.arm == "expanded" or args.action == "evaluate") and args.expanded_data is None:
        raise ValueError("expanded pool required")
    if args.action == "train" and args.arm == "baseline" and args.expanded_data is not None:
        raise ValueError("baseline training must depend only on the retained dataset")
    split = "train" if args.action == "train" else "validation"
    base = verified_rows(args.baseline_data, split)
    extra = verified_rows(args.expanded_data, split) if args.expanded_data else []
    buckets = stratify(base, extra)
    directory = args.output / f"{args.arm}-{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        train(args, cfg, basecfg, training_plan(buckets, cfg, args.arm, args.seed), directory)
    else:
        evaluate(args, cfg, basecfg, evaluation_panel(buckets, cfg), directory)


if __name__ == "__main__":
    main()
