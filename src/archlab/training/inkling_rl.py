"""On-policy visual-action GRPO with the released Inkling VLM and a trainable output head.

The native generation path supplies the policy's actual sampled-token probabilities and
frozen hidden states. Transformers Trainer owns DDP, optimization and checkpoint/restart.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from filelock import FileLock
from omegaconf import OmegaConf
from PIL import Image, ImageChops
from safetensors.torch import load_file
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoConfig,
    AutoModelForMultimodalLM,
    AutoProcessor,
    GenerationConfig,
    Trainer,
    TrainerCallback,
    TrainerState,
    TrainingArguments,
    set_seed,
)

from archlab.artifacts import atomic_write_json, sha256_file

SOURCES = ("inkling_navigation", "inkling_workplace")
VIEWS = ("full_action", "first_decision")
ROLLOUT_FIELDS = (
    "completed",
    "positive_rewards",
    "successful_episodes",
    "mixed_groups",
    "truncated",
    "generated_tokens",
)


class OutputAdapter(nn.Module):
    def __init__(self, width, vocab, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, vocab, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.up(self.down(hidden.float()))


NAVIGATION_TOOL = "shortest_grid_route"
WORKPLACE_TOOL = "workplace_tool_action"
_active_output_request = ContextVar("inkling_output_request", default=None)


def navigation_adapter_for_request(adapter, *, tool, messages, images):
    """Activate an explicitly requested grid tool using only its public input contract."""
    from archlab.data.inkling_navigation import PROMPT
    from archlab.data.inkling_visual_actions import board_image
    from archlab.evaluation.inkling_navigation_agent import read_board

    if (
        adapter is None
        or tool != NAVIGATION_TOOL
        or messages != [{"role": "user", "content": PROMPT}]
    ):
        return None
    if not isinstance(images, (list, tuple)) or len(images) != 1 or not isinstance(images[0], dict):
        return None
    picture = images[0].get("bytes")
    if not isinstance(picture, bytes):
        return None
    try:
        board, start, goal = read_board(picture)
        with (
            Image.open(io.BytesIO(picture)) as actual,
            Image.open(io.BytesIO(board_image(board, start, goal))) as expected,
        ):
            if ImageChops.difference(actual, expected).getbbox() is not None:
                return None
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return adapter


def workplace_adapter_for_request(adapter, *, tool, messages, images):
    """Select the simulated workplace tool from its public directory and request."""
    from archlab.data.inkling_visual_actions import (
        DIRECTORY_MAILBOX_X,
        DIRECTORY_ROW_HEIGHT,
        DIRECTORY_SIZE,
        WORK_INSTRUCTION,
    )
    from archlab.data.inkling_visual_expansion import WORK_V2_INSTRUCTION

    if (
        adapter is None
        or tool != WORKPLACE_TOOL
        or not isinstance(messages, (tuple, list))
        or len(messages) != 1
    ):
        return None
    message = messages[0]
    if not isinstance(message, dict) or message.get("role") != "user":
        return None
    text = message.get("content")
    if (
        not isinstance(text, str)
        or text.count("<image>") != 1
        or not any(
            text.startswith(prefix) and text[len(prefix) :].strip()
            for prefix in (WORK_INSTRUCTION, WORK_V2_INSTRUCTION)
        )
    ):
        return None
    if not isinstance(images, (tuple, list)) or len(images) != 1 or not isinstance(images[0], dict):
        return None
    data = images[0].get("bytes")
    if not isinstance(data, bytes):
        return None
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != DIRECTORY_SIZE:
                return None
            pixels = np.asarray(image)
        if not np.array_equal(pixels[:, :, 0], pixels[:, :, 1]) or not np.array_equal(
            pixels[:, :, 0], pixels[:, :, 2]
        ):
            return None
        ink = pixels[:, :, 0] < 255
        # Published directory has one name and mailbox on each of four white rows.
        for y in range(0, DIRECTORY_ROW_HEIGHT * 4, DIRECTORY_ROW_HEIGHT):
            row = ink[y : y + DIRECTORY_ROW_HEIGHT]
            if (
                row[:5].any()
                or not row[:, :DIRECTORY_MAILBOX_X].any()
                or not row[:, DIRECTORY_MAILBOX_X:].any()
            ):
                return None
        if ink[4 * DIRECTORY_ROW_HEIGHT :].any():
            return None
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return adapter


@contextmanager
def _request_output_hook(module, hook):
    # A model's forward hooks are shared across callers. Only the installing request
    # may consume its hidden states or change its logits, even on nested inference.
    request = object()
    token = _active_output_request.set(request)

    def scoped(*args):
        if _active_output_request.get() is request:
            return hook(*args)
        return None

    try:
        with module.register_forward_hook(scoped) if hook is not None else nullcontext():
            yield
    finally:
        _active_output_request.reset(token)


def generate_request(
    model,
    navigation_adapter,
    processor,
    messages,
    images,
    cfg,
    device,
    *,
    tool=None,
    workplace_adapter=None,
):
    """Generate one native response. The caller supplies tool selection separately from user content."""
    from archlab.training.inkling_mix_screen import formal_prompt

    if tool == WORKPLACE_TOOL:
        head = workplace_adapter_for_request(
            workplace_adapter, tool=tool, messages=messages, images=images
        )
    else:
        head = navigation_adapter_for_request(
            navigation_adapter, tool=tool, messages=messages, images=images
        )
    public = {"prompt": messages, "images": images}
    inputs = (visual_prompt if images else formal_prompt)(processor, public, cfg, device)
    return generate_final_text(model, head, processor, inputs, cfg)


def navigation_rollout(parent, adapter, processor, row, cfg, device, *, tool=None, train=False):
    """Sample a visual request with the same tool boundary as greedy deployment."""
    head = navigation_adapter_for_request(
        adapter, tool=tool, messages=row["prompt"], images=row["images"]
    )
    if train and head is None:
        raise ValueError("navigation adapter training requires a valid shortest_grid_route request")
    inputs = visual_prompt(processor, row, cfg, device)
    return sample(parent, head, processor, inputs, row, cfg, train=train)


def workplace_rollout(parent, adapter, processor, row, cfg, device, *, tool=None, train=False):
    """Sample the explicitly selected workplace tool with the same scope as inference."""
    head = workplace_adapter_for_request(
        adapter, tool=tool, messages=row["prompt"], images=row["images"]
    )
    if train and head is None:
        raise ValueError(
            "workplace adapter training requires a valid workplace_tool_action request"
        )
    inputs = visual_prompt(processor, row, cfg, device)
    return sample(parent, head, processor, inputs, row, cfg, train=train)


def visual_prompt(processor, row, cfg, device):
    (prompt,) = row["prompt"]
    (image,) = row["images"]
    first, last = prompt["content"].split("<image>")
    if prompt["role"] != "user":
        raise ValueError("expected one visual user turn")
    with Image.open(io.BytesIO(image["bytes"])) as picture:
        parts = [{"type": "text", "text": first}] if first else []
        parts.append({"type": "image", "image": picture.convert("RGB")})
        parts.append({"type": "text", "text": last})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": parts}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            reasoning_effort=cfg["reasoning_effort"],
        )
    slots = int((inputs.input_ids == processor.image_token_id).sum())
    if slots <= 0 or slots != int(inputs.image_grid_thw.prod()) or not inputs.pixel_values.numel():
        raise ValueError("image slots and native processor grid differ")
    tokenizer = processor.tokenizer
    end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    prefix = tokenizer.convert_tokens_to_ids(["<|message_model|>", "<|content_text|>"])
    if inputs.input_ids[0, -1].item() != end or prefix != [200001, 200004]:
        raise ValueError("unexpected Inkling message boundary")
    inputs["input_ids"] = torch.cat(
        [inputs.input_ids, inputs.input_ids.new_tensor([prefix])], dim=1
    )
    inputs["attention_mask"] = torch.cat(
        [inputs.attention_mask, inputs.attention_mask.new_ones(1, 2)], dim=1
    )
    if inputs.input_ids.size(1) > cfg["max_prompt_tokens"]:
        raise ValueError("visual prompt exceeds the experiment token budget")
    return inputs.to(device, dtype=torch.bfloat16)


def final_content(tokenizer, response, prefix):
    try:
        message = tokenizer.parse_response(response, prefix=prefix)
    except ValueError:
        # The publisher parser rejects malformed tool-call JSON generated by the policy.
        return ""
    content = message.get("content")
    return content if isinstance(content, str) and not message.get("tool_calls") else ""


def submitted_action(tokenizer, tokens, prefix, end_message):
    # The native header is already in the prompt. Only plain text can be submitted
    # to the environment; a second role/channel header invalidates the dispatch.
    if tokens[-1] not in (tokenizer.eos_token_id, end_message) or not set(
        tokenizer.all_special_ids
    ).isdisjoint(tokens[:-1]):
        return ""
    # End-of-sampling may close the environment step directly. Finalize the same
    # text field for the parser. The actual sampled terminator stays in the loss.
    return final_content(tokenizer, [*tokens[:-1], end_message], prefix)


@torch.no_grad()
def generate_final_text(model, head, processor, inputs, cfg):
    """Greedily generate a single native final message from prepared text or visual inputs."""
    tokenizer = processor.tokenizer
    stop = tokenizer.convert_tokens_to_ids("<|end_message|>")
    settings = GenerationConfig(
        max_new_tokens=cfg["max_new_tokens"],
        do_sample=False,
        use_cache=True,
        eos_token_id=[stop, tokenizer.eos_token_id],
        pad_token_id=tokenizer.pad_token_id,
    )

    def policy(_module, args, logits):
        return logits.float() + head(args[0])

    with _request_output_hook(model.lm_head, policy if head is not None else None):
        out = model.generate(**inputs, generation_config=settings)
    ids = out[0, inputs.input_ids.size(1) :].tolist()
    ended = ids[-1] in (stop, tokenizer.eos_token_id)
    content = submitted_action(tokenizer, ids, inputs.input_ids[0].tolist(), stop) if ended else ""
    return ids, ended, content


@torch.no_grad()
def sample(parent, adapter, processor, inputs, row, cfg, *, train):
    from archlab.data.inkling_navigation import compute_score

    states = []

    def output_head(_module, args, logits):
        hidden = args[0][:, -1:, :]
        if train:
            states.append(hidden.detach())
        if adapter is not None:
            return logits.float() + adapter(args[0])
        return logits

    tokenizer = processor.tokenizer
    end_message = tokenizer.convert_tokens_to_ids("<|end_message|>")
    stop_ids = [tokenizer.eos_token_id, end_message]
    settings = GenerationConfig(
        max_new_tokens=cfg["max_new_tokens"],
        do_sample=train,
        top_k=0 if train else None,
        temperature=cfg["temperature"] if train else None,
        top_p=1.0 if train else None,
        eos_token_id=stop_ids,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True,
        output_scores=train,
        use_cache=True,
    )
    with _request_output_hook(
        parent.lm_head, output_head if train or adapter is not None else None
    ):
        result = parent.generate(**inputs, generation_config=settings)
    response = result.sequences[0, inputs.input_ids.size(1) :]
    ended = response[-1].item() in stop_ids
    # The publisher parser sees sampled IDs, so reasoning or spelled-out control tokens
    # cannot become an action. A length-capped action always receives zero.
    content = ""
    if ended:
        tokens, prefix = response.tolist(), inputs.input_ids[0].tolist()
        content = submitted_action(tokenizer, tokens, prefix, end_message)
    reward = compute_score(
        row["data_source"],
        content,
        row["reward_model"]["ground_truth"],
        dict(row["extra_info"], finish_reason="stop" if ended else "length"),
    )
    score = float(reward["score"]) if ended else 0.0
    success = bool(reward["success"]) if ended else False
    if not math.isfinite(score):
        raise ValueError("nonfinite visual-action reward")
    trace = dict(score=score, success=success, ended=ended, tokens=response, content=content)
    if train:
        if len(states) != len(response) or len(result.scores) != len(response):
            raise ValueError("native sample/state length mismatch")
        trace["hidden"] = torch.cat(states, dim=1)[0]
        trace["old"] = torch.stack(
            [
                F.log_softmax(logit[0].float(), dim=-1)[token]
                for logit, token in zip(result.scores, response, strict=True)
            ]
        )
    return trace


def group_loss(model, parent, traces, cfg):
    hidden = pad_sequence([t["hidden"] for t in traces], batch_first=True)
    tokens = pad_sequence([t["tokens"] for t in traces], batch_first=True)
    old = pad_sequence([t["old"] for t in traces], batch_first=True)
    lens = tokens.new_tensor([len(t["tokens"]) for t in traces])
    mask = torch.arange(tokens.size(1), device=tokens.device) < lens[:, None]
    logits = (
        parent.logit_softcap(parent.lm_head(hidden).float() + model(hidden)) / cfg["temperature"]
    )
    logp = F.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return clipped_group_loss(logp, old, mask, [t["score"] for t in traces], cfg)


def clipped_group_loss(logp, old, mask, scores, cfg):
    from verl.trainer.ppo.core_algos import (
        compute_grpo_outcome_advantage,
        compute_policy_loss_vanilla,
    )

    error = (old - logp.detach()).abs()[mask].max().item()
    if not math.isfinite(error) or error > cfg["max_replay_logprob_error"]:
        raise ValueError(f"sampled/replayed log probabilities disagree: {error}")
    rewards = torch.zeros_like(old)
    rewards[:, 0] = old.new_tensor(scores)
    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, np.zeros(len(scores), dtype=int))
    policy = OmegaConf.create(
        dict(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2, global_batch_info={})
    )
    loss, _ = compute_policy_loss_vanilla(
        old, logp, advantages, mask, "seq-mean-token-mean", policy
    )
    return loss, error


def decision_log_probs(logits, cfg):
    policy = F.log_softmax(logits.float() / cfg["temperature"], dim=-1)
    epsilon = cfg["decision_epsilon"]
    return torch.logaddexp(policy + math.log1p(-epsilon), policy.new_tensor(math.log(epsilon / 4)))


def visual_label_prefill(parent, actor, processor, inputs, labels):
    """Read the deployed visual policy's logits and the frozen head inputs from one image."""
    encoded = [processor.tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if len(encoded) != 4 or any(len(ids) != 1 for ids in encoded) or len(set(labels)) != 4:
        raise ValueError("decision labels must each encode as one unique native token")
    if tuple(processor.tokenizer.decode(ids) for ids in encoded) != tuple(labels):
        raise ValueError("decision labels fail the native tokenizer round trip")
    token_ids = torch.tensor([ids[0] for ids in encoded], device=inputs.input_ids.device)
    # Use the same multimodal prefill, cache and head as freeform generation.
    # The greedy placeholder is discarded. The environment samples only the four labels.
    captured = []

    def capture(_module, args, output):
        captured.append((args[0][:, -1, :].detach(), output[:, -1, :].detach().float()))
        return output.float() + actor(args[0])

    settings = GenerationConfig(
        max_new_tokens=1,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    with torch.no_grad(), parent.lm_head.register_forward_hook(capture):
        result = parent.generate(**inputs, generation_config=settings)
        ((hidden, base),) = captured
        (native_logits,) = result.logits
        native_label_logits = native_logits[0].index_select(-1, token_ids)
    return native_label_logits, token_ids, hidden, base


def decision_group(model, actor, parent, processor, row, cfg, device, *, generator=None):
    """Sample one environment action and replay its four-label behavior distribution per draw."""
    from archlab.data.inkling_decisions import decision_view

    public, labels, rewards = decision_view(row)
    inputs = visual_prompt(processor, public, cfg, device)
    native_label_logits, token_ids, hidden, base = visual_label_prefill(
        parent, actor, processor, inputs, labels
    )
    with torch.no_grad():
        behavior = decision_log_probs(native_label_logits, cfg)
        if not torch.isfinite(behavior).all():
            raise ValueError("nonfinite native decision distribution")
        indices = torch.multinomial(
            behavior.exp(), cfg["decision_group_size"], replacement=True, generator=generator
        )
        old = behavior[indices, None]
    replay_logits = parent.logit_softcap((base + model(hidden)).index_select(-1, token_ids))[0]
    head_error = (native_label_logits - replay_logits.detach()).abs().max().item()
    if not math.isfinite(head_error) or head_error > 1e-4:
        raise ValueError(f"decision replay differs from native generation logits: {head_error}")
    current = decision_log_probs(replay_logits, cfg)
    logp = current[indices, None]
    draws = indices.tolist()
    ids = token_ids.tolist()
    scores = [float(rewards[i]) for i in draws]
    loss, error = clipped_group_loss(logp, old, torch.ones_like(old, dtype=torch.bool), scores, cfg)
    traces = [
        dict(score=score, success=bool(score), ended=True, tokens=[ids[i]])
        for i, score in zip(draws, scores, strict=True)
    ]
    evidence = dict(
        labels=list(labels),
        label_token_ids=ids,
        reward_table=list(rewards),
        action_indices=draws,
        sampled_log_probs=old[:, 0].tolist(),
        mixture_probabilities=behavior.exp().tolist(),
        native_label_logits=native_label_logits.tolist(),
        max_native_head_error=head_error,
        prompt_tokens=inputs.input_ids.size(1),
    )
    return loss, error, traces, evidence


def totals(values):
    if dist.is_initialized():
        dist.all_reduce(values)
    return values.tolist()


def rollout_counts(counts):
    def bucket(prefix):
        return {key: counts[prefix + key] for key in ROLLOUT_FIELDS}

    def with_sources(prefix):
        return dict(
            **bucket(prefix),
            by_source={source: bucket(f"{prefix}{source}/") for source in SOURCES},
        )

    return dict(**with_sources(""), by_view={v: with_sources(v + "/") for v in VIEWS})


class VisualTrainer(Trainer):
    checkpoint_scratch: Path | None = None

    def _save(self, output_dir=None, state_dict=None):
        # Safetensors' native serializer uses operations some FUSE filesystems do not implement.
        # Trainer writes its ordinary model bundle locally, then we publish those bytes.
        with tempfile.TemporaryDirectory(
            prefix="inkling-model-", dir=self.checkpoint_scratch
        ) as temp:
            super()._save(temp, state_dict)
            stage = Path(temp)
            destination = Path(output_dir or self.args.output_dir)
            for source in stage.rglob("*"):
                if source.is_file():
                    target = destination / source.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open("rb") as reader, target.open("xb") as writer:
                        shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
                    if sha256_file(target) != sha256_file(source):
                        raise OSError(f"checkpoint readback differs from staged file: {target}")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        row = inputs["rows"][0]
        step = self.state.global_step + 1
        view = VIEWS[(step - 1) % 2]
        if view == "first_decision":
            loss, error, traces, _ = decision_group(
                model, self.model, self.parent, self.processor, row, self.recipe, self.args.device
            )
        else:
            prompt = visual_prompt(self.processor, row, self.recipe, self.args.device)
            traces = [
                sample(
                    self.parent, self.model, self.processor, prompt, row, self.recipe, train=True
                )
                for _ in range(self.recipe["group_size"])
            ]
            loss, error = group_loss(model, self.parent, traces, self.recipe)
        scores = [t["score"] for t in traces]
        local = [
            sum(t["ended"] for t in traces),
            sum(x > 0 for x in scores),
            sum(t["success"] for t in traces),
            int(max(scores) > min(scores)),
            sum(not t["ended"] for t in traces),
            sum(len(t["tokens"]) for t in traces),
        ]
        per_source = torch.zeros(
            (len(SOURCES), len(local)), dtype=torch.long, device=self.args.device
        )
        per_source[SOURCES.index(row["data_source"])] = torch.tensor(local, device=self.args.device)
        counts = Counter()
        for source, values in zip(SOURCES, totals(per_source), strict=True):
            family = dict(zip(ROLLOUT_FIELDS, values, strict=True))
            counts.update(family)
            for prefix in (source, f"{view}/{source}"):
                self.counts.update({f"{prefix}/{key}": value for key, value in family.items()})
        self.counts.update(counts)
        self.counts.update({f"{view}/{key}": value for key, value in counts.items()})
        self.no_signal = (
            0 if counts["positive_rewards"] and counts["mixed_groups"] else self.no_signal + 1
        )
        if self.is_world_process_zero():
            with (self.log_dir / "rollouts.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(step=step, view=view, **counts, rank0_max_replay_logprob_error=error)
                    )
                    + "\n"
                )
        if self.no_signal >= self.recipe["max_steps_without_signal"]:
            raise RuntimeError(
                f"no positive reward and group contrast for {self.no_signal} consecutive steps"
            )
        return loss


class StopAt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_save = True
            control.should_training_stop = True
        return control


def select_heldout(rows, cfg, *, confirmation):
    groups = defaultdict(list)
    for row in rows:
        groups[row["data_source"]].append(row)

    def order(row):
        return hashlib.sha256(f"{cfg['seed']}/{row['extra_info']['task_id']}".encode()).digest()

    panel = []
    for source in sorted(groups):
        ordered = sorted(groups[source], key=order)
        selection = ordered[: cfg["heldout_per_source"]]
        if len(selection) != cfg["heldout_per_source"]:
            raise ValueError(f"insufficient selection cases for {source}")
        if confirmation:
            used = {row["extra_info"]["group_id"] for row in selection}
            segment = [row for row in ordered if row["extra_info"]["group_id"] not in used]
            selection = segment[: cfg["confirmation_per_source"]]
            if len(selection) != cfg["confirmation_per_source"]:
                raise ValueError(f"insufficient source-disjoint confirmation cases for {source}")
        panel.extend(selection)
    return panel


def evaluate(trainer, rows):
    values = {}
    for source in sorted({r["data_source"] for r in rows}):
        selected = [r for r in rows if r["data_source"] == source]
        counts = torch.zeros(9, device=trainer.args.device)
        for row in selected[trainer.args.process_index :: trainer.args.world_size]:
            prompt = visual_prompt(trainer.processor, row, trainer.recipe, trainer.args.device)
            base, policy = [
                sample(
                    trainer.parent,
                    adapter,
                    trainer.processor,
                    prompt,
                    row,
                    trainer.recipe,
                    train=False,
                )
                for adapter in (None, trainer.model)
            ]
            counts += counts.new_tensor(
                [
                    1,
                    base["success"],
                    base["score"],
                    policy["success"],
                    policy["score"],
                    policy["success"] and not base["success"],
                    base["success"] and not policy["success"],
                    not base["ended"],
                    not policy["ended"],
                ]
            )
        n, base_success, base_reward, success, reward, gained, lost, base_cut, cut = totals(counts)
        values[source] = dict(
            rows=int(n),
            parent_success_rate=base_success / n,
            parent_mean_reward=base_reward / n,
            success_rate=success / n,
            mean_reward=reward / n,
            gained=int(gained),
            lost=int(lost),
            parent_truncated=int(base_cut),
            truncated=int(cut),
            task_ids=[r["extra_info"]["task_id"] for r in selected],
        )
    n = sum(v["rows"] for v in values.values())
    combined = {
        k: sum(v["rows"] * v[k] for v in values.values()) / n
        for k in ("parent_success_rate", "parent_mean_reward", "success_rate", "mean_reward")
    }
    return dict(rows=n, by_source=values, **combined)


def run_identity(args, cfg, world_size):
    from verl.trainer.ppo import core_algos

    from archlab.data import inkling_decisions, inkling_navigation, inkling_visual_actions

    if sha256_file(args.data / "manifest.json") != cfg["dataset_manifest_sha256"]:
        raise ValueError("curated data manifest differs from the recipe")
    manifest = json.loads((args.data / "manifest.json").read_text())
    assets = {str(p.relative_to(args.parent)) for p in args.parent.rglob("*") if p.is_file()}
    if assets - {"README.md", ".gitattributes"} != set(cfg["parent_files"]):
        raise ValueError("model assets differ from the pinned released snapshot")
    for name, expected in cfg["parent_files"].items():
        if sha256_file(args.parent / name) != expected:
            raise ValueError(f"released parent hash mismatch: {name}")
    for name in ("train.parquet", "validation.parquet"):
        if sha256_file(args.data / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"curated split hash mismatch: {name}")
    root = Path(__file__).resolve().parents[3]
    if not Path(core_algos.__file__).resolve().is_relative_to(root / "third_party/verl"):
        # Immutable launch snapshots can use the same canonical, externally mounted checkout.
        expected = Path(os.environ.get("ARCHLAB_VERL_ROOT", root / "third_party/verl")).resolve()
        if not Path(core_algos.__file__).resolve().is_relative_to(expected):
            raise ValueError("imported verl does not belong to the configured pinned checkout")
    # Frozen code and verifier identities bind resumed updates to the same experiment.
    revision = subprocess.check_output(
        ["git", "-C", str(Path(core_algos.__file__).resolve().parents[3]), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != cfg["verl_revision"]:
        raise ValueError("verl revision mismatch")
    return dict(
        recipe_sha256=sha256_file(args.recipe),
        train_source_sha256=sha256_file(__file__),
        verifier_sha256=sha256_file(inkling_navigation.__file__),
        decision_view_sha256=sha256_file(inkling_decisions.__file__),
        visual_renderer_sha256=sha256_file(inkling_visual_actions.__file__),
        pillow=version("pillow"),
        numpy=np.__version__,
        transformers=version("transformers"),
        tokenizers=version("tokenizers"),
        verl_revision=revision,
        verl_objective_sha256=sha256_file(core_algos.__file__),
        world_size=world_size,
        dataset_manifest_sha256=sha256_file(args.data / "manifest.json"),
        parent_files=cfg["parent_files"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )


def checkpoint_files(path, world_size):
    rng = (
        ["rng_state.pth"]
        if world_size == 1
        else [f"rng_state_{rank}.pth" for rank in range(world_size)]
    )
    return {
        name: sha256_file(path / name)
        for name in [
            "model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
            *rng,
        ]
    }


def verified_checkpoint(path, identity, world):
    saved = json.loads((path / "complete.json").read_text())
    if (
        path.name != f"checkpoint-{saved['step']}"
        or saved["identity_sha256"] != identity
        or saved["files"] != checkpoint_files(path, world)
    ):
        raise ValueError(f"checkpoint contents or lineage changed: {path}")
    return saved


def recovery(args, target, cfg, identity, world):
    """Select the phase anchor and newest complete checkpoint under the run lock."""
    base = {"step": 0, "counts": {}, "no_signal": 0}
    if args.action == "train":
        prior = args.output / (
            "pilot.json"
            if target <= cfg["wave_one_steps"]
            else f"wave-{cfg['wave_one_steps']}.json"
        )
        outcome = json.loads(prior.read_text())
        anchor = args.checkpoint_dir / f"checkpoint-{outcome['step']}"
        if (
            outcome["passed"] is not True
            or outcome["identity_sha256"] != identity
            or outcome["checkpoint"] != str(anchor.resolve())
            or args.resume is None
            or args.resume.resolve().parent != args.checkpoint_dir.resolve()
            or outcome["checkpoint_manifest_sha256"] != sha256_file(anchor / "complete.json")
        ):
            raise ValueError(
                "continuation requires its passed phase endpoint and matching checkpoint"
            )
        base = verified_checkpoint(anchor, identity, world)
        requested = verified_checkpoint(args.resume, identity, world)
        if not base["step"] <= requested["step"] <= target or base["step"] >= target:
            raise ValueError("resume and target steps are out of order")

    latest = base
    paths = sorted(
        args.checkpoint_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])
    )
    for path in paths:
        step = int(path.name.split("-")[-1])
        if step > target:
            raise ValueError(f"later phase already has a checkpoint: {path}")
        if step <= base["step"]:
            continue
        if not (path / "complete.json").is_file():
            archive = args.checkpoint_dir / ".incomplete"
            archive.mkdir(exist_ok=True)
            path.rename(archive / f"{path.name}-{uuid.uuid4().hex}")
        else:
            latest = path
    if isinstance(latest, Path):
        latest = verified_checkpoint(latest, identity, world)
    return base, latest


def balanced_train_indices(sources, seed, steps, world_size):
    """Alternate families across ranks and reshuffle a family only after exhausting it."""
    rng = np.random.default_rng(seed)
    pools = [[i for i, value in enumerate(sources) if value == source] for source in SOURCES]
    if any(not pool for pool in pools) or sum(map(len, pools)) != len(sources):
        raise ValueError("expected both supported train sources")
    order, positions = [], [0, 0]
    for step in range(steps):
        for rank in range(world_size):
            # Rotate the larger share after both views for an odd number of ranks.
            family = (rank + step // 2) % 2
            pool = pools[family]
            offset = positions[family] % len(pool)
            if offset == 0:
                rng.shuffle(pool)
            order.append(pool[offset])
            positions[family] += 1
    return order


def collate(rows):
    if len(rows) != 1:
        raise ValueError("each rank receives one complete GRPO group")
    return {"rows": rows}


def main(argv=None):
    from archlab.training.storage import require_oss_mount

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "train"))
    for name in ("recipe", "output", "checkpoint-dir", "data", "parent"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--storage-layout", type=Path, default=Path(os.environ.get("ARCHLAB_STORAGE_LAYOUT", "")))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.recipe.read_text())
    if (
        cfg["response_protocol"] != "first_visible_action"
        or tuple(cfg["training_views"]) != VIEWS
        or cfg["decision_group_size"] < 2
        or not 0 < cfg["decision_epsilon"] < 1
        or cfg["train_sampling"] != "source_balanced"
    ):
        raise ValueError("invalid visual-action training contract")
    if version("transformers") != cfg["transformers"]:
        raise ValueError(f"expected transformers {cfg['transformers']}")
    if not torch.cuda.is_available():
        raise RuntimeError("Inkling RL requires the deployment GPU")
    target = cfg["pilot_steps"] if args.action == "pilot" else args.stop_after or cfg["max_steps"]
    if args.action == "pilot" and (args.stop_after is not None or args.resume is not None):
        parser.error("the pilot uses the declared fresh admission window")
    if not 1 <= target <= cfg["max_steps"] or cfg["group_size"] < 2:
        raise ValueError("invalid training step or GRPO group budget")
    layout = json.loads(args.storage_layout.read_text())
    ckpt_root = Path(layout["checkpoints"]).resolve()
    if ckpt_root not in args.checkpoint_dir.resolve().parents:
        raise ValueError("checkpoint destination is outside configured project checkpoints")
    require_oss_mount(args.checkpoint_dir.resolve())
    targs = TrainingArguments(
        output_dir=str(args.checkpoint_dir),
        max_steps=cfg["max_steps"],
        save_strategy="steps",
        save_steps=cfg["save_steps"],
        logging_steps=1,
        per_device_train_batch_size=1,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="constant",
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        train_sampling_strategy="sequential",
        remove_unused_columns=False,
        report_to=[],
        ddp_find_unused_parameters=False,
        disable_tqdm=True,
        optim="adamw_torch",
        dataloader_pin_memory=False,
    )
    if targs.world_size == 1 and targs.n_gpu > 1:
        raise ValueError(
            "use torchrun with one rank per GPU, or expose one device for a single-rank pilot"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    guard = (
        FileLock(args.output / ".training.lock", timeout=0)
        if targs.process_index == 0
        else nullcontext()
    )
    with guard:
        scratch = Path(layout["scratch_root"])
        scratch.mkdir(parents=True, exist_ok=True)
        return run_phase(args, targs, target, cfg, checkpoint_scratch=scratch)


def run_phase(args, targs, target, cfg, *, checkpoint_scratch=None):
    import pyarrow.parquet as pq

    device = targs.device
    set_seed(cfg["seed"])
    receipt = args.output / ("pilot.json" if args.action == "pilot" else f"wave-{target}.json")
    if receipt.exists():
        raise FileExistsError(receipt)
    points = [None]
    if targs.process_index == 0:
        identity = run_identity(args, cfg, targs.world_size)
        identity["checkpoint_root"] = str(args.checkpoint_dir.resolve())
        identity["run_metadata"] = str(args.output.resolve())
        path = args.output / "identity.json"
        if path.exists():
            if json.loads(path.read_text()) != identity:
                raise ValueError("resume experiment identity changed")
        elif args.action == "pilot" and not any(args.checkpoint_dir.glob("checkpoint-*")):
            atomic_write_json(path, identity)
        else:
            raise ValueError("a fresh pilot requires a new checkpoint destination")
        ident = sha256_file(path)
        base, latest = recovery(args, target, cfg, ident, targs.world_size)
        points[0] = (ident, base, latest)
    if dist.is_initialized():
        dist.broadcast_object_list(points, src=0)
    ident, base, latest = points[0]
    start = base["step"]
    processor = AutoProcessor.from_pretrained(args.parent, local_files_only=True)
    config = AutoConfig.from_pretrained(args.parent, local_files_only=True)
    del (
        config.quantization_config
    )  # Native HF weight conversion unpacks the mixed FP4/FP8 publisher format.
    parent, info = AutoModelForMultimodalLM.from_pretrained(
        args.parent,
        config=config,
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
        raise ValueError(f"incomplete Inkling model: {info}")
    parent.eval().requires_grad_(False)
    adapter = OutputAdapter(
        parent.lm_head.in_features, parent.lm_head.out_features, cfg["adapter_rank"]
    )
    train = pq.read_table(args.data / "train.parquet")

    order = balanced_train_indices(
        train["data_source"].to_pylist(), cfg["seed"], cfg["max_steps"], targs.world_size
    )

    class Rows:
        def __len__(self):
            return len(order)

        def __getitem__(self, index):
            return train.slice(order[index], 1).to_pylist()[0]

    class MarkCheckpoint(TrainerCallback):
        def on_save(self, args_, state, control, **kwargs):
            if dist.is_initialized():
                dist.barrier()
            if targs.process_index == 0:
                path = args.checkpoint_dir / f"checkpoint-{state.global_step}"
                atomic_write_json(
                    path / "complete.json",
                    dict(
                        step=state.global_step,
                        identity_sha256=ident,
                        files=checkpoint_files(path, targs.world_size),
                        counts=dict(trainer.counts),
                        no_signal=trainer.no_signal,
                    ),
                )

    trainer = VisualTrainer(
        model=adapter,
        args=targs,
        train_dataset=Rows(),
        data_collator=collate,
        callbacks=[StopAt(target), MarkCheckpoint()],
    )
    trainer.parent, trainer.processor, trainer.recipe = parent, processor, cfg
    trainer.checkpoint_scratch = checkpoint_scratch
    trainer.log_dir = args.output
    trainer.counts, trainer.no_signal = Counter(latest["counts"]), latest["no_signal"]
    restart = args.checkpoint_dir / f"checkpoint-{latest['step']}" if latest["step"] else None
    if latest["step"] == target:
        adapter.load_state_dict(load_file(restart / "model.safetensors", device="cpu"))
        trainer.state = TrainerState.load_from_json(str(restart / "trainer_state.json"))
    else:
        trainer.train(resume_from_checkpoint=str(restart) if restart else None)
    if dist.is_initialized():
        dist.barrier()
    checkpoint = args.checkpoint_dir / f"checkpoint-{target}"
    if not (checkpoint / "complete.json").is_file() or trainer.state.global_step != target:
        raise RuntimeError("training ended before the requested checkpoint")
    state = load_file(checkpoint / "model.safetensors", device="cpu")
    if not all(torch.equal(state[key], v.cpu()) for key, v in adapter.state_dict().items()):
        raise ValueError("reloaded adapter differs from trained parameters")
    confirmation = target == cfg["max_steps"]
    rows = select_heldout(
        pq.read_table(args.data / "validation.parquet").to_pylist(), cfg, confirmation=confirmation
    )
    heldout = evaluate(trainer, rows)
    heldout["panel"] = "confirmation" if confirmation else "selection"
    heldout["view"] = "full_action"
    counts = trainer.counts.copy()
    counts.subtract(base["counts"])
    if any(value < 0 for value in counts.values()):
        raise ValueError("checkpoint counters decreased across this phase")
    norms = [
        float(r["grad_norm"])
        for r in trainer.state.log_history
        if "grad_norm" in r and r["step"] > start
    ]
    gradient = max(norms, default=0.0)
    rollout = rollout_counts(counts)
    passed = bool(
        counts["mixed_groups"]
        and counts["positive_rewards"]
        and rollout["by_view"]["full_action"]["successful_episodes"]
        and norms
        and all(math.isfinite(n) for n in norms)
        and gradient > 0
        and state["up.weight"].any()
    )
    if targs.process_index == 0:
        atomic_write_json(
            receipt,
            dict(
                passed=passed,
                step=target,
                checkpoint=str(checkpoint.resolve()),
                identity_sha256=ident,
                rollout=rollout,
                heldout=heldout,
                start_step=start,
                resume_checkpoint=str(args.resume.resolve()) if args.resume else None,
                restarted_at=latest["step"],
                checkpoint_manifest_sha256=sha256_file(checkpoint / "complete.json"),
                gradient_norm_max=gradient,
            ),
            allow_nan=False,
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
