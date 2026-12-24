"""Exercise the pinned package's GRPO update, gradient and optimizer/RNG restart."""

from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

if version("transformers") != "5.25.1":
    pytest.skip("Inkling's native publisher runtime is required", allow_module_level=True)
pytest.importorskip("verl.trainer.ppo.core_algos")
from safetensors.torch import load_file

from archlab.training import inkling_rl as rl


def test_model_save_streams_local_safetensors_and_verifies_object_readback(tmp_path, monkeypatch):
    import safetensors.torch

    destination, scratch = tmp_path / "oss", tmp_path / "scratch"
    scratch.mkdir()
    model = rl.OutputAdapter(3, 5, 2)
    trainer = rl.VisualTrainer(
        model=model,
        args=rl.TrainingArguments(output_dir=str(destination), use_cpu=True, report_to=[]),
    )
    trainer.checkpoint_scratch = scratch
    native_save = safetensors.torch.save_file

    def local_only(tensors, filename, **kwargs):
        assert Path(filename).is_relative_to(scratch)
        return native_save(tensors, filename, **kwargs)

    monkeypatch.setattr(safetensors.torch, "save_file", local_only)
    checkpoint = destination / "checkpoint-4"
    trainer.save_model(str(checkpoint))
    stored = load_file(checkpoint / "model.safetensors")
    assert all(torch.equal(stored[name], value) for name, value in model.state_dict().items())
    assert (checkpoint / "training_args.bin").is_file()
    assert list(scratch.iterdir()) == []
    with pytest.raises(FileExistsError):
        trainer.save_model(str(checkpoint))

    def damaged_upload(src, dst, *, length):
        dst.write(src.read(1))

    monkeypatch.setattr(rl.shutil, "copyfileobj", damaged_upload)
    incomplete = destination / "checkpoint-8"
    with pytest.raises(OSError, match="readback differs"):
        trainer.save_model(str(incomplete))
    assert not (incomplete / "complete.json").exists()
    assert list(scratch.iterdir()) == []


def test_group_update_restart_matches_uninterrupted(tmp_path, monkeypatch):
    parent = SimpleNamespace(
        lm_head=torch.nn.Linear(3, 5, bias=False).requires_grad_(False),
        logit_softcap=torch.nn.Identity(),
    )
    monkeypatch.setattr(rl, "visual_prompt", lambda *args: {})
    draws = 0

    def sample(parent, adapter, processor, inputs, row, cfg, train):
        nonlocal draws
        # A controlled two-response group isolates resume and optimizer behavior.
        with torch.no_grad():
            hidden = torch.randn(2 + draws % 2, 3)
            tokens = torch.randint(0, 5, (len(hidden),))
            logits = parent.lm_head(hidden) + adapter(hidden)
            old = torch.log_softmax(logits, dim=-1).gather(-1, tokens[:, None]).squeeze(1)
            draws += 1
            return dict(
                hidden=hidden,
                tokens=tokens,
                old=old,
                score=float(draws % 2),
                success=bool(draws % 2),
                ended=True,
            )

    monkeypatch.setattr(rl, "sample", sample)

    def decision_group(model, actor, parent, processor, row, cfg, device):
        traces = [sample(parent, actor, processor, {}, row, cfg, True) for _ in range(2)]
        loss, error = rl.group_loss(model, parent, traces, cfg)
        return loss, error, traces, {}

    monkeypatch.setattr(rl, "decision_group", decision_group)

    def run(output, target, resume=None):
        rl.set_seed(33)
        model = rl.OutputAdapter(3, 5, 2)
        args = rl.TrainingArguments(
            output_dir=str(output),
            use_cpu=True,
            per_device_train_batch_size=1,
            max_steps=2,
            save_steps=2,
            logging_steps=1,
            learning_rate=0.001,
            remove_unused_columns=False,
            report_to=[],
            dataloader_pin_memory=False,
            disable_tqdm=True,
            optim="adamw_torch",
            lr_scheduler_type="constant",
            seed=33,
        )
        trainer = rl.VisualTrainer(
            model=model,
            args=args,
            train_dataset=[{"id": i, "data_source": "inkling_navigation"} for i in range(10)],
            data_collator=rl.collate,
            callbacks=[rl.StopAt(target)],
        )
        trainer.parent, trainer.processor = parent, None
        trainer.recipe = dict(
            group_size=2,
            temperature=1.0,
            max_replay_logprob_error=0.001,
            max_steps_without_signal=2,
        )
        trainer.counts, trainer.no_signal, trainer.log_dir = Counter(), 0, tmp_path
        trainer.train(resume_from_checkpoint=resume)
        assert trainer.counts["positive_rewards"] == trainer.counts["mixed_groups"] > 0
        by_view = rl.rollout_counts(trainer.counts)["by_view"]
        view = "first_decision" if target == 2 else "full_action"
        assert by_view[view]["by_source"]["inkling_navigation"]["successful_episodes"] > 0
        assert by_view[view]["by_source"]["inkling_workplace"]["successful_episodes"] == 0
        checkpoint = output / f"checkpoint-{target}"
        assert rl.checkpoint_files(checkpoint, 1)["optimizer.pt"]
        assert model.up.weight.norm().item() > 0
        return load_file(checkpoint / "model.safetensors")

    expected = run(tmp_path / "uninterrupted", 2)
    staged = tmp_path / "staged"
    run(staged, 1)
    resumed = run(staged, 2, str(staged / "checkpoint-1"))
    assert all(torch.equal(value, resumed[name]) for name, value in expected.items())


def test_confirmation_panel_excludes_selection_source_groups():
    rows = [
        {"data_source": source, "extra_info": {"group_id": f"{source}-{i // 3}", "task_id": str(i)}}
        for i in range(60)
        for source in ("nav", "tools")
    ]
    cfg = dict(seed=639, heldout_per_source=3, confirmation_per_source=4)
    first = rl.select_heldout(rows, cfg, confirmation=False)
    final = rl.select_heldout(list(reversed(rows)), cfg, confirmation=True)
    assert len(first) == 6 and len(final) == 8
    assert set(r["extra_info"]["group_id"] for r in first).isdisjoint(
        r["extra_info"]["group_id"] for r in final
    )
    assert final == rl.select_heldout(rows, cfg, confirmation=True)


def test_resume_uses_committed_counts_for_phase_and_preserves_incomplete(tmp_path):
    import json

    from archlab.artifacts import sha256_file

    root = tmp_path / "checkpoints"
    cfg = {"wave_one_steps": 128}
    identity = "run"
    for step in (4, 16, 32):
        path = root / f"checkpoint-{step}"
        path.mkdir(parents=True)
        for name in (
            "model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
            "rng_state.pth",
        ):
            (path / name).write_text(name)
        marker = dict(
            files=rl.checkpoint_files(path, 1),
            step=step,
            identity_sha256=identity,
            counts=dict(positive_rewards=step + 1),
            no_signal=step // 16,
        )
        (path / "complete.json").write_text(json.dumps(marker))
    anchor = root / "checkpoint-4"
    (tmp_path / "pilot.json").write_text(
        json.dumps(
            dict(
                passed=True,
                identity_sha256=identity,
                step=4,
                checkpoint=str(anchor),
                checkpoint_manifest_sha256=sha256_file(anchor / "complete.json"),
            )
        )
    )
    incomplete = root / "checkpoint-48"
    incomplete.mkdir()
    (incomplete / "partial").write_bytes(b"in progress")
    args = SimpleNamespace(action="train", output=tmp_path, checkpoint_dir=root, resume=anchor)
    base, latest = rl.recovery(args, 128, cfg, identity, 1)
    assert base["step"] == 4 and latest["step"] == 32
    assert latest["counts"]["positive_rewards"] - base["counts"]["positive_rewards"] == 28
    assert latest["no_signal"] == 2
    (preserved,) = (root / ".incomplete").glob("checkpoint-48-*/partial")
    assert preserved.read_bytes() == b"in progress"
    # An interruption between saving the endpoint and publishing its evaluation needs only evaluation.
    assert rl.recovery(args, 32, cfg, identity, 1)[1]["step"] == 32
    (root / "checkpoint-32" / "optimizer.pt").write_text("corrupt")
    with pytest.raises(ValueError, match="contents or lineage changed"):
        rl.recovery(args, 128, cfg, identity, 1)


def test_score_extracts_only_final_content_and_rejects_extra_calls():
    class Parser:
        def parse_response(self, response, *, prefix):
            if response == "malformed":
                raise ValueError("invalid tool JSON")
            return response

    parser = Parser()
    assert rl.final_content(parser, {"reasoning_content": "L", "content": "R"}, []) == "R"
    assert rl.final_content(parser, {"content": "R", "tool_calls": [{"name": "unused"}]}, []) == ""
    assert rl.final_content(parser, {"reasoning_content": "R"}, []) == ""
    assert rl.final_content(parser, "malformed", []) == ""


def test_submitted_action_rejects_other_channels_and_requires_terminal_token():
    class Parser:
        eos_token_id = 200006
        all_special_ids = [200010, 200006, 200001, 200008]

        def parse_response(self, response, *, prefix):
            assert prefix == [200010, 200001, 200004] and response == [49, 200010]
            return {"content": "R"}

    tokenizer = Parser()
    prefix = [200010, 200001, 200004]
    for terminal in (200006, 200010):
        assert rl.submitted_action(tokenizer, [49, terminal], prefix, 200010) == "R"
        assert rl.submitted_action(tokenizer, [49, 200008, terminal], prefix, 200010) == ""
    assert rl.submitted_action(tokenizer, [49], prefix, 200010) == ""


def test_balanced_training_interleaves_families_for_both_views():
    sources = [rl.SOURCES[0]] * 10 + [rl.SOURCES[1]] * 5
    for world in (1, 3, 8):
        order = rl.balanced_train_indices(sources, 639, 12, world)
        assert order == rl.balanced_train_indices(sources, 639, 12, world)
        assert order != rl.balanced_train_indices(sources, 640, 12, world)
        for view in (0, 1):
            family = Counter(
                sources[idx] for i, idx in enumerate(order) if (i // world) % 2 == view
            )
            assert family[rl.SOURCES[0]] == family[rl.SOURCES[1]]
        for source in rl.SOURCES:
            pool = [idx for idx in order if sources[idx] == source]
            cycle = sources.count(source)
            assert all(
                len(set(pool[i : i + cycle])) == len(pool[i : i + cycle])
                for i in range(0, len(pool), cycle)
            )


def test_decision_policy_samples_and_replays_the_same_four_action_mixture(monkeypatch):
    from archlab.data import inkling_decisions

    tok = SimpleNamespace(
        encode=lambda s, **kwargs: [ord(s) - 65],
        decode=lambda ids: chr(ids[0] + 65),
        eos_token_id=7,
        pad_token_id=9,
    )
    processor = SimpleNamespace(tokenizer=tok)
    hidden = torch.tensor([[[2.0, -1.0]]])
    parent = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 4, bias=False).requires_grad_(False),
        logit_softcap=torch.nn.Identity(),
    )

    def generate(*, generation_config):
        assert generation_config.max_new_tokens == 1 and generation_config.output_logits
        return SimpleNamespace(logits=(parent.logit_softcap(parent.lm_head(hidden))[:, -1, :],))

    parent.generate = generate
    labels, rewards = tuple("ABCD"), (1.0, 0.0, 0.0, 0.0)
    monkeypatch.setattr(
        inkling_decisions, "decision_view", lambda row: ({"labels": labels}, labels, rewards)
    )

    class Inputs(dict):
        input_ids = torch.tensor([[2, 3]])

    def prompt(proc, row, cfg, device):
        assert row == {"labels": labels}
        return Inputs()

    monkeypatch.setattr(rl, "visual_prompt", prompt)
    cfg = dict(
        decision_epsilon=0.2, decision_group_size=64, temperature=1.0, max_replay_logprob_error=1e-6
    )
    torch.manual_seed(115)
    adapter = rl.OutputAdapter(2, 4, 2)
    loss, error, traces, evidence = rl.decision_group(
        adapter,
        adapter,
        parent,
        processor,
        {},
        cfg,
        "cpu",
        generator=torch.Generator().manual_seed(314),
    )
    p = torch.tensor(evidence["native_label_logits"]).softmax(0) * 0.8 + 0.05
    assert torch.allclose(p, torch.tensor(evidence["mixture_probabilities"]))
    assert all(
        t["tokens"] == [i] and t["score"] == rewards[i]
        for t, i in zip(traces, evidence["action_indices"], strict=True)
    )
    assert len({t["score"] for t in traces}) == 2
    assert error == 0
    loss.backward()
    assert 0 < adapter.up.weight.grad.norm() < float("inf")

    # A uniform logit offset leaves probabilities unchanged and must still fail the native-head check.
    def shifted(**kwargs):
        (logits,) = generate(**kwargs).logits
        return SimpleNamespace(logits=(logits + 0.5,))

    parent.generate = shifted
    with pytest.raises(ValueError, match="differs from native generation logits"):
        rl.decision_group(adapter, adapter, parent, processor, {}, cfg, "cpu")


def test_navigation_tool_requires_explicit_selection_public_prompt_and_original_grid():
    import io

    from PIL import Image

    from archlab.data.inkling_navigation import PROMPT
    from archlab.data.inkling_visual_actions import board_image

    adapter = object()
    messages = [{"role": "user", "content": PROMPT}]
    pixels = board_image(["...", ".#."], (0, 0), (1, 2))
    image = [{"bytes": pixels}]
    choose = rl.navigation_adapter_for_request
    assert choose(adapter, tool=rl.NAVIGATION_TOOL, messages=messages, images=image) is adapter
    assert choose(adapter, tool=None, messages=messages, images=image) is None
    assert choose(adapter, tool="other", messages=messages, images=image) is None
    assert choose(adapter, tool=rl.NAVIGATION_TOOL, messages=messages, images=[]) is None
    assert (
        choose(adapter, tool=rl.NAVIGATION_TOOL, messages=messages, images=[{"bytes": b"wrong"}])
        is None
    )
    assert (
        choose(
            adapter,
            tool=rl.NAVIGATION_TOOL,
            messages=[{"role": "user", "content": "shortest_grid_route"}],
            images=image,
        )
        is None
    )
    with Image.open(io.BytesIO(pixels)) as edited:
        edited.putpixel((1, 1), (255, 0, 255))
        buf = io.BytesIO()
        edited.save(buf, format="PNG")
    assert (
        choose(
            adapter, tool=rl.NAVIGATION_TOOL, messages=messages, images=[{"bytes": buf.getvalue()}]
        )
        is None
    )


def test_native_output_hooks_do_not_modify_concurrent_or_nested_parent_requests():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(3)
    module = torch.nn.Identity()
    token = torch.tensor([17.0])

    def call(offset):
        adjust = (lambda _module, _args, y: y + offset) if offset else None
        with rl._request_output_hook(module, adjust):
            barrier.wait(timeout=5)
            own = module(token)
            with rl._request_output_hook(module, None):
                inner = module(token)
            barrier.wait(timeout=5)
            return own.item(), inner.item()

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(call, (0, 2, 5))) == [(17.0, 17.0), (19.0, 17.0), (22.0, 17.0)]
    assert torch.equal(module(token), token) and not module._forward_hooks


def test_workplace_tool_validates_public_directory_and_keeps_other_adapters_separate(monkeypatch):
    from PIL import Image

    from archlab.data.inkling_visual_actions import WORK_INSTRUCTION, directory_image, png
    from archlab.data.inkling_visual_expansion import WORK_V2_INSTRUCTION

    head, nav = object(), object()
    images = [
        {"bytes": png(directory_image([(f"Name {i}", f"staff{i}@example.test") for i in range(4)]))}
    ]
    choose = rl.workplace_adapter_for_request
    for prefix in (WORK_INSTRUCTION, WORK_V2_INSTRUCTION):
        msgs = [{"role": "user", "content": prefix + "Email Anya the report."}]
        assert choose(head, tool=rl.WORKPLACE_TOOL, messages=msgs, images=images) is head
    assert choose(head, tool=None, messages=msgs, images=images) is None
    assert choose(head, tool=rl.NAVIGATION_TOOL, messages=msgs, images=images) is None
    assert (
        choose(
            head,
            tool=rl.WORKPLACE_TOOL,
            messages=msgs,
            images=[{"bytes": png(Image.new("RGB", (414, 160), "white"))}],
        )
        is None
    )
    assert (
        choose(
            head,
            tool=rl.WORKPLACE_TOOL,
            messages=[dict(role="user", content=WORK_V2_INSTRUCTION)],
            images=images,
        )
        is None
    )
    monkeypatch.setattr(rl, "visual_prompt", lambda *a: None)
    monkeypatch.setattr(rl, "generate_final_text", lambda model, active, *other: active)
    assert (
        rl.generate_request(None, nav, None, msgs, images, {}, None, tool=rl.WORKPLACE_TOOL) is None
    )
    assert (
        rl.generate_request(
            None, nav, None, msgs, images, {}, None, tool=rl.WORKPLACE_TOOL, workplace_adapter=head
        )
        is head
    )
    assert (
        rl.generate_request(
            None, nav, None, msgs, images, {}, None, tool=rl.NAVIGATION_TOOL, workplace_adapter=head
        )
        is None
    )
    assert (
        rl.generate_request(None, nav, None, msgs, images, {}, None, workplace_adapter=head) is None
    )
