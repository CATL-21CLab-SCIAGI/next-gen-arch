from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from archlab.architectures.inkling2 import (
    NativeInkling2Config,
    NativeInkling2ForConditionalGeneration,
    export_inkling2_mm_safetensors,
    load_inkling2_checkpoint,
)
from archlab.architectures.inkling2_decode import DecodeScheduleConfig, Inkling2DecodeEngine
from archlab.architectures.inkling2_vision import (
    NativeInkling2VisionConfig,
    init_inkling2_vision_weights,
    preprocess_inkling2_images,
)


def _make_tiny_mm_config(
    *,
    gradient_checkpointing: bool = False,
    loop_num_passes: int = 3,
    loop_controller: str = "cross_pass",
    vocab_size: int = 256,
    unpadded_vocab_size: int = 240,
    image_token_id: int = 200,
    eos_token_id: int = 201,
    pad_token_id: int = 199,
) -> tuple[NativeInkling2Config, NativeInkling2VisionConfig]:
    vision_cfg = NativeInkling2VisionConfig(
        "vit-mini-23l",
        hidden_size=48,
        intermediate_size=96,
        projection_hidden_dim=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        text_hidden_size=64,
        gradient_checkpointing=gradient_checkpointing,
    )
    cfg = NativeInkling2Config(
        vocab_size=vocab_size,
        unpadded_vocab_size=unpadded_vocab_size,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        layer_types=["full_attention", "conv_gated_deltanet", "full_attention", "conv_gated_deltanet"],
        loop_num_passes=loop_num_passes,
        loop_controller=loop_controller,
        loop_block_attn_res=True,
        loop_block_attn_res_blocks=2,
        modality_router_sep=True,
        gradient_checkpointing=gradient_checkpointing,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        image_token_id=image_token_id,
    )
    return cfg, vision_cfg


def _init_tiny_mm_weights(model: NativeInkling2ForConditionalGeneration, *, seed: int = 11) -> None:
    torch.manual_seed(seed)
    for n, p in model.model.named_parameters():
        if n.endswith((".gate.weight", ".proj", ".entry_qk", ".delta_query", "gate_up_proj", "down_proj")):
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
    init_inkling2_vision_weights(model.vision_tower, seed=seed)


def _make_sample_image(width: int = 80, height: int = 80) -> Image.Image:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    return Image.fromarray(arr, mode="RGB")


def test_inkling2_mini_preset_special_tokens() -> None:
    cfg = NativeInkling2Config(preset="inkling-2-mini")
    assert cfg.eos_token_id == 200006
    assert cfg.image_token_id == 200054
    assert cfg.pad_token_id == 199999
    assert cfg.vocab_size == 201024
    assert cfg.unpadded_vocab_size == 200058

    varloop_cfg = NativeInkling2Config(preset="tml-d24-varloop")
    assert varloop_cfg.eos_token_id == 200006
    assert varloop_cfg.image_token_id == 200054
    assert varloop_cfg.pad_token_id == 199999


def test_preprocess_inkling2_images_pad_mode_inkling2() -> None:
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 3] = 0
    rgba[0, 0, 3] = 255
    img = Image.fromarray(rgba, mode="RGBA")

    pv_ink, grid_ink = preprocess_inkling2_images([img], cell_size=40, pad_mode="inkling2")
    pv_zero, grid_zero = preprocess_inkling2_images([img], cell_size=40, pad_mode="zero")

    assert pv_ink.shape == pv_zero.shape
    assert torch.equal(grid_ink, grid_zero)
    assert int(grid_ink[0].prod().item()) == 1
    assert not torch.allclose(pv_ink, pv_zero)


def test_grad_checkpoint_cached_vision_and_slot_mismatch() -> None:
    cfg_no_ckpt, vis_no_ckpt = _make_tiny_mm_config(gradient_checkpointing=False)
    cfg_ckpt, vis_ckpt = _make_tiny_mm_config(gradient_checkpointing=True)

    m_ref = NativeInkling2ForConditionalGeneration(cfg_no_ckpt, vis_no_ckpt).to(torch.float32)
    _init_tiny_mm_weights(m_ref, seed=7)
    m_ckpt = NativeInkling2ForConditionalGeneration(cfg_ckpt, vis_ckpt).to(torch.float32)
    m_ckpt.load_state_dict(m_ref.state_dict(), strict=True)

    m_ref.train()
    m_ckpt.train()

    img = _make_sample_image(80, 80)
    pv, grid = preprocess_inkling2_images([img], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())
    assert n_vis == 4
    input_ids = torch.tensor(
        [[1, 2] + [cfg_no_ckpt.image_token_id] * n_vis + [5, 6, 7, 8]],
        dtype=torch.long,
    )

    h_ref = m_ref.forward_hidden(input_ids, pixel_values=pv, image_grid_thw=grid)
    h_ckpt = m_ckpt.forward_hidden(input_ids, pixel_values=pv, image_grid_thw=grid)
    assert torch.allclose(h_ref, h_ckpt, atol=1e-5, rtol=1e-5)

    loss_ref = h_ref.pow(2).mean()
    loss_ckpt = h_ckpt.pow(2).mean()
    loss_ref.backward()
    loss_ckpt.backward()

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None, f"missing grad for {n2}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {n1}"

    m_ref.eval()
    with torch.no_grad():
        cached_vis = m_ref.vision_tower(pv, grid)
        h_live = m_ref.forward_hidden(input_ids, pixel_values=pv, image_grid_thw=grid)
        h_cached = m_ref.forward_hidden_with_cached_vision(
            input_ids, cached_vision_embeds=cached_vis
        )
        assert torch.equal(h_live, h_cached)

        bad_ids = torch.tensor([[1, 2, cfg_no_ckpt.image_token_id, 5]], dtype=torch.long)
        with pytest.raises(ValueError, match="slot count"):
            m_ref.forward_hidden(bad_ids, pixel_values=pv, image_grid_thw=grid)
        with pytest.raises(ValueError, match="slot count"):
            m_ref.forward_hidden_with_cached_vision(bad_ids, cached_vision_embeds=cached_vis)


def test_ragged_decode_engine_multimodal_parity() -> None:
    cfg, vis_cfg = _make_tiny_mm_config(gradient_checkpointing=False)
    model = NativeInkling2ForConditionalGeneration(cfg, vis_cfg).to(torch.float32)
    _init_tiny_mm_weights(model, seed=11)
    model.eval()

    img = _make_sample_image(80, 80)
    pv, grid = preprocess_inkling2_images([img], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())
    assert n_vis == 4

    p01 = [3, 4] + [cfg.image_token_id] * n_vis + [10, 11]
    p2 = [12, 13, 14]
    p3 = [15] + [cfg.image_token_id] * n_vis + [16, 17, 18, 19, 20]

    sched = DecodeScheduleConfig(max_seq_len=64)
    single = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch = Inkling2DecodeEngine(model, batch_size=4, schedule=sched)

    with torch.no_grad():
        bad_ids = torch.tensor([[3, cfg.image_token_id, 10]], dtype=torch.long)
        with pytest.raises(ValueError, match="slot count"):
            single.prefill(bad_ids, pixel_values=pv, image_grid_thw=grid)

        logits_01 = single.prefill(
            torch.tensor([p01], dtype=torch.long), pixel_values=pv, image_grid_thw=grid
        )
        assert single.last_vision_embeds is not None
        batch.prefill_slots_from_single(single, [0, 1])

        logits_2 = single.prefill(torch.tensor([p2], dtype=torch.long))
        batch.prefill_slots_from_single(single, [2])

        logits_3 = single.prefill(
            torch.tensor([p3], dtype=torch.long), pixel_values=pv, image_grid_thw=grid
        )
        batch.prefill_slots_from_single(single, [3])

        assert batch.slot_pos.tolist() == [len(p01), len(p01), len(p2), len(p3)]

        toks1 = torch.tensor([[21], [22], [23], [24]], dtype=torch.long)
        dec_logits1 = batch.decode_step(toks1)

        full_seqs = [
            p01 + [21],
            p01 + [22],
            p2 + [23],
            p3 + [24],
        ]
        for idx, seq in enumerate(full_seqs):
            inp = torch.tensor([seq], dtype=torch.long)
            if idx in (0, 1, 3):
                ref_h = model.forward_hidden(inp, pixel_values=pv, image_grid_thw=grid)
            else:
                ref_h = model.forward_hidden(inp)
            ref_logits = model.lm_head(ref_h[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size]
            assert torch.allclose(dec_logits1[idx : idx + 1, :1, :], ref_logits, atol=5e-3, rtol=5e-3), (
                f"step 1 mismatch on slot {idx}"
            )

        active = torch.tensor([True, True, False, True], dtype=torch.bool)
        toks2 = torch.tensor([[31], [32], [cfg.pad_token_id], [34]], dtype=torch.long)
        dec_logits2 = batch.decode_step(toks2, active_mask=active)
        assert batch.slot_pos.tolist() == [len(p01) + 2, len(p01) + 2, len(p2) + 1, len(p3) + 2]

        full_seqs2 = {
            0: p01 + [21, 31],
            1: p01 + [22, 32],
            3: p3 + [24, 34],
        }
        for idx, seq in full_seqs2.items():
            inp = torch.tensor([seq], dtype=torch.long)
            ref_h = model.forward_hidden(inp, pixel_values=pv, image_grid_thw=grid)
            ref_logits = model.lm_head(ref_h[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size]
            assert torch.allclose(dec_logits2[idx : idx + 1, :1, :], ref_logits, atol=5e-3, rtol=5e-3), (
                f"step 2 mismatch on slot {idx}"
            )

        batch.copy_slot_to_single(0, single)
        assert int(single.slot_pos[0].item()) == len(p01) + 2
        adv_logits = single.advance_single_tokens([40, 41, 42], chunk_size=2)
        seq_after_adv = p01 + [21, 31, 40, 41, 42]
        ref_h_adv = model.forward_hidden(
            torch.tensor([seq_after_adv], dtype=torch.long), pixel_values=pv, image_grid_thw=grid
        )
        ref_logits_adv = model.lm_head(ref_h_adv[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size]
        assert torch.allclose(adv_logits[:, -1:, :], ref_logits_adv, atol=5e-3, rtol=5e-3)

        assert logits_01.shape[-1] == cfg.unpadded_vocab_size
        assert logits_2.shape[-1] == cfg.unpadded_vocab_size
        assert logits_3.shape[-1] == cfg.unpadded_vocab_size


def test_export_and_reload_mm_safetensors_roundtrip(tmp_path: Path) -> None:
    cfg, vis_cfg = _make_tiny_mm_config(gradient_checkpointing=False)
    model = NativeInkling2ForConditionalGeneration(cfg, vis_cfg)
    _init_tiny_mm_weights(model, seed=17)
    model = model.to(torch.bfloat16)
    model.eval()

    parent_dir = tmp_path / "parent_hf"
    parent_dir.mkdir(parents=True)
    (parent_dir / "tokenizer_config.json").write_text('{"pad_token": "<|endoftext|>"}')
    (parent_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "inkling2",
                "quantization_config": {"quant_method": "fp4"},
                "text_config": {"hidden_size": 64},
            }
        )
    )

    out_dir = tmp_path / "exported_hf"
    meta = export_inkling2_mm_safetensors(model, out_dir, parent_dir=parent_dir)
    assert (out_dir / "model.safetensors.index.json").exists()
    assert (out_dir / "tokenizer_config.json").exists()
    exported_cfg = json.loads((out_dir / "config.json").read_text())
    assert "quantization_config" not in exported_cfg
    assert meta["tensors"] > 0

    reloaded = NativeInkling2ForConditionalGeneration(cfg, vis_cfg).to(torch.bfloat16)
    reloaded.eval()
    load_inkling2_checkpoint(reloaded, out_dir)

    img = _make_sample_image(80, 80)
    pv, grid = preprocess_inkling2_images([img], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())
    input_ids = torch.tensor([[1, 2] + [cfg.image_token_id] * n_vis + [5, 6]], dtype=torch.long)

    with torch.no_grad():
        h1 = model.forward_hidden(input_ids, pixel_values=pv.to(torch.bfloat16), image_grid_thw=grid)
        h2 = reloaded.forward_hidden(input_ids, pixel_values=pv.to(torch.bfloat16), image_grid_thw=grid)
        assert torch.allclose(h1, h2, atol=1e-3, rtol=1e-3)


def test_ragged_decode_step_zero_sync_and_overflow_guard() -> None:
    cfg, vis_cfg = _make_tiny_mm_config(gradient_checkpointing=False)
    model = NativeInkling2ForConditionalGeneration(cfg, vis_cfg).to(torch.float32)
    _init_tiny_mm_weights(model, seed=19)
    model.eval()

    max_seq = 12
    sched = DecodeScheduleConfig(max_seq_len=max_seq)
    single = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch = Inkling2DecodeEngine(model, batch_size=3, schedule=sched)

    p0 = [3, 4, 5]
    p1 = [6, 7, 8, 9]
    p2 = [10, 11]

    with torch.no_grad():
        single.prefill(torch.tensor([p0], dtype=torch.long))
        batch.prefill_slots_from_single(single, [0])
        single.prefill(torch.tensor([p1], dtype=torch.long))
        batch.prefill_slots_from_single(single, [1])
        single.prefill(torch.tensor([p2], dtype=torch.long))
        batch.prefill_slots_from_single(single, [2])

        # Step 1: all active.
        batch.decode_step(torch.tensor([[20], [21], [22]], dtype=torch.long))
        # Snapshot finished slot 1 states after step 1.
        pos1_snap = int(batch.slot_pos[1].item())
        hist1_snap = [st.k_conv.hist[1].clone() for st in batch.visit_states]
        kv1_snap = [
            (st.k_dense[1, :pos1_snap].clone(), st.v_dense[1, :pos1_snap].clone())
            if st.k_dense is not None
            else (st.k_win[1].clone(), st.v_win[1].clone())
            for st in batch.visit_states
        ]

        # Step 2: slot 1 inactive; slots 0 and 2 active.
        act_mixed = torch.tensor([True, False, True], dtype=torch.bool)
        batch.decode_step(torch.tensor([[23], [cfg.pad_token_id], [24]], dtype=torch.long), active_mask=act_mixed)
        # Step 3: all slots inactive (matches sync_every=16 tail).
        act_none = torch.tensor([False, False, False], dtype=torch.bool)
        batch.decode_step(
            torch.tensor([[cfg.pad_token_id], [cfg.pad_token_id], [cfg.pad_token_id]], dtype=torch.long),
            active_mask=act_none,
        )

        # Finished slot 1 must remain completely untouched.
        assert int(batch.slot_pos[1].item()) == pos1_snap
        for idx, st in enumerate(batch.visit_states):
            assert torch.equal(st.k_conv.hist[1], hist1_snap[idx])
            if st.k_dense is not None:
                assert torch.equal(st.k_dense[1, :pos1_snap], kv1_snap[idx][0])
                assert torch.equal(st.v_dense[1, :pos1_snap], kv1_snap[idx][1])
            else:
                assert torch.equal(st.k_win[1], kv1_snap[idx][0])
                assert torch.equal(st.v_win[1], kv1_snap[idx][1])

        # Copy untouched slot 1 to single and advance to verify parity vs full forward.
        batch.copy_slot_to_single(1, single)
        adv_logits = single.advance_single_tokens([30, 31], chunk_size=2)
        ref_h = model.forward_hidden(torch.tensor([p1 + [21, 30, 31]], dtype=torch.long))
        ref_logits = model.lm_head(ref_h[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size]
        assert torch.allclose(adv_logits[:, -1:, :], ref_logits, atol=5e-3, rtol=5e-3)

        # Verify slot 0 active parity as well (positions [3->4->5]).
        batch.copy_slot_to_single(0, single)
        adv0 = single.advance_single_tokens([40], chunk_size=1)
        ref0_h = model.forward_hidden(torch.tensor([p0 + [20, 23, 40]], dtype=torch.long))
        ref0_logits = model.lm_head(ref0_h[:, -1:, : cfg.hidden_size])[..., : cfg.unpadded_vocab_size]
        assert torch.allclose(adv0[:, -1:, :], ref0_logits, atol=5e-3, rtol=5e-3)

        # Advance cur_pos to max_seq without active slots: must NOT raise.
        batch.cur_pos = max_seq
        batch.decode_step(
            torch.tensor([[cfg.pad_token_id], [cfg.pad_token_id], [cfg.pad_token_id]], dtype=torch.long),
            active_mask=act_none,
        )

        # Active slot reaching max_seq MUST raise KV cache overflow.
        batch.slot_pos[0] = max_seq
        with pytest.raises(RuntimeError, match="KV cache exceeded max_seq_len"):
            batch.decode_step(
                torch.tensor([[41], [cfg.pad_token_id], [cfg.pad_token_id]], dtype=torch.long),
                active_mask=torch.tensor([True, False, False], dtype=torch.bool),
            )

