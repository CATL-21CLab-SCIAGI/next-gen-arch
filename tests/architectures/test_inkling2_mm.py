"""Unit tests for Inkling2-MM Vision, Looped MoE Backbone, MTP, Modality Routing, and Paper Hybrid Quant."""

from __future__ import annotations

import io

import torch
from PIL import Image

from archlab.architectures.inkling2 import (
    NativeInkling2Config,
    NativeInkling2ForConditionalGeneration,
    inkling2_mm_metadata,
    inkling2_mm_model_flops,
    load_inkling2_mm,
)
from archlab.architectures.inkling2_vision import (
    NativeInkling2VisionConfig,
    NativeInkling2VisionModel,
    get_vision_bilinear_indices_and_weights,
    init_inkling2_vision_weights,
    preprocess_inkling2_images,
)
from archlab.architectures.tilelang_quant import QuantizedLinear, apply_student_quantization
from archlab.training.pretrain import _streaming_mtp_loss


def test_vision_config_and_bilinear_interpolation_invariants() -> None:
    # At native 32x32 patch grid (16x16 merged cells, merge=2, align_corners=False), points match centers.
    grid = torch.tensor([[1, 32, 32]], dtype=torch.long)
    idx, w = get_vision_bilinear_indices_and_weights(grid, num_grid_per_side=32, spatial_merge_size=2)
    assert idx.shape == (1024, 4) and w.shape == (1024, 4)
    assert torch.allclose(w.max(dim=-1).values, torch.ones(1024), atol=1e-5)

    # Non-square multi-image grid
    grid2 = torch.tensor([[1, 4, 6], [1, 6, 8]], dtype=torch.long)
    idx2, w2 = get_vision_bilinear_indices_and_weights(grid2, num_grid_per_side=32, spatial_merge_size=2)
    assert idx2.shape == (24 + 48, 4)
    assert torch.allclose(w2.sum(dim=-1), torch.ones(72), atol=1e-5)


def test_vision_preprocess_and_forward_backward() -> None:
    imgs = []
    for size in ((120, 80), (65, 95)):
        buf = io.BytesIO()
        Image.new("RGB", size, (40, 140, 220)).save(buf, format="WEBP")
        imgs.append(buf.getvalue())
    px, grid_thw = preprocess_inkling2_images(imgs)
    # 120x80 -> 2x3 cells (6), 65x95 -> 3x2 cells (6) => 12 cells total of 40x40x3
    assert tuple(grid_thw.tolist()) == ([1, 2, 3], [1, 3, 2])
    assert px.shape == (12, 40, 40, 3)
    assert float(px.min()) >= -1.001 and float(px.max()) <= 1.001

    cfg = NativeInkling2VisionConfig(
        "vit-base-12l", hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=128, projection_hidden_dim=128, text_hidden_size=128,
    )
    vit = NativeInkling2VisionModel(cfg)
    init_inkling2_vision_weights(vit, seed=7)
    out = vit(px, grid_thw)
    assert out.shape == (12, 128)
    out.pow(2).sum().backward()
    assert vit.embeddings.patch_embedding.weight.grad is not None
    assert vit.layers[0].lambda_1.grad is not None
    assert vit.merger.linear_2.weight.grad is not None


def test_mm_r2_q38_preset_alignment() -> None:
    cfg = NativeInkling2Config("mm-r2-q38")
    assert cfg.hidden_size == 1536 and cfg.hidden_size % 256 == 0
    assert cfg.moe_intermediate_size == 768 and cfg.moe_intermediate_size % 256 == 0
    assert cfg.num_hidden_layers == 18
    assert (cfg.loop_core_start, cfg.loop_core_end, cfg.loop_num_passes) == (6, 12, 3)
    assert cfg.n_routed_experts == 64 and cfg.num_experts_per_tok == 6
    assert cfg.eos_token_id == 248044 and cfg.image_token_id == 248056


def _tiny_mm_model(*, mtp_weight: float = 0.0, modality_router_sep: bool = True) -> NativeInkling2ForConditionalGeneration:
    tcfg = NativeInkling2Config(
        "matched-1b",
        hidden_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=64,
        rel_extent=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        vocab_size=512,
        unpadded_vocab_size=512,
        eos_token_id=1,
        image_token_id=2,
        n_layers_per_attn_res_block=2,
        global_interval=4,
        loop_core_start=1,
        loop_core_end=3,
        loop_num_passes=2,
        loop_controller="cross_pass",
        mtp_loss_weight=mtp_weight,
        modality_router_sep=modality_router_sep,
    )
    vcfg = NativeInkling2VisionConfig(
        "vit-base-12l",
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        projection_hidden_dim=256,
        text_hidden_size=256,
    )
    model = NativeInkling2ForConditionalGeneration(tcfg, vcfg)
    for n, p in model.model.named_parameters():
        if n.endswith((".gate.weight", ".proj", ".entry_qk", ".delta_query", "gate_up_proj", "down_proj")):
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
    init_inkling2_vision_weights(model.vision_tower, seed=11)
    model.train()
    return model


def test_mm_end_to_end_grad_flow_mtp_modality_routing_and_paper_hybrid() -> None:
    torch.manual_seed(42)
    model = _tiny_mm_model(mtp_weight=0.2, modality_router_sep=True)
    meta = inkling2_mm_metadata(model)
    assert meta["arch"] == "inkling2_mm"
    assert meta["mtp_parameters"] > 0 and meta["vision_parameters"] > 0
    assert inkling2_mm_model_flops(model, 32, mm_vision_token_fraction=0.1) > 0

    x = torch.randint(10, 500, (2, 24), dtype=torch.long)
    x[0, 1:5] = 2  # 4 visual tokens for image 0
    x[1, 1:5] = 2  # 4 visual tokens for image 1
    y = torch.randint(10, 500, (2, 24), dtype=torch.long)
    m = torch.ones((2, 24), dtype=torch.float32)
    m[:, 1:5] = 0.0
    px = torch.randn((8, 40, 40, 3), dtype=torch.float32)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long)

    out = model(x, pixel_values=px, image_grid_thw=grid, labels=y)
    assert torch.isfinite(out.loss)
    h = model.forward_hidden(x, pixel_values=px, image_grid_thw=grid)
    mtp = _streaming_mtp_loss(model, h, y, m, head_chunk=128, normalizer=float(m.sum().item()), compiled=False)
    assert mtp is not None and torch.isfinite(mtp)
    (out.loss + mtp).backward()

    assert model.vision_tower.embeddings.patch_embedding.weight.grad is not None
    assert model.vision_tower.merger.linear_1.weight.grad is not None
    assert model.model.embed_tokens.weight.grad is not None
    assert model.model.mtp_layers[0].eh_proj.weight.grad is not None
    assert model.model.mtp_layers[0].ffn.fc1.weight.grad is not None

    # Modality-separated router accumulated 2 forwards * (4*2=8 visual tokens) * top-k=2 = 32 on layer 0
    router0 = model.model.layers[0].mlp.gate
    assert int(router0._step_visual_expert_counts.sum().item()) == 32
    assert int(router0._step_expert_counts.sum().item()) == 2 * 40 * 2

    # Paper hybrid quantization leaves vision_tower in BF16/unwrapped while setting dense->mxfp8 and body MoE->nvfp4
    qinfo = apply_student_quantization(model, "nvfp4-4bit", fp4_tail_layers=1, quantize_trunk="paper_hybrid", quantize_vision=False)
    assert qinfo["quantized_vision_modules"] == 0
    assert qinfo["quantized_modules"] > 0
    assert isinstance(model.model.layers[0].self_attn.q_proj, QuantizedLinear)
    assert model.model.layers[0].self_attn.q_proj.mode == "mxfp8"
    assert model.model.layers[0].mlp.quant_mode == "nvfp4-4bit"
    assert model.model.layers[-1].mlp.quant_mode == "mxfp8"
    assert not isinstance(model.vision_tower.merger.linear_1, QuantizedLinear)

    # Round-trip checkpoint load
    sd = model.state_dict()
    model2 = _tiny_mm_model(mtp_weight=0.2, modality_router_sep=True)
    model2.load_state_dict(sd, strict=True)
    assert torch.equal(model.vision_tower.merger.linear_2.weight, model2.vision_tower.merger.linear_2.weight)


def test_mm_preset_loader_tiny_override_runs_without_oom() -> None:
    model = load_inkling2_mm("mm-r2-q38", "vit-base-12l", num_layers=2, num_experts=8, loop_passes=1, mtp_loss_weight=0.2)
    assert model.config.hidden_size == 1536
    assert model.vision_config.text_hidden_size == 1536
    assert len(model.model.layers) == 2


def test_r1_loop_q38_triadic_mm_and_mixed_fp4_fp8() -> None:
    cfg = NativeInkling2Config("r1-loop-q38")
    assert cfg.vocab_size == 248320 and cfg.unpadded_vocab_size == 248077
    assert cfg.eos_token_id == 248044 and cfg.image_token_id == 248056 and cfg.pad_token_id == 248044
    assert cfg.hidden_size == 1024 and cfg.moe_intermediate_size == 512
    assert cfg.num_hidden_layers == 12 and cfg.n_routed_experts == 32 and cfg.num_experts_per_tok == 4
    assert (cfg.loop_core_start, cfg.loop_core_end, cfg.loop_num_passes) == (3, 9, 3)

    model = load_inkling2_mm(
        "r1-loop-q38",
        "vit-base-12l",
        num_layers=4,
        num_experts=8,
        loop_passes=1,
        attn_variant="triadic",
        attn_scope="local",
        triadic_feature_dim=4,
        seed=13,
    )
    assert model.model.layers[0].self_attn.use_triadic is True
    assert model.model.layers[1].self_attn.use_triadic is True
    assert model.model.layers[2].self_attn.use_triadic is True
    assert model.model.layers[3].is_full is True
    assert not getattr(model.model.layers[3].self_attn, "use_triadic", False)

    buf = io.BytesIO()
    Image.new("RGB", (80, 80), (60, 120, 200)).save(buf, format="WEBP")
    px, grid_thw = preprocess_inkling2_images([buf.getvalue()])
    n_vis = int(grid_thw.prod(-1).sum().item())
    x = torch.randint(10, 1000, (2, 32), dtype=torch.long)
    x[0, 4 : 4 + n_vis] = cfg.image_token_id
    doc_id = torch.full((2, 32), 2, dtype=torch.int32)
    doc_id[:, 0] = 1
    doc_id[:, 16] = 3
    y = torch.randint(10, 1000, (2, 32), dtype=torch.long)
    out = model(input_ids=x, labels=y, pixel_values=px, image_grid_thw=grid_thw, doc_id=doc_id)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.vision_tower.embeddings.patch_embedding.weight.grad is not None
    assert torch.isfinite(model.vision_tower.embeddings.patch_embedding.weight.grad).all()
    sa0 = model.model.layers[0].self_attn
    for attr in ("triadic_q2", "triadic_k2", "triadic_decay", "triadic_beta"):
        g = getattr(sa0, attr).weight.grad
        assert g is not None and torch.isfinite(g).all()
    assert sa0.triadic_A_log.grad is not None and torch.isfinite(sa0.triadic_A_log.grad).all()
    assert sa0.triadic_dt_bias.grad is not None and torch.isfinite(sa0.triadic_dt_bias.grad).all()

    qinfo = apply_student_quantization(model, "nvfp4-4bit", fp4_tail_layers=2, quantize_trunk="moe_only")
    assert qinfo["quantized_moe_blocks"] == 4
    assert qinfo["tail_mxfp8_layers"] == [2, 3]
    assert model.model.layers[0].mlp.quant_mode == "nvfp4-4bit"
    assert model.model.layers[1].mlp.quant_mode == "nvfp4-4bit"
    assert model.model.layers[2].mlp.quant_mode == "mxfp8"
    assert model.model.layers[3].mlp.quant_mode == "mxfp8"
