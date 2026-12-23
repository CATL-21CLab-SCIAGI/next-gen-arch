from __future__ import annotations

import copy
import json
import os
import socket
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from PIL import Image
from verl.trainer.ppo.core_algos import compute_policy_loss_cispo
from verl.workers.config import ActorConfig

from archlab.architectures.inkling2 import (
    NativeInkling2Config,
    NativeInkling2ForConditionalGeneration,
)
from archlab.architectures.inkling2_decode import DecodeScheduleConfig, Inkling2DecodeEngine
from archlab.architectures.inkling2_vision import (
    NativeInkling2VisionConfig,
    init_inkling2_vision_weights,
    preprocess_inkling2_images,
)
from archlab.evaluation.inkling_capability_ladder import _run_batch_generation, summarize_records
from archlab.evaluation.inkling_verifiers import RUN_PYTHON_TOOL_SPEC, VerificationResult
from archlab.optimizers.headwise_muon import MasterAdamW
from archlab.training.inkling_posttrain import (
    _lpt_balance_active_groups_across_ranks,
    _partition_rollout_buckets,
    _run_batched_forward_hidden,
    _stratified_rank_assign_update,
    _stratified_rank_shard,
    chunked_lm_cross_entropy,
    chunked_token_log_probs,
    compute_cispo_group_advantages,
    compute_rl_rollout_reward,
    filter_sft_rows_by_categories,
    freeze_structural_routing_and_loops,
    freeze_text_backbone_parameters,
    freeze_unused_mtp_parameters,
    load_posttrain_optimizer_state,
    mask_offpolicy_thinking_tokens,
    materialize_sft_batch_images,
    pack_cispo_rollout_batches,
    pack_sft_examples,
    pad_rollout_to_bucket,
    resolve_prompt_efficiency_bonus,
    rollout_prompt_groups_batched,
    save_posttrain_checkpoint,
    splice_onpolicy_docmatix_answer,
    sync_dp_gradients_to_owners,
    zero_moe_router_gamma,
)


def _tiny_model(*, gradient_checkpointing: bool = False, seed: int = 21) -> NativeInkling2ForConditionalGeneration:
    vcfg = NativeInkling2VisionConfig(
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
        vocab_size=256,
        unpadded_vocab_size=240,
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
        loop_num_passes=3,
        loop_controller="cross_pass",
        loop_block_attn_res=True,
        loop_block_attn_res_blocks=2,
        modality_router_sep=True,
        gradient_checkpointing=gradient_checkpointing,
        eos_token_id=201,
        pad_token_id=199,
        image_token_id=200,
    )
    m = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(torch.float32)
    torch.manual_seed(seed)
    for n, p in m.model.named_parameters():
        if n.endswith((".gate.weight", ".proj", ".entry_qk", ".delta_query", "gate_up_proj", "down_proj")):
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
    init_inkling2_vision_weights(m.vision_tower, seed=seed)
    return m


def test_master_adamw_in_place_grad_cast_exact_parity() -> None:
    torch.manual_seed(42)
    m_buf = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(), torch.nn.Linear(32, 8))
    m_inp = copy.deepcopy(m_buf)

    opt_buf = MasterAdamW(m_buf, lr=1e-3, weight_decay=0.01, eps=1e-6, grad_clip=1.0, in_place_grad_cast=False)
    opt_inp = MasterAdamW(m_inp, lr=1e-3, weight_decay=0.01, eps=1e-6, grad_clip=1.0, in_place_grad_cast=True)
    assert len(opt_buf.grad_buffers) == len(opt_buf.masters)
    assert len(opt_inp.grad_buffers) == 0

    for step in range(4):
        opt_buf.zero_grad(set_to_none=True)
        opt_inp.zero_grad(set_to_none=True)
        x = torch.randn(4, 16) + 0.1 * step
        l1 = m_buf(x).pow(2).mean()
        l2 = m_inp(x).pow(2).mean()
        l1.backward()
        l2.backward()
        n1 = opt_buf.step()
        n2 = opt_inp.step()
        assert torch.allclose(n1, n2, atol=1e-6, rtol=1e-6)
        for m in opt_inp.masters:
            assert m.grad is None
        for p in m_inp.parameters():
            assert p.grad is None

    for p1, p2 in zip(m_buf.parameters(), m_inp.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="accumulate_fp32"):
        MasterAdamW(m_inp, accumulate_fp32=True, in_place_grad_cast=True)


def test_chunked_ce_and_logprob_grad_parity() -> None:
    torch.manual_seed(5)
    head_a = torch.nn.Linear(32, 64, bias=False)
    head_b = copy.deepcopy(head_a)
    hidden_a = torch.randn(2, 9, 32, requires_grad=True)
    hidden_b = hidden_a.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 50, (2, 9), dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 0, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0, 1, 0, 0]], dtype=torch.long)

    # Full unchunked CE & log-prob reference
    logits_full = head_a(hidden_a[:, :-1, :])[..., :50].float()
    logp_all = F.log_softmax(logits_full, dim=-1)
    ref_lp = logp_all.gather(-1, targets[:, 1:].unsqueeze(-1)).squeeze(-1) * mask[:, 1:].float()
    ref_ce = -(ref_lp.sum())
    ref_ce.backward()

    # Chunked CE (chunk_size=3)
    chk_ce, n_act = chunked_lm_cross_entropy(head_b, hidden_b, targets, mask, unpadded_vocab_size=50, chunk_size=3)
    assert n_act == int(mask[:, 1:].sum().item())
    assert torch.allclose(chk_ce, ref_ce, atol=1e-5, rtol=1e-5)
    chk_ce.backward()
    assert torch.allclose(head_a.weight.grad, head_b.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hidden_a.grad, hidden_b.grad, atol=1e-5, rtol=1e-5)

    # Chunked token log-prob parity
    head_b.zero_grad()
    hidden_c = hidden_a.detach().clone().requires_grad_(True)
    chk_lp = chunked_token_log_probs(head_b, hidden_c, targets, mask, unpadded_vocab_size=50, chunk_size=3)
    assert torch.allclose(chk_lp, ref_lp.detach(), atol=1e-5, rtol=1e-5)

    # Softcapped CE & token log-prob grad parity when raw logits exceed final_logit_softcapping=30.0
    hidden_sc_a = (hidden_a.detach() * 30.0).requires_grad_(True)
    hidden_sc_b = hidden_sc_a.detach().clone().requires_grad_(True)
    hidden_sc_c = hidden_sc_a.detach().clone().requires_grad_(True)
    head_a.zero_grad()
    head_b.zero_grad()
    raw_sc = head_a(hidden_sc_a[:, :-1, :])[..., :50].float()
    assert float(raw_sc.abs().max().item()) > 30.0
    capped_sc = 30.0 * torch.tanh(raw_sc / 30.0)
    ref_sc_lp = F.log_softmax(capped_sc, dim=-1).gather(-1, targets[:, 1:].unsqueeze(-1)).squeeze(-1) * mask[:, 1:].float()
    ref_sc_ce = -(ref_sc_lp.sum())
    ref_sc_ce.backward()

    chk_sc_ce, _ = chunked_lm_cross_entropy(
        head_b, hidden_sc_b, targets, mask, unpadded_vocab_size=50, chunk_size=3, logit_softcap=30.0
    )
    assert torch.allclose(chk_sc_ce, ref_sc_ce, atol=1e-5, rtol=1e-5)
    chk_sc_ce.backward()
    assert torch.allclose(head_a.weight.grad, head_b.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hidden_sc_a.grad, hidden_sc_b.grad, atol=1e-5, rtol=1e-5)

    chk_sc_lp = chunked_token_log_probs(
        head_b, hidden_sc_c, targets, mask, unpadded_vocab_size=50, chunk_size=3, logit_softcap=30.0
    )
    assert torch.allclose(chk_sc_lp, ref_sc_lp.detach(), atol=1e-5, rtol=1e-5)
    chk_sc_lp.sum().backward()
    ref_sc_lp.detach()  # verify autograd populated hidden_sc_c and head_b grads cleanly
    assert hidden_sc_c.grad is not None and torch.isfinite(hidden_sc_c.grad).all()


def test_packed_multimodal_sft_step_loss_decreases_and_resumes(tmp_path: Path) -> None:
    model = _tiny_model(gradient_checkpointing=True, seed=31)
    freeze_unused_mtp_parameters(model)
    zero_moe_router_gamma(model)
    model.train()

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    img_p = img_dir / "tiny.png"
    arr = np.full((80, 80, 3), 140, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(img_p)
    _, grid = preprocess_inkling2_images([Image.open(img_p)], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())

    ex_mm = {
        "input_ids": [1, 2] + [200] * n_vis + [10, 11, 12, 13, 201],
        "loss_mask": [0, 0] + [0] * n_vis + [0, 1, 1, 1, 1],
        "image_paths": ["images/tiny.png"],
    }
    ex_txt = {
        "input_ids": [5, 6, 7, 8, 9, 10, 11, 201],
        "loss_mask": [0, 0, 0, 1, 1, 1, 1, 1],
        "image_paths": [],
    }
    batches = pack_sft_examples(
        [ex_mm, ex_txt],
        dataset_root=tmp_path,
        max_seq_len=32,
        pad_id=199,
        dtype=torch.float32,
        shuffle_seed=None,
    )
    assert len(batches) == 1
    mb = batches[0]
    assert mb["n_docs"] == 2
    assert mb["doc_id"][0].tolist()[: len(ex_mm["input_ids"])] == [0] * len(ex_mm["input_ids"])
    assert mb["pixel_values"] is not None

    opt = MasterAdamW(model, lr=2e-3, weight_decay=0.0, eps=1e-6, grad_clip=1.0, in_place_grad_cast=True)
    bias_before = [p.detach().clone() for n, p in model.named_parameters() if "e_score_correction_bias" in n]

    losses: list[float] = []
    for step in range(4):
        h = model.forward_hidden(
            mb["input_ids"],
            pixel_values=mb["pixel_values"],
            image_grid_thw=mb["image_grid_thw"],
            position_ids=mb["position_ids"],
            doc_id=mb["doc_id"],
        )
        ce_sum, n_tok = chunked_lm_cross_entropy(
            model.lm_head, h, mb["input_ids"], mb["loss_mask"], unpadded_vocab_size=240, chunk_size=16
        )
        loss = ce_sum / max(1, n_tok)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
        if step == 1:
            save_posttrain_checkpoint(model, opt, tmp_path / "ckpt_2", parent_dir=None, step=2)

    assert losses[-1] < losses[0]
    # Verify frozen router correction biases didn't drift
    bias_after = [p.detach().clone() for n, p in model.named_parameters() if "e_score_correction_bias" in n]
    for b0, b1 in zip(bias_before, bias_after, strict=True):
        assert torch.equal(b0, b1)

    # Verify optimizer resume preserves exact step 3 loss
    model_res = _tiny_model(gradient_checkpointing=True, seed=99)
    from archlab.architectures.inkling2 import load_inkling2_checkpoint

    load_inkling2_checkpoint(model_res, tmp_path / "ckpt_2")
    opt_res = MasterAdamW(model_res, lr=2e-3, weight_decay=0.0, eps=1e-6, grad_clip=1.0, in_place_grad_cast=True)
    res_step = load_posttrain_optimizer_state(opt_res, tmp_path / "ckpt_2")
    assert res_step == 2
    model_res.train()
    h_r = model_res.forward_hidden(
        mb["input_ids"],
        pixel_values=mb["pixel_values"],
        image_grid_thw=mb["image_grid_thw"],
        position_ids=mb["position_ids"],
        doc_id=mb["doc_id"],
    )
    ce_r, n_r = chunked_lm_cross_entropy(
        model_res.lm_head, h_r, mb["input_ids"], mb["loss_mask"], unpadded_vocab_size=240, chunk_size=16
    )
    assert abs(float((ce_r / max(1, n_r)).item()) - losses[2]) < 1e-5


def test_cispo_advantage_shaping_tool_mask_and_bootstrap_ci(tmp_path: Path) -> None:
    # Flat all-pass / all-fail groups skip cleanly
    flat_fail = [{"score": 0.0, "gen_tokens": 50, "tool_turns": 0} for _ in range(4)]
    adv_f, act_f = compute_cispo_group_advantages(flat_fail)
    assert not act_f and all(a == 0.0 for a in adv_f)

    # Mixed group: shorter correct rollout gets mild bonus > longer correct rollout
    mixed = [
        {"score": 1.0, "gen_tokens": 40, "tool_turns": 0},
        {"score": 1.0, "gen_tokens": 120, "tool_turns": 1},
        {"score": 0.0, "gen_tokens": 30, "tool_turns": 0},
        {"score": 0.0, "gen_tokens": 100, "tool_turns": 1},
    ]
    adv_m, act_m = compute_cispo_group_advantages(mixed, efficiency_max_bonus=0.05)
    assert act_m
    assert adv_m[0] > adv_m[1] > 0.0
    assert adv_m[2] == pytest.approx(adv_m[3], abs=1e-6) and adv_m[2] < 0.0

    # Verify verl compute_policy_loss_cispo leaves tool-response masked tokens with 0 gradient
    actor_cfg = ActorConfig(
        strategy="fsdp2",
        rollout_n=4,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        global_batch_info={},
    )
    model = _tiny_model(gradient_checkpointing=False, seed=7)
    freeze_unused_mtp_parameters(model)
    opt = MasterAdamW(model, lr=1e-3, eps=1e-6, in_place_grad_cast=True)

    # Seq: prompt (0,0), turn1 assistant (1,1,1), tool output (0,0), turn2 assistant (1,1)
    ids = torch.tensor([[1, 2, 10, 11, 201, 50, 51, 20, 201], [1, 2, 12, 13, 201, 50, 51, 21, 201]], dtype=torch.long)
    resp_mask = torch.tensor([[0, 0, 1, 1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0, 0, 1, 1]], dtype=torch.float32)
    old_lp = torch.zeros((2, 8), dtype=torch.float32)
    h = model.forward_hidden(ids)
    new_lp = chunked_token_log_probs(model.lm_head, h, ids, resp_mask, unpadded_vocab_size=240, chunk_size=8)
    adv_2d = torch.tensor([[adv_m[0]] * 8, [adv_m[2]] * 8], dtype=torch.float32)
    pg_loss, metrics = compute_policy_loss_cispo(
        old_log_prob=old_lp,
        log_prob=new_lp,
        advantages=adv_2d,
        response_mask=resp_mask[:, 1:],
        loss_agg_mode="token-mean",
        config=actor_cfg,
    )
    pg_loss.backward()
    opt.step()
    assert np.isfinite(float(pg_loss.item()))
    assert "actor/pg_clipfrac" in metrics

    # Verify paired bootstrap CI summary in inkling_capability_ladder
    base_recs = [
        {
            "example_id": f"e{i}",
            "panel": "math500",
            "domain": "math",
            "score": 1.0 if i < 10 else 0.0,
            "gen_tokens": 100,
            "health": {"truncated": False, "parse_failed": False, "repetition_loop": False},
        }
        for i in range(40)
    ]
    base_p = tmp_path / "test_boot_base.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_recs) + "\n")
    cand_recs = copy.deepcopy(base_recs)
    for i in range(10, 28):
        cand_recs[i]["score"] = 1.0
    summ = summarize_records(cand_recs, baseline_per_item_path=base_p)
    ci = summ["paired_bootstrap_ci"]["math500"]
    assert ci["delta"] > 0.3 and ci["ci_low"] > 0.0 and ci["p_value_one_sided"] < 0.01


def _zero1_sync_worker(rank: int, world: int, port: int, x_chunks: list[torch.Tensor], ref_params: list[torch.Tensor]) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(123)
        mod = torch.nn.Sequential(torch.nn.Linear(12, 24), torch.nn.SiLU(), torch.nn.Linear(24, 6)).to(torch.bfloat16)
        opt = MasterAdamW(mod, lr=1e-3, weight_decay=0.01, eps=1e-6, zero1=True, in_place_grad_cast=True)
        for step in range(3):
            loss = mod((x_chunks[rank] + 0.05 * step).to(torch.bfloat16)).float().pow(2).mean()
            loss.backward()
            sync_dp_gradients_to_owners(opt, bucket_elems=128)  # exercise multi-bucket path + bfloat16 grad_dtype
            opt.step()
        for p, rp in zip(mod.parameters(), ref_params, strict=True):
            assert torch.allclose(p.detach().float(), rp.float(), atol=5e-3, rtol=5e-3)
    finally:
        dist.destroy_process_group()


def test_sync_dp_gradients_zero1_gloo_parity() -> None:
    torch.manual_seed(123)
    ref = torch.nn.Sequential(torch.nn.Linear(12, 24), torch.nn.SiLU(), torch.nn.Linear(24, 6)).to(torch.bfloat16)
    ref_opt = MasterAdamW(ref, lr=1e-3, weight_decay=0.01, eps=1e-6, in_place_grad_cast=False)
    x0 = torch.randn(4, 12)
    x1 = torch.randn(4, 12)
    for step in range(3):
        ref_opt.zero_grad(set_to_none=True)
        l_tot = 0.5 * (
            ref((x0 + 0.05 * step).to(torch.bfloat16)).float().pow(2).mean()
            + ref((x1 + 0.05 * step).to(torch.bfloat16)).float().pow(2).mean()
        )
        l_tot.backward()
        ref_opt.step()
    ref_params = [p.detach().clone() for p in ref.parameters()]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    mp.spawn(_zero1_sync_worker, args=(2, port, [x0, x1], ref_params), nprocs=2, join=True)


def test_rollout_prompt_groups_batched_and_skip_optim_save(tmp_path: Path) -> None:
    model = _tiny_model(gradient_checkpointing=False, seed=41)
    freeze_unused_mtp_parameters(model)
    model.eval()

    class _DummyTok:
        def decode(self, toks, skip_special_tokens=False):
            return r"<|message_model|><|content_text|>\boxed{42}<|end_message|><|content_model_end_sampling|>"

    sched = DecodeScheduleConfig(max_seq_len=32)
    single_eng = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch_eng = Inkling2DecodeEngine(model, batch_size=4, schedule=sched)
    prompts = [
        {"example_id": "p0", "panel": "m", "domain": "math", "verifier_type": "math", "prompt_input_ids": [1, 2, 3], "ground_truth": "42"},
        {"example_id": "p1", "panel": "m", "domain": "math", "verifier_type": "math", "prompt_input_ids": [4, 5, 6, 7], "ground_truth": "99"},
    ]
    grouped, _ = rollout_prompt_groups_batched(
        model,
        single_eng,
        batch_eng,
        _DummyTok(),
        prompts,
        rlvr_dir=tmp_path,
        group_size=2,
        max_seq_len=32,
        max_new_tokens=4,
        max_tool_turns=0,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
    )
    assert len(grouped) == 2 and all(len(g) == 2 for g in grouped)
    assert grouped[0][0]["score"] == 1.0 and grouped[1][0]["score"] == 0.0

    opt = MasterAdamW(model, lr=1e-3, eps=1e-6, in_place_grad_cast=True)
    ckpt_dir = tmp_path / "hf_only_ckpt"
    save_posttrain_checkpoint(model, opt, ckpt_dir, parent_dir=None, step=160, save_optimizer=False)
    assert (ckpt_dir / "model.safetensors.index.json").is_file()
    assert not (ckpt_dir / "optimizer_state").exists()


def test_lazy_sft_image_materialization_parity(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    img_p = img_dir / "rgba_sample.png"
    arr = np.full((80, 120, 4), 160, dtype=np.uint8)
    arr[:, :, 3] = 128
    Image.fromarray(arr, mode="RGBA").save(img_p)
    _, grid = preprocess_inkling2_images([Image.open(img_p)], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())

    examples = [
        {"input_ids": [1, 2] + [200] * n_vis + [10, 11, 201], "loss_mask": [0, 0] + [0] * n_vis + [1, 1, 1], "image_paths": ["images/rgba_sample.png"]},
        {"input_ids": [5, 6, 7, 8, 201], "loss_mask": [0, 0, 1, 1, 1], "image_paths": []},
    ]
    eager = pack_sft_examples(examples, dataset_root=tmp_path, max_seq_len=32, pad_id=199, dtype=torch.float32, lazy_images=False)
    lazy = pack_sft_examples(examples, dataset_root=tmp_path, max_seq_len=32, pad_id=199, dtype=torch.float32, lazy_images=True)
    assert len(eager) == len(lazy) == 1
    assert lazy[0]["pixel_values"] is None and lazy[0]["image_paths"] == ["images/rgba_sample.png"]
    pv_mat, grid_mat = materialize_sft_batch_images(lazy[0], dataset_root=tmp_path, dtype=torch.float32)
    assert pv_mat is not None and grid_mat is not None
    assert torch.equal(pv_mat, eager[0]["pixel_values"])
    assert torch.equal(grid_mat, eager[0]["image_grid_thw"])
    assert materialize_sft_batch_images({"pixel_values": None, "image_paths": []}, dataset_root=tmp_path, dtype=torch.float32) == (None, None)


def test_pad_rollout_to_bucket_cispo_grad_parity() -> None:
    base_model = _tiny_model(gradient_checkpointing=False, seed=17)
    freeze_unused_mtp_parameters(base_model)

    def _loss_and_grads(use_pad: bool) -> tuple[float, float, dict[str, torch.Tensor]]:
        model = copy.deepcopy(base_model)
        actor_cfg = ActorConfig(
            strategy="fsdp2",
            rollout_n=2,
            ppo_micro_batch_size_per_gpu=1,
            clip_ratio=0.2,
            clip_ratio_low=0.2,
            clip_ratio_high=0.28,
            global_batch_info={},
        )
        seqs = [
            ([1, 2, 10, 11, 12, 13, 14, 15, 201], [0, 0, 1, 1, 1, 1, 1, 1, 1], 0.8),
            ([3, 4, 20, 21, 22, 50, 51, 23, 24, 201], [0, 0, 1, 1, 1, 0, 0, 1, 1, 1], -0.8),
        ]
        tot_tok = sum(sum(m[1:]) for _, m, _ in seqs)
        pg_sum = 0.0
        kl_sum = 0.0
        for ids, msk, adv in seqs:
            if use_pad:
                ids, msk = pad_rollout_to_bucket(ids, msk, pad_id=199, buckets=(16, 32))
                assert len(ids) == 16 and len(msk) == 16
            ids_t = torch.tensor([ids], dtype=torch.long)
            msk_t = torch.tensor([msk], dtype=torch.float32)
            with torch.no_grad():
                h_old = model.forward_hidden(ids_t)
                old_lp = chunked_token_log_probs(model.lm_head, h_old, ids_t, msk_t, unpadded_vocab_size=240, chunk_size=8)
            h_new = model.forward_hidden(ids_t)
            new_lp = chunked_token_log_probs(model.lm_head, h_new, ids_t, msk_t, unpadded_vocab_size=240, chunk_size=8)
            adv_2d = torch.full_like(msk_t[:, 1:], adv)
            pg_loss, metrics = compute_policy_loss_cispo(
                old_log_prob=old_lp,
                log_prob=new_lp,
                advantages=adv_2d,
                response_mask=msk_t[:, 1:],
                loss_agg_mode="token-mean",
                config=actor_cfg,
            )
            (pg_loss * (float(sum(msk[1:])) / float(tot_tok))).backward()
            pg_sum += float(pg_loss.detach().item())
            kl_sum += float(metrics["actor/ppo_kl"])
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return pg_sum, kl_sum, grads

    padded_default, _ = pad_rollout_to_bucket([1, 2, 3], [0, 1, 1], pad_id=199)
    assert len(padded_default) == 512

    loss_u, kl_u, grads_u = _loss_and_grads(False)
    loss_p, kl_p, grads_p = _loss_and_grads(True)
    assert loss_u == pytest.approx(loss_p, abs=1e-5)
    assert kl_u == pytest.approx(kl_p, abs=1e-5)
    assert grads_u.keys() == grads_p.keys()
    for n in grads_u:
        assert torch.allclose(grads_u[n], grads_p[n], atol=1e-5, rtol=1e-5), f"grad mismatch on {n}"


def test_batched_multiturn_tool_continuation_and_eval_resume(tmp_path: Path) -> None:
    model = _tiny_model(gradient_checkpointing=False, seed=43)
    freeze_unused_mtp_parameters(model)
    model.eval()

    class _ToolAwareTok:
        def __init__(self) -> None:
            self.encoded_texts: list[str] = []
            self.decode_calls = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.encoded_texts.append(text)
            return [81, 82]

        def decode(self, toks, skip_special_tokens: bool = False) -> str:
            self.decode_calls += 1
            if 81 in toks and 82 in toks:
                return r"<|message_model|><|content_text|>\boxed{42}<|end_message|><|content_model_end_sampling|>"
            if self.decode_calls <= 2:
                return '<|message_model|>run_python<|content_invoke_tool_json|>{"code":"print(6 * 7)"}<|end_message|><|content_model_end_sampling|>'
            return r"<|message_model|><|content_text|>\boxed{42}<|end_message|><|content_model_end_sampling|>"

    tok = _ToolAwareTok()
    sched = DecodeScheduleConfig(max_seq_len=64)
    single_eng = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch_eng = Inkling2DecodeEngine(model, batch_size=4, schedule=sched)
    prompts = [
        {"example_id": "tool_p", "panel": "math_tir", "domain": "math", "verifier_type": "math", "prompt_input_ids": [1, 2, 3], "tools": [RUN_PYTHON_TOOL_SPEC], "ground_truth": "42"},
        {"example_id": "dir_p", "panel": "math500", "domain": "math", "verifier_type": "math", "prompt_input_ids": [4, 5, 6, 7], "tools": [], "ground_truth": "99"},
    ]
    grouped, _ = rollout_prompt_groups_batched(
        model,
        single_eng,
        batch_eng,
        tok,
        prompts,
        rlvr_dir=tmp_path,
        group_size=2,
        max_seq_len=64,
        max_new_tokens=3,
        max_tool_turns=1,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
    )
    assert any("42" in txt for txt in tok.encoded_texts)
    assert grouped[0][0]["tool_turns"] == 1 and grouped[0][0]["score"] == 1.0
    ids0 = grouped[0][0]["input_ids"]
    msk0 = grouped[0][0]["response_mask"]
    idx81 = ids0.index(81)
    assert idx81 > 3 and msk0[3:idx81] == [1] * (idx81 - 3)
    assert msk0[idx81 : idx81 + 2] == [0, 0]
    assert len(msk0) > idx81 + 2 and msk0[idx81 + 2] == 1
    assert grouped[1][0]["tool_turns"] == 0 and grouped[1][0]["score"] == 0.0

    # Verify _run_batch_generation incremental rank shard persistence and crash-resume
    shard_p = tmp_path / "per_item.rank0.jsonl"
    eval_items = [
        {"example_id": "ea", "panel": "math500", "domain": "math", "verifier_type": "math", "prompt_input_ids": [1, 2, 3], "ground_truth": "42"},
        {"example_id": "eb", "panel": "math500", "domain": "math", "verifier_type": "math", "prompt_input_ids": [4, 5, 6], "ground_truth": "99"},
        {"example_id": "ec", "panel": "math500", "domain": "math", "verifier_type": "math", "prompt_input_ids": [7, 8, 9], "ground_truth": "42"},
    ]
    recs_part = _run_batch_generation(
        model, tok, eval_items[:2], batch_size=4, max_seq_len=32, max_new_tokens=3, max_tool_turns=0,
        device=torch.device("cpu"), rank_shard_path=shard_p, rank=0,
    )
    assert len(recs_part) == 2 and len(shard_p.read_text().splitlines()) == 2
    prev_decodes = tok.decode_calls
    recs_full = _run_batch_generation(
        model, tok, eval_items, batch_size=4, max_seq_len=32, max_new_tokens=3, max_tool_turns=0,
        device=torch.device("cpu"), rank_shard_path=shard_p, rank=0,
    )
    assert [r["example_id"] for r in recs_full] == ["ea", "eb", "ec"]
    assert tok.decode_calls == prev_decodes + 1
    assert recs_full[0]["score"] == 1.0 and recs_full[1]["score"] == 0.0 and recs_full[2]["score"] == 1.0


def test_freeze_structural_loops_and_mask_offpolicy_thinking() -> None:
    vcfg = NativeInkling2VisionConfig(
        "vit-mini-23l",
        hidden_size=48,
        intermediate_size=96,
        projection_hidden_dim=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        text_hidden_size=64,
    )
    cfg = NativeInkling2Config(
        vocab_size=256,
        unpadded_vocab_size=240,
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
        loop_core_start=1,
        loop_core_end=3,
        loop_num_passes=3,
        loop_gate_rank=16,
        loop_controller="cross_pass",
        loop_block_attn_res=True,
        loop_block_attn_res_blocks=2,
        modality_router_sep=True,
        eos_token_id=201,
        pad_token_id=199,
        image_token_id=200,
    )
    model = NativeInkling2ForConditionalGeneration(cfg, vcfg).to(torch.float32)
    n_frozen = freeze_structural_routing_and_loops(model)
    assert n_frozen > 0

    for name, p in model.named_parameters():
        if ("loop_layers." in name) or (".mlp.gate." in name) or ("_input.query" in name):
            assert not p.requires_grad, f"expected frozen structural param: {name}"
        elif (
            name.startswith("vision_tower.")
            or any(k in name for k in ("self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.", "self_attn.o_proj.", "mlp.gate_up_proj", "mlp.down_proj", "lm_head.weight"))
        ):
            assert p.requires_grad, f"expected trainable param: {name}"

    think_turn_ids = [10, 200001, 200008, 55, 56, 200010, 200001, 200004, 77, 78, 200010, 200006]
    think_turn_mask = [0] + [1] * (len(think_turn_ids) - 1)
    assert mask_offpolicy_thinking_tokens(think_turn_ids, think_turn_mask) == [
        0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1
    ]

    vqa_turn_ids = [10, 200001, 200004, 88, 89, 200010, 200006]
    vqa_turn_mask = [0] + [1] * (len(vqa_turn_ids) - 1)
    assert mask_offpolicy_thinking_tokens(vqa_turn_ids, vqa_turn_mask) == [
        0, 1, 1, 1, 1, 1, 1
    ]


def test_freeze_text_backbone_updates_only_vision_tower(tmp_path: Path) -> None:
    model = _tiny_model(gradient_checkpointing=True, seed=37)
    freeze_unused_mtp_parameters(model)
    zero_moe_router_gamma(model)
    n_frozen = freeze_text_backbone_parameters(model)
    assert n_frozen > 0
    for name, param in model.named_parameters():
        if name.startswith("vision_tower."):
            assert param.requires_grad, f"expected trainable vision parameter: {name}"
        else:
            assert not param.requires_grad, f"expected frozen text/head parameter: {name}"

    text_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("vision_tower.")
    }
    vis_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("vision_tower.")
    }

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_p = img_dir / "tiny_vit.png"
    arr = np.full((80, 80, 3), 120, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(img_p)
    _, grid = preprocess_inkling2_images([Image.open(img_p)], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())
    ex_mm = {
        "input_ids": [1, 2] + [200] * n_vis + [10, 11, 12, 13, 201],
        "loss_mask": [0, 0] + [0] * n_vis + [0, 1, 1, 1, 1],
        "image_paths": ["images/tiny_vit.png"],
    }
    batches = pack_sft_examples(
        [ex_mm],
        dataset_root=tmp_path,
        max_seq_len=32,
        pad_id=199,
        dtype=torch.float32,
        shuffle_seed=None,
    )
    mb = batches[0]
    model.train()
    opt = MasterAdamW(model, lr=2e-3, weight_decay=0.05, vit_lr_mult=1.0, in_place_grad_cast=True)
    hidden = model.forward_hidden(
        mb["input_ids"],
        pixel_values=mb["pixel_values"],
        image_grid_thw=mb["image_grid_thw"],
        position_ids=mb["position_ids"],
        doc_id=mb["doc_id"],
    )
    ce_sum, n_tok = chunked_lm_cross_entropy(
        model.lm_head,
        hidden,
        mb["input_ids"],
        mb["loss_mask"],
        unpadded_vocab_size=240,
        chunk_size=16,
        logit_softcap=30.0,
    )
    (ce_sum / max(1, n_tok)).backward()
    opt.step()

    for name, param in model.named_parameters():
        if not name.startswith("vision_tower."):
            assert torch.equal(param, text_before[name]), f"frozen param drifted: {name}"
    assert any(
        not torch.equal(param, vis_before[name])
        for name, param in model.named_parameters()
        if name.startswith("vision_tower.")
    )


def test_graded_rl_rollout_reward_and_cispo_advantages() -> None:
    doc_item = {"verifier_type": "docmatix_qa"}
    f1s = [0.10, 0.35, 0.70, 0.20]
    doc_rollouts = []
    for f1 in f1s:
        vr = VerificationResult(0.0, False, "docmatix_mismatch", {"em": 0.0, "f1": f1})
        rew = compute_rl_rollout_reward(doc_item, vr, {"truncated": False})
        doc_rollouts.append({"score": 0.0, "reward": rew, "gen_tokens": 50, "tool_turns": 0, "repetition_loop": False})
    adv_doc, act_doc = compute_cispo_group_advantages(doc_rollouts)
    assert act_doc
    assert adv_doc[2] > adv_doc[1] > adv_doc[3] > adv_doc[0]

    # Truncated docmatix partial F1 earns 0.0; tiny F1 noise below spread threshold skips
    vr_hi = VerificationResult(0.0, False, "docmatix_mismatch", {"em": 0.0, "f1": 0.75})
    assert compute_rl_rollout_reward(doc_item, vr_hi, {"truncated": True}) == 0.0
    tiny_noise = [
        {
            "score": 0.0,
            "reward": compute_rl_rollout_reward(doc_item, VerificationResult(0.0, False, "docmatix_mismatch", {"f1": f}), {"truncated": False}),
            "gen_tokens": 50,
            "tool_turns": 0,
            "repetition_loop": False,
        }
        for f in (0.10, 0.11, 0.10, 0.12)
    ]
    adv_tiny, act_tiny = compute_cispo_group_advantages(tiny_noise)
    assert not act_tiny and all(a == 0.0 for a in adv_tiny)

    arc_item = {"verifier_type": "visual_arc_grid"}
    r_val = compute_rl_rollout_reward(arc_item, VerificationResult(0.0, False, "grid_value_mismatch", {"cell_accuracy": 0.80}), {"truncated": False})
    r_shape = compute_rl_rollout_reward(arc_item, VerificationResult(0.0, False, "grid_shape_mismatch", {"cell_accuracy": 0.0}), {"truncated": False})
    r_parse = compute_rl_rollout_reward(arc_item, VerificationResult(0.0, False, "grid_parse_failed", {"cell_accuracy": 0.0}), {"truncated": False})
    assert r_val == pytest.approx(0.44, abs=1e-4)
    assert r_shape == pytest.approx(0.05, abs=1e-6)
    assert r_parse == 0.0
    assert r_val > r_shape > r_parse


def test_filter_sft_rows_by_categories_and_freeze_vision_tower(tmp_path: Path) -> None:
    rows = [
        {"id": 1, "category": "docmatix_vqa"},
        {"id": 2, "category": "tool_use"},
        {"id": 3, "category": "chart_visual_math"},
        {"id": 4, "category": "math_reasoning"},
        {"id": 5, "category": "docmatix_vqa"},
    ]
    filtered = filter_sft_rows_by_categories(rows, "docmatix_vqa, chart_visual_math , ")
    assert [r["id"] for r in filtered] == [1, 3, 5]
    assert [r["id"] for r in filter_sft_rows_by_categories(rows, None)] == [1, 2, 3, 4, 5]
    assert [r["id"] for r in filter_sft_rows_by_categories(rows, " , ")] == [1, 2, 3, 4, 5]

    model = _tiny_model(gradient_checkpointing=True, seed=41)
    freeze_unused_mtp_parameters(model)
    zero_moe_router_gamma(model)
    freeze_structural_routing_and_loops(model)
    model.vision_tower.requires_grad_(False)

    frozen_prefixes = ("vision_tower.",)
    vis_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith(frozen_prefixes) or ".loop_layers." in name
    }
    assert vis_before
    for name in vis_before:
        assert not dict(model.named_parameters())[name].requires_grad, f"expected frozen parameter: {name}"

    trainable_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    assert trainable_before

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_p = img_dir / "tiny_polish.png"
    arr = np.full((80, 80, 3), 95, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(img_p)
    _, grid = preprocess_inkling2_images([Image.open(img_p)], cell_size=40, pad_mode="inkling2")
    n_vis = int(grid[0].prod().item())
    ex_mm = {
        "input_ids": [1, 2] + [200] * n_vis + [10, 11, 12, 13, 201],
        "loss_mask": [0, 0] + [0] * n_vis + [0, 1, 1, 1, 1],
        "image_paths": ["images/tiny_polish.png"],
    }
    batches = pack_sft_examples(
        [ex_mm],
        dataset_root=tmp_path,
        max_seq_len=32,
        pad_id=199,
        dtype=torch.float32,
        shuffle_seed=None,
    )
    mb = batches[0]
    model.train()
    opt = MasterAdamW(model, lr=2e-3, weight_decay=0.05, vit_lr_mult=0.0, in_place_grad_cast=True)
    hidden = model.forward_hidden(
        mb["input_ids"],
        pixel_values=mb["pixel_values"],
        image_grid_thw=mb["image_grid_thw"],
        position_ids=mb["position_ids"],
        doc_id=mb["doc_id"],
    )
    ce_sum, n_tok = chunked_lm_cross_entropy(
        model.lm_head,
        hidden,
        mb["input_ids"],
        mb["loss_mask"],
        unpadded_vocab_size=240,
        chunk_size=16,
        logit_softcap=30.0,
    )
    (ce_sum / max(1, n_tok)).backward()
    opt.step()

    params_after = dict(model.named_parameters())
    for name, before in vis_before.items():
        assert torch.equal(params_after[name], before), f"frozen parameter drifted: {name}"
    assert any(not torch.equal(params_after[name], before) for name, before in trainable_before.items())


def test_splice_onpolicy_docmatix_answer_masks_thinking_and_control_tokens() -> None:
    prompt = [10, 11, 12, 200010]
    thinking = [200001, 200008, 21, 22, 23, 24, 25, 26, 200010]
    answer_prefix = [200001, 200004]
    old_tail = [31, 32, 200010, 200006]
    rollout = prompt + thinking + answer_prefix + old_tail
    gold_tail = [41, 42, 43, 200010, 200006]

    spliced = splice_onpolicy_docmatix_answer(len(prompt), rollout, gold_tail, max_seq_len=64)
    assert spliced is not None
    full_ids, loss_mask = spliced
    expected_prefix = prompt + thinking + answer_prefix
    assert full_ids == expected_prefix + gold_tail
    assert loss_mask == [0] * len(expected_prefix) + [1] * len(gold_tail)
    # Zero loss on <|message_model|> and <|content_text|> immediately before target tail
    assert full_ids[len(expected_prefix) - 2 : len(expected_prefix)] == [200001, 200004]
    assert loss_mask[len(expected_prefix) - 1] == 0

    # Reject unclosed thinking (missing end_msg before text header)
    unclosed = prompt + [200001, 200008, 21, 22, 23, 24, 25, 26, 31]
    assert splice_onpolicy_docmatix_answer(len(prompt), unclosed, gold_tail) is None

    # Reject tool-calling rollouts
    with_tool = prompt + [200001, 200008, 21, 22, 23, 24, 25, 26, 200010, 200001, 200049, 55, 200010, 200001, 200004, 31, 200010, 200006]
    assert splice_onpolicy_docmatix_answer(len(prompt), with_tool, gold_tail) is None

    # Reject too-short thinking (< 6 tokens offset)
    short_think = prompt + [200001, 200008, 21, 22, 23, 200010, 200001, 200004, 31, 200010, 200006]
    assert splice_onpolicy_docmatix_answer(len(prompt), short_think, gold_tail) is None

    # Reject exceeding max_seq_len
    assert splice_onpolicy_docmatix_answer(len(prompt), rollout, gold_tail, max_seq_len=len(expected_prefix) + len(gold_tail) - 1) is None


def test_truncation_first_zero_reward_docmatix_v2_and_8192_buckets() -> None:
    vr_pass = VerificationResult(1.0, True, "exact_match", {"f1": 1.0})
    vr_partial = VerificationResult(0.0, False, "f1_0.600", {"f1": 0.6})
    assert compute_rl_rollout_reward({"verifier_type": "math"}, vr_pass, {"truncated": True}) == 0.0
    assert compute_rl_rollout_reward({"verifier_type": "docmatix_qa"}, vr_pass, {"truncated": True}) == 0.0
    assert compute_rl_rollout_reward({"verifier_type": "docmatix_qa"}, vr_pass, {"truncated": False}) == 1.0
    assert compute_rl_rollout_reward({"verifier_type": "docmatix_qa"}, vr_partial, {"truncated": False}) == pytest.approx(0.33, abs=1e-4)

    p4500, m4500 = pad_rollout_to_bucket([1] * 4500, [1] * 4500, pad_id=199)
    assert len(p4500) == 6144 and m4500[:4500] == [1] * 4500 and m4500[4500:] == [0] * (6144 - 4500)
    p6500, m6500 = pad_rollout_to_bucket([1] * 6500, [1] * 6500, pad_id=199)
    assert len(p6500) == 8192 and len(m6500) == 8192


def test_workplace_env_rollout_multi_turn_masking(tmp_path: Path) -> None:
    model = _tiny_model(gradient_checkpointing=False, seed=77)
    freeze_unused_mtp_parameters(model)
    model.eval()

    gt = [{"name": "analytics_create_plot", "arguments": '{"time_min": "2023-11-23", "time_max": "2023-11-30", "value_to_plot": "total_visits", "plot_type": "line"}'}]

    class _WorkplaceTok:
        def __init__(self) -> None:
            self.encoded_texts: list[str] = []
            self.decode_calls = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.encoded_texts.append(text)
            if "analytics_create_plot" in text or "line" in text:
                return [247, 248]
            return [245, 246]

        def decode(self, toks, skip_special_tokens: bool = False) -> str:
            self.decode_calls += 1
            if 245 in toks and 247 in toks:
                return (
                    '<|message_model|>company_directory_find_email_address<|content_invoke_tool_json|>{"name":"Amy"}<|end_message|><|content_model_end_sampling|>'
                    '<|message_tool|>{"ok":true}<|end_message|>'
                    '<|message_model|>analytics_create_plot<|content_invoke_tool_json|>{"time_min":"2023-11-23","time_max":"2023-11-30","value_to_plot":"total_visits","plot_type":"line"}<|end_message|><|content_model_end_sampling|>'
                    '<|message_tool|>{"ok":true}<|end_message|>'
                    '<|message_model|><|content_text|>Created the plot.<|end_message|><|content_model_end_sampling|>'
                )
            if self.decode_calls == 1:
                return '<|message_model|>company_directory_find_email_address<|content_invoke_tool_json|>{"name":"Amy"}<|end_message|><|content_model_end_sampling|>'
            if self.decode_calls == 2:
                return '<|message_model|>analytics_create_plot<|content_invoke_tool_json|>{"time_min":"2023-11-23","time_max":"2023-11-30","value_to_plot":"total_visits","plot_type":"line"}<|end_message|><|content_model_end_sampling|>'
            return '<|message_model|><|content_text|>Created the plot.<|end_message|><|content_model_end_sampling|>'

    tok = _WorkplaceTok()
    sched = DecodeScheduleConfig(max_seq_len=96)
    single_eng = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch_eng = Inkling2DecodeEngine(model, batch_size=2, schedule=sched)
    prompts = [
        {
            "example_id": "wp_rl_0",
            "panel": "workplace_27tool_eval",
            "domain": "tool_use",
            "verifier_type": "workplace_env",
            "prompt_input_ids": [1, 2, 3, 4],
            "tools": None,
            "ground_truth": gt,
        }
    ]
    grouped, _ = rollout_prompt_groups_batched(
        model,
        single_eng,
        batch_eng,
        tok,
        prompts,
        rlvr_dir=tmp_path,
        group_size=1,
        max_seq_len=96,
        max_new_tokens=3,
        max_tool_turns=1,
        workplace_max_tool_turns=3,
        workplace_turn_max_new_tokens=4,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
    )
    roll = grouped[0][0]
    assert roll["tool_turns"] == 2
    assert roll["score"] == 1.0 and roll["reward"] == 1.0
    ids = roll["input_ids"]
    msk = roll["response_mask"]
    idx91 = ids.index(245)
    idx93 = ids.index(247)
    assert msk[:4] == [0, 0, 0, 0]
    assert msk[4:idx91] == [1] * (idx91 - 4)
    assert msk[idx91 : idx91 + 2] == [0, 0]
    assert msk[idx91 + 2 : idx93] == [1] * (idx93 - (idx91 + 2))
    assert msk[idx93 : idx93 + 2] == [0, 0]
    assert len(msk) > idx93 + 2 and msk[idx93 + 2] == 1


def test_stratified_rank_shard_balances_verifiers() -> None:
    from collections import Counter

    period6 = ["math", "docmatix_qa", "function_call", "math_tir", "visual_arc_grid", "workplace_env"]
    candidates = [
        {"example_id": f"e_{i}", "verifier_type": period6[i % 6], "prompt_input_ids": [1] * (10 + (i % 7))}
        for i in range(1200)
    ]
    shards = [_stratified_rank_shard(candidates, r, 4) for r in range(4)]
    union_ids = [c["example_id"] for sh in shards for c in sh]
    assert len(union_ids) == 1200 and len(set(union_ids)) == 1200
    for r, sh in enumerate(shards):
        assert len(sh) == 300, f"rank {r} got {len(sh)} != 300"
        lens = [len(c["prompt_input_ids"]) for c in sh]
        assert lens == sorted(lens)
        vt_counts = Counter(c["verifier_type"] for c in sh)
        for vt in period6:
            assert vt_counts[vt] == 50, f"rank {r} verifier {vt}: {vt_counts[vt]} != 50"


def test_wave4_dense_rewards_and_four_bucket_rollout_partition() -> None:
    from archlab.evaluation.inkling_verifiers import verify_function_call

    # 1. verify_function_call reports arg_match_ratio without changing pass/score/reason.
    vr_partial_args = verify_function_call(
        [{"name": "search_files", "arguments": {"query": "tax", "limit": 10}, "valid_json": True}],
        [{"function": {"name": "search_files", "arguments": json.dumps({"query": "tax", "limit": 5})}}],
    )
    assert not vr_partial_args.passed and vr_partial_args.score == 0.0 and vr_partial_args.reason == "tool_args_mismatch"
    assert vr_partial_args.details["arg_match_ratio"] == pytest.approx(0.5, abs=1e-4)

    vr_extra_arg = verify_function_call(
        [{"name": "search_files", "arguments": {"query": "tax", "limit": 5, "extra": True}, "valid_json": True}],
        [{"function": {"name": "search_files", "arguments": json.dumps({"query": "tax", "limit": 5})}}],
    )
    assert vr_extra_arg.details["arg_match_ratio"] == pytest.approx(2 / 3, abs=1e-4)

    # 2. Function-call dense reward ordering + truncation-first zero.
    fc_item = {"verifier_type": "function_call"}
    r_fc_args = compute_rl_rollout_reward(fc_item, vr_partial_args, {"truncated": False})
    r_fc_name = compute_rl_rollout_reward(fc_item, VerificationResult(0.0, False, "tool_name_mismatch", {}), {"truncated": False})
    r_fc_cnt = compute_rl_rollout_reward(fc_item, VerificationResult(0.0, False, "tool_call_count_mismatch", {}), {"truncated": False})
    r_fc_trunc = compute_rl_rollout_reward(fc_item, vr_partial_args, {"truncated": True})
    assert r_fc_args == pytest.approx(0.425, abs=1e-4)
    assert r_fc_name == pytest.approx(0.12, abs=1e-6)
    assert r_fc_cnt == 0.0
    assert r_fc_trunc == 0.0
    assert 1.0 > r_fc_args > r_fc_name > r_fc_cnt

    # 3. Docmatix v2 key_recall + numeric_ok/length_ok penalties + v1 backward compatibility.
    doc_item = {"verifier_type": "docmatix_qa"}
    r_doc_v2 = compute_rl_rollout_reward(
        doc_item,
        VerificationResult(0.0, False, "docmatix_mismatch", {"f1": 0.2, "key_recall": 0.6, "numeric_ok": True, "length_ok": True}),
        {"truncated": False},
    )
    r_doc_num_bad = compute_rl_rollout_reward(
        doc_item,
        VerificationResult(0.0, False, "docmatix_mismatch", {"f1": 0.2, "key_recall": 0.6, "numeric_ok": False, "length_ok": True}),
        {"truncated": False},
    )
    r_doc_len_bad = compute_rl_rollout_reward(
        doc_item,
        VerificationResult(0.0, False, "docmatix_mismatch", {"f1": 0.1, "key_recall": 0.6, "numeric_ok": True, "length_ok": False}),
        {"truncated": False},
    )
    r_doc_v1 = compute_rl_rollout_reward(
        doc_item,
        VerificationResult(0.0, False, "docmatix_mismatch", {"f1": 0.5}),
        {"truncated": False},
    )
    assert r_doc_v2 == pytest.approx(0.33, abs=1e-4)
    assert r_doc_num_bad == pytest.approx(0.55 * 0.36, abs=1e-4)
    assert r_doc_len_bad == pytest.approx(0.55 * 0.24, abs=1e-4)
    assert r_doc_v1 == pytest.approx(0.275, abs=1e-4)
    assert r_doc_v2 > r_doc_num_bad > r_doc_len_bad

    # 4. Four-bucket rollout partitioning + default-0 backward compatibility.
    items = [
        {"example_id": "d", "verifier_type": "docmatix_qa", "prompt_input_ids": [1] * 400},
        {"example_id": "f", "verifier_type": "function_call", "prompt_input_ids": [1] * 1200},
        {"example_id": "l", "verifier_type": "formal_lean", "prompt_input_ids": [1] * 500},
        {"example_id": "t", "verifier_type": "math_tir", "prompt_input_ids": [1] * 200},
        {"example_id": "c", "verifier_type": "chart_visual_math", "prompt_input_ids": [1] * 450},
        {"example_id": "m", "verifier_type": "math", "prompt_input_ids": [1] * 250},
        {"example_id": "a", "verifier_type": "visual_arc_grid", "prompt_input_ids": [1] * 504},
        {"example_id": "w", "verifier_type": "workplace_env", "prompt_input_ids": [1] * 5500},
        {"example_id": "flong", "verifier_type": "function_call", "prompt_input_ids": [1] * 3500},
    ]
    b4 = _partition_rollout_buckets(
        items,
        prompt_of=lambda x: x,
        group_size=8,
        rollout_batch_size=256,
        max_seq_len=8192,
        max_new_tokens=2560,
        workplace_turn_max_new_tokens=1280,
        concise_max_new_tokens=1536,
        deep_max_new_tokens=5120,
    )
    assert [b["kind"] for b in b4] == ["concise", "short", "deep", "long"]
    b_map = {b["kind"]: b for b in b4}
    assert {x["example_id"] for x in b_map["concise"]["entries"]} == {"d", "f"}
    assert b_map["concise"]["max_new_tokens"] == 1536
    assert {x["example_id"] for x in b_map["short"]["entries"]} == {"l", "t", "c"}
    assert b_map["short"]["max_new_tokens"] == 2560
    assert {x["example_id"] for x in b_map["deep"]["entries"]} == {"m", "a"}
    assert b_map["deep"]["max_new_tokens"] == 5120
    assert b_map["deep"]["prompts_per_wave"] == 16  # 128 // 8
    assert {x["example_id"] for x in b_map["long"]["entries"]} == {"w", "flong"}
    assert b_map["long"]["max_new_tokens"] == 1280
    assert b_map["long"]["prompts_per_wave"] == 8  # 64 // 8

    b2 = _partition_rollout_buckets(
        items,
        prompt_of=lambda x: x,
        group_size=8,
        rollout_batch_size=256,
        max_seq_len=8192,
        max_new_tokens=2560,
        workplace_turn_max_new_tokens=1280,
    )
    assert [b["kind"] for b in b2] == ["short", "long"]


def test_stratified_rank_assign_update_balances_buckets_and_preserves_set() -> None:
    from collections import Counter

    batch_prompts = (
        [{"example_id": f"wp_{i}", "verifier_type": "workplace_env", "prompt_input_ids": [1] * (4200 + i)} for i in range(4)]
        + [{"example_id": f"deep_{i}", "verifier_type": "math", "prompt_input_ids": [1] * (300 + i * 20)} for i in range(8)]
        + [{"example_id": f"short_{i}", "verifier_type": "formal_lean", "prompt_input_ids": [1] * (500 + i * 10)} for i in range(8)]
        + [{"example_id": f"con_{i}", "verifier_type": "docmatix_qa", "prompt_input_ids": [1] * (200 + i * 15)} for i in range(12)]
    )
    assert len(batch_prompts) == 32
    per_rank = [
        _stratified_rank_assign_update(
            batch_prompts,
            rank=r,
            world=4,
            upd_idx=3,
            max_new_tokens=2560,
            workplace_turn_max_new_tokens=1280,
            concise_max_new_tokens=1536,
            deep_max_new_tokens=5120,
        )
        for r in range(4)
    ]
    union_ids = [p["example_id"] for sub in per_rank for p in sub]
    assert len(union_ids) == 32 and len(set(union_ids)) == 32
    assert set(union_ids) == {p["example_id"] for p in batch_prompts}
    for r, sub in enumerate(per_rank):
        assert len(sub) == 8, f"rank {r} got {len(sub)} != 8"
        vt_c = Counter(p["verifier_type"] for p in sub)
        assert vt_c["workplace_env"] == 1
        assert vt_c["math"] == 2
        assert vt_c["formal_lean"] == 2
        assert vt_c["docmatix_qa"] == 3


def test_rollout_per_slot_max_new_tokens_caps_independently(tmp_path: Path) -> None:
    model = _tiny_model(gradient_checkpointing=False, seed=61)
    freeze_unused_mtp_parameters(model)
    model.eval()

    class _NeverStopTok:
        def decode(self, toks, skip_special_tokens: bool = False) -> str:
            return r"<|message_model|><|content_text|>\boxed{42}"

    sched = DecodeScheduleConfig(max_seq_len=32, use_cuda_graph=False)
    single_eng = Inkling2DecodeEngine(model, batch_size=1, schedule=sched)
    batch_eng = Inkling2DecodeEngine(model, batch_size=4, schedule=sched)
    prompts = [
        {"example_id": "cap2", "panel": "doc", "domain": "multimodal", "verifier_type": "docmatix_qa", "prompt_input_ids": [1, 2, 3], "ground_truth": "42"},
        {"example_id": "cap6", "panel": "m", "domain": "math", "verifier_type": "math", "prompt_input_ids": [4, 5, 6, 7], "ground_truth": "42"},
    ]
    grouped, _ = rollout_prompt_groups_batched(
        model,
        single_eng,
        batch_eng,
        _NeverStopTok(),
        prompts,
        rlvr_dir=tmp_path,
        group_size=2,
        max_seq_len=32,
        max_new_tokens=6,
        max_tool_turns=0,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
        prompt_max_new_tokens=[2, 6],
    )
    assert all(r["gen_tokens"] == 2 and r["truncated"] for r in grouped[0])
    assert all(r["gen_tokens"] == 6 and r["truncated"] for r in grouped[1])


def test_batched_cispo_mixed_mm_text_exact_loss_and_grad_parity(tmp_path: Path) -> None:
    base_model = _tiny_model(gradient_checkpointing=True, seed=71)
    freeze_unused_mtp_parameters(base_model)
    freeze_structural_routing_and_loops(base_model)
    zero_moe_router_gamma(base_model)

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_a = img_dir / "img_a.png"
    img_b = img_dir / "img_b.png"
    Image.fromarray(np.full((80, 80, 3), 110, dtype=np.uint8), mode="RGB").save(img_a)
    Image.fromarray(np.full((80, 80, 3), 170, dtype=np.uint8), mode="RGB").save(img_b)
    _, grid_a = preprocess_inkling2_images([Image.open(img_a)], cell_size=40, pad_mode="inkling2")
    _, grid_b = preprocess_inkling2_images([Image.open(img_b)], cell_size=40, pad_mode="inkling2")
    nv_a = int(grid_a[0].prod().item())
    nv_b = int(grid_b[0].prod().item())

    groups = [
        {
            "orig_rank": 0,
            "orig_item_idx": 0,
            "est_tokens": 32,
            "prompt": {"example_id": "mm_a", "image_paths": ["images/img_a.png"]},
            "rollouts": [
                {"input_ids": [1, 2] + [200] * nv_a + [10, 11, 12, 201], "response_mask": [0, 0] + [0] * nv_a + [1, 1, 1, 1]},
                {"input_ids": [1, 2] + [200] * nv_a + [13, 14, 15, 16, 201], "response_mask": [0, 0] + [0] * nv_a + [1, 1, 1, 1, 1]},
            ],
            "advantages": [0.9, -0.9],
        },
        {
            "orig_rank": 0,
            "orig_item_idx": 1,
            "est_tokens": 32,
            "prompt": {"example_id": "mm_b", "image_paths": ["images/img_b.png"]},
            "rollouts": [
                {"input_ids": [3, 4] + [200] * nv_b + [20, 21, 22, 201], "response_mask": [0, 0] + [0] * nv_b + [1, 1, 1, 1]},
            ],
            "advantages": [0.4],
        },
        {
            "orig_rank": 1,
            "orig_item_idx": 0,
            "est_tokens": 48,
            "prompt": {"example_id": "txt_0", "image_paths": []},
            "rollouts": [
                {"input_ids": [5, 6, 30, 31, 32, 33, 201], "response_mask": [0, 0, 1, 1, 1, 1, 1]},
                {"input_ids": [5, 6, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 201], "response_mask": [0, 0] + [1] * 16},
            ],
            "advantages": [-0.5, 0.75],
        },
    ]
    assert len(_lpt_balance_active_groups_across_ranks(groups, rank=0, world=1)) == 3

    actor_cfg = ActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        global_batch_info={},
    )
    global_toks = sum(sum(r["response_mask"][1:]) for g in groups for r in g["rollouts"])

    # Reference: original B=1 unpacked CISPO with eval old_log_probs and unfrozen ViT backward.
    m_ref = copy.deepcopy(base_model)
    m_ref.eval()
    ref_old_lps: dict[tuple[int, int], torch.Tensor] = {}
    with torch.no_grad():
        for gi, g in enumerate(groups):
            pv, grid = (None, None)
            if g["prompt"].get("image_paths"):
                pv, grid = preprocess_inkling2_images([Image.open(tmp_path / p) for p in g["prompt"]["image_paths"]], cell_size=40, pad_mode="inkling2")
            for ri, r in enumerate(g["rollouts"]):
                ip, mp = pad_rollout_to_bucket(r["input_ids"], r["response_mask"], pad_id=199, buckets=(16, 32))
                it = torch.tensor([ip], dtype=torch.long)
                mt = torch.tensor([mp], dtype=torch.float32)
                h = m_ref.forward_hidden(it, pixel_values=pv, image_grid_thw=grid)
                ref_old_lps[(gi, ri)] = chunked_token_log_probs(m_ref.lm_head, h, it, mt, unpadded_vocab_size=240, chunk_size=8, logit_softcap=30.0)

    # Perturb weights slightly so ratio != 1 and clipfrac/kl are exercised.
    with torch.no_grad():
        for m in (base_model, m_ref):
            m.lm_head.weight.add_(0.005)
            m.vision_tower.merger.linear_2.weight.add_(0.005)

    m_ref.train()
    ref_loss_tok_sum = 0.0
    for gi, g in enumerate(groups):
        pv, grid = (None, None)
        if g["prompt"].get("image_paths"):
            pv, grid = preprocess_inkling2_images([Image.open(tmp_path / p) for p in g["prompt"]["image_paths"]], cell_size=40, pad_mode="inkling2")
        for ri, (r, adv) in enumerate(zip(g["rollouts"], g["advantages"], strict=True)):
            ip, mp = pad_rollout_to_bucket(r["input_ids"], r["response_mask"], pad_id=199, buckets=(16, 32))
            ntok = int(sum(mp[1:]))
            it = torch.tensor([ip], dtype=torch.long)
            mt = torch.tensor([mp], dtype=torch.float32)
            h = m_ref.forward_hidden(it, pixel_values=pv, image_grid_thw=grid)
            nlp = chunked_token_log_probs(m_ref.lm_head, h, it, mt, unpadded_vocab_size=240, chunk_size=8, logit_softcap=30.0)
            pgl, _ = compute_policy_loss_cispo(
                old_log_prob=ref_old_lps[(gi, ri)],
                log_prob=nlp,
                advantages=torch.full_like(mt[:, 1:], adv),
                response_mask=mt[:, 1:],
                loss_agg_mode="token-mean",
                config=actor_cfg,
            )
            (pgl * (float(ntok) / float(global_toks))).backward()
            ref_loss_tok_sum += float(pgl.detach().item()) * float(ntok)
    ref_grads = {n: p.grad.detach().clone() for n, p in m_ref.named_parameters() if p.grad is not None}

    # Candidate: pack_cispo_rollout_batches + _run_batched_forward_hidden (exercises dummy pad rows + shared ViT + promotion!).
    m_bat = copy.deepcopy(base_model)
    with torch.no_grad():
        m_bat.lm_head.weight.sub_(0.005)
        m_bat.vision_tower.merger.linear_2.weight.sub_(0.005)
    batches = pack_cispo_rollout_batches(groups, pad_id=199, image_token_id=200, bucket_shapes=((4, 16), (2, 32)))
    assert batches and sum(mb["n_tokens"] for mb in batches) == global_toks
    assert any(mb["batch_size"] > 1 for mb in batches)

    raw_cache: dict = {}
    vis_eval_cache: dict = {}
    m_bat.eval()
    with torch.no_grad():
        for mb in batches:
            h, _ = _run_batched_forward_hidden(
                m_bat, mb, rlvr_dir=tmp_path, device=torch.device("cpu"), dtype=torch.float32,
                freeze_vision_tower=True, raw_image_cache=raw_cache, vis_embed_cache=vis_eval_cache,
            )
            mb["old_log_probs"] = chunked_token_log_probs(
                m_bat.lm_head, h, mb["input_ids"], mb["response_mask"], unpadded_vocab_size=240, chunk_size=8, logit_softcap=30.0
            )
    with torch.no_grad():
        m_bat.lm_head.weight.add_(0.005)
        m_bat.vision_tower.merger.linear_2.weight.add_(0.005)

    m_bat.train()
    bat_loss_tok_sum = 0.0
    for mb in batches:
        ntok = int(mb["n_tokens"])
        h, _ = _run_batched_forward_hidden(
            m_bat, mb, rlvr_dir=tmp_path, device=torch.device("cpu"), dtype=torch.float32,
            freeze_vision_tower=False, raw_image_cache=raw_cache, vis_embed_cache=None,
        )
        nlp = chunked_token_log_probs(
            m_bat.lm_head, h, mb["input_ids"], mb["response_mask"], unpadded_vocab_size=240, chunk_size=8, logit_softcap=30.0
        )
        adv_2d = mb["row_advantages"].unsqueeze(1).expand(-1, int(mb["seq_len"]) - 1)
        pgl, _ = compute_policy_loss_cispo(
            old_log_prob=mb["old_log_probs"],
            log_prob=nlp,
            advantages=adv_2d,
            response_mask=mb["response_mask"][:, 1:],
            loss_agg_mode="token-mean",
            config=actor_cfg,
        )
        (pgl * (float(ntok) / float(global_toks))).backward()
        bat_loss_tok_sum += float(pgl.detach().item()) * float(ntok)

    bat_grads = {n: p.grad.detach().clone() for n, p in m_bat.named_parameters() if p.grad is not None}
    assert (bat_loss_tok_sum / global_toks) == pytest.approx(ref_loss_tok_sum / global_toks, abs=1e-5)
    assert any(n.startswith("vision_tower.") for n in bat_grads)
    assert bat_grads.keys() == ref_grads.keys()
    for n in ref_grads:
        assert torch.allclose(bat_grads[n], ref_grads[n], atol=1e-5, rtol=1e-5), f"batched grad mismatch on {n}"


def test_no_deep_efficiency_bonus_exempts_math_and_visual_arc() -> None:
    rollouts = [
        {"score": 1.0, "gen_tokens": 80, "tool_turns": 0},
        {"score": 1.0, "gen_tokens": 900, "tool_turns": 0},
        {"score": 0.0, "gen_tokens": 120, "tool_turns": 0},
        {"score": 0.0, "gen_tokens": 600, "tool_turns": 0},
    ]
    for deep_vt in ("math", "visual_arc_grid"):
        eff = resolve_prompt_efficiency_bonus({"verifier_type": deep_vt}, efficiency_bonus=0.02, no_deep_efficiency_bonus=True)
        assert eff == 0.0
        advs, active = compute_cispo_group_advantages(rollouts, efficiency_max_bonus=eff)
        assert active and advs[0] == pytest.approx(advs[1], abs=1e-6) and advs[0] > 0.0

    for short_vt in ("docmatix_qa", "function_call", "formal_lean", "math_tir", "mbpp"):
        eff = resolve_prompt_efficiency_bonus({"verifier_type": short_vt}, efficiency_bonus=0.02, no_deep_efficiency_bonus=True)
        assert eff == pytest.approx(0.02)
        advs, active = compute_cispo_group_advantages(rollouts, efficiency_max_bonus=eff)
        assert active and advs[0] > advs[1] > 0.0
