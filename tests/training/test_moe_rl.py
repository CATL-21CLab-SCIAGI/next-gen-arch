"""Unit tests for Qwen3.8-Flash-Next NVFP4 MoE RL helpers and reporting."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from archlab.architectures import qwen38_mixers
from archlab.evaluation.moe_rl_report import render_campaign_reports, summarize_eval_records
from archlab.training.moe_rl import (
    _extract_qsa_cache_blocks_and_size,
    _recv_pipe_msg,
    _scope_cudnn_gdn_multi_gpu,
    _send_pipe_msg,
    chunked_sequence_logprobs,
    compute_grpo_rewards_and_advantages,
    dapo_tis_policy_loss,
    extract_math_user_prompt,
    format_qwen38_prompt_ids,
    grade_math_completion,
    load_or_build_curriculum,
    patch_vllm_qwen4_exp_runtime,
    reassemble_sharded_rollouts,
    shard_prompts_round_robin,
    vectorized_causal_qsa_select,
)


class _DummyTokenizer:
    def __init__(self, *, return_dict: bool = False) -> None:
        self.return_dict = return_dict
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        ids = [10, 20, len(messages[0]["content"])]
        if self.return_dict:
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return ids


def test_extract_math_user_prompt_and_format_ids():
    wrapped = "<|im_start|>user\nFind x^2 + 1.<|im_end|>\n<|im_start|>assistant\n"
    assert extract_math_user_prompt(wrapped) == "Find x^2 + 1."
    assert extract_math_user_prompt("Plain question") == "Plain question"

    tok_list = _DummyTokenizer(return_dict=False)
    ids_a = format_qwen38_prompt_ids(tok_list, "Solve x=1", reasoning_effort="high")
    assert ids_a == [10, 20, 9]
    assert tok_list.calls[0]["kwargs"]["enable_thinking"] is True
    assert tok_list.calls[0]["kwargs"]["reasoning_effort"] == "high"

    tok_dict = _DummyTokenizer(return_dict=True)
    ids_b = format_qwen38_prompt_ids(tok_dict, "Solve x=1")
    assert ids_b == [10, 20, 9]


def test_load_or_build_curriculum_determinism_and_persistence(tmp_path: Path):
    c_path = tmp_path / "SHARED_CURRICULUM.json"
    c1 = load_or_build_curriculum(50, steps=6, prompts_per_step=8, seed=1234, curriculum_path=c_path)
    assert c_path.exists()
    assert len(c1) == 6
    assert all(len(step) == 8 for step in c1)

    c2 = load_or_build_curriculum(50, steps=6, prompts_per_step=8, seed=1234, curriculum_path=c_path)
    c3 = load_or_build_curriculum(50, steps=6, prompts_per_step=8, seed=1234, curriculum_path=None)
    assert c2 == c1
    assert c3 == c1


def test_grade_math_completion_aime_symbolic_and_opened_thinking():
    aime_ok = grade_math_completion(
        "<think>calc</think>Therefore \\boxed{042}.",
        "42",
        "stop",
        is_aime=True,
        thinking_opened=False,
    )
    assert aime_ok["correct"] is True
    assert aime_ok["natural_eos"] is True

    sym_ok = grade_math_completion(
        "reasoning</think>Final answer: \\boxed{\\frac{6}{7}}",
        r"\displaystyle \frac{6}{7}",
        "eos",
        is_aime=False,
        thinking_opened=True,
    )
    assert sym_ok["correct"] is True
    assert sym_ok["reasoning_complete"] is True
    assert sym_ok["natural_eos"] is True

    unclosed = grade_math_completion(
        "still thinking without closing tag \\boxed{6/7}",
        r"\displaystyle \frac{6}{7}",
        "length",
        is_aime=False,
        thinking_opened=True,
    )
    assert unclosed["reasoning_complete"] is False
    assert unclosed["correct"] is False
    assert unclosed["truncated"] is True


def test_compute_grpo_rewards_and_advantages():
    completions = [
        "reason</think>\\boxed{7}",
        "still thinking</think>\\boxed{7}",
        "wrong</think>\\boxed{5}",
        "timeout</think>\\boxed{7}",
    ]
    answers = ["7", "7", "7", "7"]
    reasons = ["eos", "length", "stop", "length"]
    rewards, advs = compute_grpo_rewards_and_advantages(
        completions, answers, reasons, group_size=4, thinking_opened=True
    )
    assert rewards == [1.0, 0.0, 0.0, 0.0]
    assert advs[0] > 0.0
    assert advs[1] == pytest.approx(advs[2]) == pytest.approx(advs[3])
    assert sum(advs) == pytest.approx(0.0, abs=1e-5)


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _ref_apply_rotary_pos_emb(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 2,
) -> torch.Tensor:
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos_u.shape[-1]
    q_pass, q_rot = q[..., rot_dim:], q[..., :rot_dim]
    q_rot = (q_rot * cos_u) + (_ref_rotate_half(q_rot) * sin_u)
    return torch.cat((q_rot, q_pass), dim=-1)


def _ref_qsa_loop_select(
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    full_cos: torch.Tensor,
    full_sin: torch.Tensor,
    k_layernorm: nn.Module,
    *,
    compress_ratio: int,
    block_topk: int,
    index_head_dim: int,
    out_dtype: torch.dtype,
    min_dtype_val: float,
) -> torch.Tensor:
    bsz, seq_len, _, _ = q.shape
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.bool)
    for b in range(bsz):
        for s in range(seq_len):
            n_full_blks = (s + 1) // compress_ratio
            if n_full_blks > 0:
                blk_scores = []
                for blk in range(n_full_blks):
                    pooled = (
                        raw_keys[b, blk * compress_ratio : (blk + 1) * compress_ratio]
                        .float()
                        .mean(dim=0, keepdim=True)
                        .to(raw_keys.dtype)
                    )
                    pooled = k_layernorm(pooled).unsqueeze(0).unsqueeze(2)
                    cos_b = full_cos[b : b + 1, blk * compress_ratio : blk * compress_ratio + 1]
                    sin_b = full_sin[b : b + 1, blk * compress_ratio : blk * compress_ratio + 1]
                    k_b = _ref_apply_rotary_pos_emb(pooled, cos_b, sin_b, unsqueeze_dim=2)[0, 0, 0]
                    sc = torch.relu((q[b, s].float() * k_b.float()).sum(dim=-1)).sum() / math.sqrt(
                        index_head_dim
                    )
                    blk_scores.append(sc)
                scores_t = torch.stack(blk_scores)
                k_take = min(block_topk, n_full_blks)
                chosen = scores_t.topk(k_take).indices
                for blk_idx in chosen.tolist():
                    mask[b, 0, s, blk_idx * compress_ratio : (blk_idx + 1) * compress_ratio] = True
            tail_start = n_full_blks * compress_ratio
            mask[b, 0, s, tail_start : s + 1] = True

    if out_dtype == torch.bool:
        return mask
    return torch.where(mask, torch.zeros((), dtype=out_dtype), min_dtype_val)


@pytest.mark.parametrize("out_dtype", [torch.bool, torch.float32])
def test_vectorized_causal_qsa_select_exact_parity(out_dtype: torch.dtype):
    torch.manual_seed(2026)
    bsz, seq_len, n_heads, head_dim = 2, 37, 4, 16
    q = torch.randn(bsz, seq_len, n_heads, head_dim)
    raw_keys = torch.randn(bsz, seq_len, head_dim)
    full_cos = torch.randn(bsz, seq_len, head_dim)
    full_sin = torch.randn(bsz, seq_len, head_dim)
    k_ln = nn.LayerNorm(head_dim)
    min_val = torch.finfo(torch.float32).min if out_dtype == torch.float32 else 0.0

    actual = vectorized_causal_qsa_select(
        q,
        raw_keys,
        full_cos,
        full_sin,
        k_ln,
        _ref_apply_rotary_pos_emb,
        compress_ratio=4,
        block_topk=3,
        index_head_dim=head_dim,
        out_dtype=out_dtype,
        min_dtype_val=min_val,
    )
    expected = _ref_qsa_loop_select(
        q,
        raw_keys,
        full_cos,
        full_sin,
        k_ln,
        compress_ratio=4,
        block_topk=3,
        index_head_dim=head_dim,
        out_dtype=out_dtype,
        min_dtype_val=min_val,
    )
    assert torch.equal(actual, expected)


def test_chunked_sequence_logprobs_forward_and_backward_parity():
    torch.manual_seed(77)
    lm_head = nn.Linear(16, 43, bias=False)
    h1 = torch.randn(2, 13, 16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 43, (2, 13))

    lp_chunked = chunked_sequence_logprobs(h1, lm_head, targets, chunk_size=5)
    lp_chunked.sum().backward()
    g_w_chunked = lm_head.weight.grad.detach().clone()

    lm_head.zero_grad(set_to_none=True)
    logits = lm_head(h2).float()
    lp_ref = torch.gather(F.log_softmax(logits, dim=-1), -1, targets.unsqueeze(-1)).squeeze(-1)
    lp_ref.sum().backward()

    torch.testing.assert_close(lp_chunked, lp_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(h1.grad, h2.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g_w_chunked, lm_head.weight.grad, rtol=1e-5, atol=1e-6)


def test_dapo_tis_policy_loss_clipping_and_k3_kl():
    lp_old = torch.tensor([[-1.0, -2.0, -0.5, -1.2]])
    # token 2 has exp(lp_old - lp_ro) = exp(1.5) > 2.0 -> TIS clipped
    lp_ro = torch.tensor([[-1.0, -2.0, -2.0, -1.2]])
    lp_learn = torch.tensor([[-1.0, -0.5, -0.5, -2.5]], requires_grad=True)
    adv = torch.tensor([1.5])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    loss, stats = dapo_tis_policy_loss(
        lp_learn,
        lp_old,
        lp_ro,
        adv,
        mask,
        clip_low=0.2,
        clip_high=0.28,
        tis_threshold=2.0,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert stats["k3_kl"] >= 0.0
    assert stats["tis_clipped_frac"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert stats["ppo_clipped_frac"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert lp_learn.grad is not None and torch.isfinite(lp_learn.grad).all()
    assert lp_learn.grad[0, 3].item() == 0.0
    assert lp_learn.grad.abs().sum().item() > 0.0


def test_render_campaign_reports_creates_valid_outputs(tmp_path: Path):
    pids = ["heldout:0", "heldout:1"]
    aime_pids = ["aime24:0", "aime26:0"]
    base_recs = [
        {"problem_id": p, "benchmark": p.split(":")[0], "sample_index": 0, "generated_tokens": 120, "finish_reason": "eos", "correct": p.endswith(":0")}
        for p in pids
    ]
    base_eval = summarize_eval_records(base_recs, pids, 1, seed=1)
    aime_recs = [
        {"problem_id": p, "benchmark": p.split(":")[0], "sample_index": 0, "generated_tokens": 200, "finish_reason": "eos", "correct": False}
        for p in aime_pids
    ]
    aime_eval = summarize_eval_records(aime_recs, aime_pids, 1, seed=1)

    qual = {
        "length_sweep": [
            {
                "max_tokens": 1024,
                "bf16_mean_gen_tokens": 800.0,
                "nvfp4_mean_gen_tokens": 790.0,
                "bf16_tok_per_sec": 1000.0,
                "nvfp4_tok_per_sec": 1350.0,
                "speedup_vs_bf16": 1.35,
                "k3_kl": 0.004,
                "tis_clipped_frac": 0.01,
            },
            {
                "max_tokens": 2048,
                "bf16_mean_gen_tokens": 1500.0,
                "nvfp4_mean_gen_tokens": 1480.0,
                "bf16_tok_per_sec": 1100.0,
                "nvfp4_tok_per_sec": 1540.0,
                "speedup_vs_bf16": 1.40,
                "k3_kl": 0.005,
                "tis_clipped_frac": 0.012,
            },
        ]
    }
    (tmp_path / "qualify_rollout.json").write_text(json.dumps(qual), encoding="utf-8")

    arm_specs = [
        ("qwen38_normal_bf16", "normal", "bf16", None, 0, 1000.0, 0.0),
        ("qwen38_normal_nvfp4", "normal", "nvfp4_per_token", None, 0, 1400.0, 0.004),
        ("qwen38_simp_nvfp4", "simp", "nvfp4_per_token", "qwen38_s4", 12_582_912, 1380.0, 0.004),
        ("qwen38_triadic_nvfp4", "triadic", "nvfp4_per_token", None, 37_748_736, 1360.0, 0.004),
    ]
    for name, var, prec, tile, p_delta, tok_s, kl in arm_specs:
        arm_dir = tmp_path / "arms" / name
        arm_dir.mkdir(parents=True)
        summary = {
            "arm_name": name,
            "variant": var,
            "rollout_precision": prec,
            "selected_short_tile": tile,
            "param_delta": p_delta,
            "ffn_param_delta": 0,
            "active_params_per_token": 4.2e9,
            "train_fwd_bwd_flops_per_token": 2.6e10,
            "b300_peak_flops_per_gpu": 2.25e15,
            "timed_scope": "learner forward+backward",
            "rollout_tokens_per_sec": tok_s,
            "rollout_step_sec": 10.0,
            "logprob_sec": 2.0,
            "update_step_sec": 4.0,
            "sync_sec": 1.0,
            "total_step_sec": 17.0,
            "learner_mfu": 0.05,
            "mean_k3_kl": kl,
            "mean_reward_first4": 0.25,
            "mean_reward_last4": 0.50,
            "eos_rate_last4": 0.75,
            "heldout_step0": base_eval,
            "heldout_final": base_eval,
            "aime_step0": aime_eval,
            "aime_final": aime_eval,
        }
        (arm_dir / "arm_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        steps = [
            {"step": s, "mean_reward": 0.2 + 0.1 * s, "k3_kl": kl, "mean_response_len": 900.0 + s}
            for s in (1, 2, 3)
        ]
        (arm_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in steps) + "\n", encoding="utf-8"
        )

    out_paths = render_campaign_reports(tmp_path, recipe={"name": "test_campaign"})
    assert out_paths["leaderboard"].exists()
    assert out_paths["summary"].exists()
    assert out_paths["html"].exists()
    lb = json.loads(out_paths["leaderboard"].read_text(encoding="utf-8"))
    assert len(lb["arms"]) == 4
    html_text = out_paths["html"].read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "qwen38_triadic_nvfp4" in html_text


def test_extract_qsa_cache_blocks_and_size_layouts():
    kv_4d = torch.empty((7293, 1, 400, 512), dtype=torch.bfloat16)
    assert _extract_qsa_cache_blocks_and_size(kv_4d) == (7293, 400)

    kv_5d = torch.empty((2, 7293, 400, 1, 256), dtype=torch.bfloat16)
    assert _extract_qsa_cache_blocks_and_size(kv_5d) == (7293, 400)

    with pytest.raises(ValueError, match="Unsupported QSA kv_cache ndim"):
        _extract_qsa_cache_blocks_and_size(torch.empty((4, 8)))


def test_patch_vllm_qwen4_exp_runtime_with_stub_modules(monkeypatch):
    import sys
    import types

    import archlab.training.moe_rl as moe_rl

    class _BaseMethod:
        pass

    class _Unquant(_BaseMethod):
        pass

    class _OnlineQuant:
        pass

    class _OtherQuant:
        pass

    class _StubPLE(_BaseMethod):
        @staticmethod
        def from_quant_config(quant_config, prefix, embedding_dtype=None):
            if isinstance(quant_config, _OnlineQuant):
                raise NotImplementedError("unpatched")
            return f"orig:{type(quant_config).__name__}:{prefix}:{embedding_dtype}"

    class _StubQwen4Model:
        load_calls: list[list[str]] = []

        def load_weights(self, weights):
            keys = [k for k, _ in weights]
            self.load_calls.append(keys)
            return set(keys)

    vllm_pkg = types.ModuleType("vllm")
    vllm_me = types.ModuleType("vllm.model_executor")
    vllm_layers = types.ModuleType("vllm.model_executor.layers")
    vllm_quant = types.ModuleType("vllm.model_executor.layers.quantization")
    vllm_online = types.ModuleType("vllm.model_executor.layers.quantization.online")
    vllm_online_base = types.ModuleType("vllm.model_executor.layers.quantization.online.base")
    vllm_online_base.OnlineQuantizationConfig = _OnlineQuant

    vllm_models = types.ModuleType("vllm.models")
    vllm_q4 = types.ModuleType("vllm.models.qwen4_exp")
    vllm_q4_common = types.ModuleType("vllm.models.qwen4_exp.common")
    vllm_q4_ngram = types.ModuleType("vllm.models.qwen4_exp.common.ngram_embedding")
    vllm_q4_ngram.Qwen4ExpPLEEmbeddingMethod = _StubPLE
    vllm_q4_ngram.Qwen4ExpPLEUnquantizedEmbeddingMethod = _Unquant
    vllm_q4_nv = types.ModuleType("vllm.models.qwen4_exp.nvidia")
    vllm_q4_nv_model = types.ModuleType("vllm.models.qwen4_exp.nvidia.model")
    vllm_q4_nv_model.Qwen4ExpModel = _StubQwen4Model

    stub_mods = {
        "vllm": vllm_pkg,
        "vllm.model_executor": vllm_me,
        "vllm.model_executor.layers": vllm_layers,
        "vllm.model_executor.layers.quantization": vllm_quant,
        "vllm.model_executor.layers.quantization.online": vllm_online,
        "vllm.model_executor.layers.quantization.online.base": vllm_online_base,
        "vllm.models": vllm_models,
        "vllm.models.qwen4_exp": vllm_q4,
        "vllm.models.qwen4_exp.common": vllm_q4_common,
        "vllm.models.qwen4_exp.common.ngram_embedding": vllm_q4_ngram,
        "vllm.models.qwen4_exp.nvidia": vllm_q4_nv,
        "vllm.models.qwen4_exp.nvidia.model": vllm_q4_nv_model,
    }
    for name, mod in stub_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    attached_cfgs = []
    monkeypatch.setattr(moe_rl, "_VLLM_PATCHED", False)
    monkeypatch.setattr(
        moe_rl,
        "_attach_vllm_qwen4_branches",
        lambda model, cfg: (setattr(model, "_archlab_attached", True), attached_cfgs.append(cfg.variant))[1]
        or {"variant": cfg.variant},
    )
    monkeypatch.setenv(
        "ARCHLAB_VLLM_MIXER_CFG",
        json.dumps({"variant": "simp", "short_window": 4, "long_window": 512}),
    )

    assert patch_vllm_qwen4_exp_runtime() is True
    assert isinstance(_StubPLE.from_quant_config(_OnlineQuant(), "layers.0.ple"), _Unquant)
    assert _StubPLE.from_quant_config(_OtherQuant(), "layers.1.ple", "fp8") == "orig:_OtherQuant:layers.1.ple:fp8"

    m = _StubQwen4Model()
    loaded = m.load_weights([("a", torch.zeros(1))])
    assert loaded == {"a"}
    assert attached_cfgs == ["simp"]
    # Second call (live weight sync) does not re-attach branches.
    m.load_weights([("b", torch.ones(1))])
    assert attached_cfgs == ["simp"]


def test_triadic_forward_ragged_sink_slots(monkeypatch) -> None:
    cfg = qwen38_mixers.Qwen38MixerConfig(
        variant="triadic",
        hidden_size=32,
        triadic_feature_dim=8,
        triadic_query_heads=2,
        triadic_kv_heads=2,
        triadic_head_dim=128,
        rms_norm_eps=1e-6,
    )
    br = qwen38_mixers.TriadicGDNBranch(cfg, tp_rank=0, tp_size=1, dtype=torch.bfloat16)
    with torch.no_grad():
        br.o_proj.weight.fill_(0.25)

    def _fake_step(q, k, v, k2, q2, g, beta, cur_state, *, scale):
        del k, v, k2, q2, g, beta, scale
        out = torch.ones_like(q) * 2.0
        next_s = cur_state + 1.0
        return out, next_s

    monkeypatch.setattr(qwen38_mixers, "triadic_gdn_step", _fake_step)

    sink_slot_base = 4
    state_pool = torch.zeros((8, br.hk_local, br.feature_dim, br.head_dim, br.head_dim))
    x = torch.randn((3, 32), dtype=torch.bfloat16)
    decode_slots = torch.tensor([2, 0, -1], dtype=torch.int32)
    out = br.forward_ragged(
        x,
        state_pool,
        num_actual_tokens=3,
        num_decodes=3,
        num_prefills=0,
        decode_state_indices=decode_slots,
        sink_slot_base=sink_slot_base,
    )
    assert out.shape == (3, 32)
    assert float(out[0].abs().sum().item()) > 0.0
    assert float(out[1].abs().sum().item()) == 0.0
    assert float(out[2].abs().sum().item()) == 0.0
    assert torch.allclose(state_pool[2], torch.ones_like(state_pool[2]))
    assert torch.allclose(state_pool[0], torch.zeros_like(state_pool[0]))
    assert torch.allclose(state_pool[1], torch.zeros_like(state_pool[1]))
    assert torch.allclose(state_pool[3], torch.zeros_like(state_pool[3]))
    # Slots 0 and -1 scattered to sink indices 5 and 6 (`sink_slot_base + 1`, `sink_slot_base + 2`).
    assert torch.allclose(state_pool[5], torch.ones_like(state_pool[5]))
    assert torch.allclose(state_pool[6], torch.ones_like(state_pool[6]))


def test_vllm_replica_pool_sharding_and_pipe_ipc() -> None:
    import os

    prompts = [[10 + i] for i in range(7)]
    sharded, idx_map = shard_prompts_round_robin(prompts, num_replicas=4)
    assert [len(s) for s in sharded] == [2, 2, 2, 1]
    assert idx_map == [[0, 4], [1, 5], [2, 6], [3]]

    rep_results = []
    for sub in sharded:
        rows = []
        for p_idx, p in enumerate(sub):
            for s_idx in (1, 0):
                rows.append({"prompt_idx": p_idx, "sample_index": s_idx, "prompt_ids": p})
        rep_results.append(rows)

    merged = reassemble_sharded_rollouts(rep_results, idx_map, len(prompts))
    assert [(r["prompt_idx"], r["sample_index"], r["prompt_ids"]) for r in merged] == [
        (p_idx, s_idx, [10 + p_idx]) for p_idx in range(7) for s_idx in (0, 1)
    ]

    r_fd, w_fd = os.pipe()
    try:
        payload = {"op": "generate", "prompts": prompts, "n": 4}
        _send_pipe_msg(w_fd, payload)
        assert _recv_pipe_msg(r_fd) == payload
    finally:
        os.close(r_fd)
        os.close(w_fd)


def test_scope_cudnn_gdn_multi_gpu_with_stub_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import sys
    import types

    cudnn_mod = types.ModuleType("cudnn")
    la_mod = types.ModuleType("cudnn.linear_attention")
    ops_mod = types.ModuleType("cudnn.linear_attention.ops")
    common_mod = types.ModuleType("cudnn.linear_attention.ops.common")
    gdn_mod = types.ModuleType("cudnn.linear_attention.ops.gdn")

    call_counts = {"fwd": 0, "gw": 0, "bwd": 0}

    def _orig_run_gdn_fwd(*args: object, **kwargs: object) -> str:
        call_counts["fwd"] += 1
        return "fwd_ok"

    def _orig_graph_workspace(graph: object, device: object) -> str:
        call_counts["gw"] += 1
        return "gw_ok"

    def _orig_bwd(*args: object, **kwargs: object) -> str:
        call_counts["bwd"] += 1
        return "bwd_ok"

    common_mod.graph_workspace = _orig_graph_workspace  # type: ignore[attr-defined]
    gdn_mod.graph_workspace = _orig_graph_workspace  # type: ignore[attr-defined]
    gdn_mod.run_gdn_fwd = _orig_run_gdn_fwd  # type: ignore[attr-defined]
    gdn_mod.gdn_bwd = types.SimpleNamespace(_backend_fns={None: _orig_bwd})  # type: ignore[attr-defined]

    ops_mod.common = common_mod  # type: ignore[attr-defined]
    ops_mod.gdn = gdn_mod  # type: ignore[attr-defined]
    la_mod.ops = ops_mod  # type: ignore[attr-defined]
    cudnn_mod.linear_attention = la_mod  # type: ignore[attr-defined]

    for name, mod in (
        ("cudnn", cudnn_mod),
        ("cudnn.linear_attention", la_mod),
        ("cudnn.linear_attention.ops", ops_mod),
        ("cudnn.linear_attention.ops.common", common_mod),
        ("cudnn.linear_attention.ops.gdn", gdn_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    entered_devices: list[object] = []

    @contextlib.contextmanager
    def _fake_cuda_device(dev: object):
        entered_devices.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)

    _scope_cudnn_gdn_multi_gpu()
    fwd_wrapper = gdn_mod.run_gdn_fwd
    gw_wrapper = common_mod.graph_workspace
    bwd_wrapper = gdn_mod.gdn_bwd._backend_fns[None]
    assert getattr(gdn_mod, "_archlab_device_scoped", False) is True
    assert gdn_mod.graph_workspace is gw_wrapper

    # Idempotent on second invocation.
    _scope_cudnn_gdn_multi_gpu()
    assert gdn_mod.run_gdn_fwd is fwd_wrapper
    assert common_mod.graph_workspace is gw_wrapper
    assert gdn_mod.gdn_bwd._backend_fns[None] is bwd_wrapper

    q_obj = types.SimpleNamespace(device="cuda:3")
    do_obj = types.SimpleNamespace(device="cuda:3")
    assert gdn_mod.run_gdn_fwd(q_obj) == "fwd_ok"
    assert common_mod.graph_workspace(object(), "cuda:5") == "gw_ok"
    assert gdn_mod.gdn_bwd._backend_fns[None](do_obj, q_obj) == "bwd_ok"
    assert call_counts == {"fwd": 1, "gw": 1, "bwd": 1}
    assert entered_devices == ["cuda:3", "cuda:5", "cuda:3"]
