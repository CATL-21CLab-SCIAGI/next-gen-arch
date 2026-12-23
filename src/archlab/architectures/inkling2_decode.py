"""Incremental KV-cached inference & Async Attention (`arXiv:2612.13771`) runtime for Inkling-2."""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch

from archlab.architectures.inkling2 import (
    Inkling2FullAttention,
    NativeInkling2ForCausalLM,
    NativeInkling2ForConditionalGeneration,
    async_shift_tokens,
)
from archlab.architectures.tilelang_attention import (
    _NEG_LARGE,
    inkling2_attention,
    inkling2_decode_attention,
    inkling2_sparse_attention,
    merge_lse_partials_with_sink,
)


@dataclass
class DecodeScheduleConfig:
    """Decode execution & KV-offload schedule for Inkling-2."""

    mode: str = "standard"  # standard | async_parallel | async_batched | sparse_gpu | sparse_cpu
    async_parallel: bool = True  # For sparse_gpu / sparse_cpu: overlap async shift with layers
    num_kv_splits: int = 0  # 0 = auto; >0 caps KV splits for SM-budgeted side-stream overlap
    prefix_size: int = 512
    topk: int = 64
    cpu_block_size: int = 64
    cpu_search_mode: str = "clustered"  # clustered (2-level sublinear) | exact
    cpu_threads: int = 16
    max_seq_len: int = 8192
    max_cpu_offload_tokens: int = 0  # 0 => auto (max(0, max_seq_len - prefix - window))
    disable_async_target_attention: bool = False
    use_cuda_graph: bool = True


def _execution_visits(backbone) -> list[dict[str, object]]:
    """Build deterministic visit list matching `Inkling2TextModel.forward`."""
    n_layers = len(backbone.layers)
    visits: list[dict[str, object]] = []
    if not backbone.has_loop:
        for idx in range(n_layers):
            visits.append({"visit_idx": len(visits), "layer_idx": idx, "pass_idx": 0, "phase": "plain", "loop_op": None})
        return visits

    cs, ce = int(backbone.loop_core_start), int(backbone.loop_core_end)
    passes = int(backbone.loop_num_passes)
    for idx in range(0, cs):
        visits.append({"visit_idx": len(visits), "layer_idx": idx, "pass_idx": 0, "phase": "prelude", "loop_op": None})
    ctrl = str(backbone.loop_controller)
    for p in range(passes):
        for i, idx in enumerate(range(cs, ce)):
            if ctrl == "cross_pass":
                lop = backbone.loop_layers[i] if p > 0 else None
                phase = "cross_pass"
            else:
                lop = backbone.loop_gates[p - 1] if (p > 0 and i == 0) else None
                phase = "gated_loop"
            visits.append({"visit_idx": len(visits), "layer_idx": idx, "pass_idx": p, "phase": phase, "loop_op": lop})
    for idx in range(ce, n_layers):
        visits.append({"visit_idx": len(visits), "layer_idx": idx, "pass_idx": 0, "phase": "postlude", "loop_op": None})
    return visits


class _ConvRing4:
    """Causal 4-tap state matching `tl_short_conv4` and `tl_dyn_short_conv4`."""

    def __init__(self, batch: int, channels: int, device: torch.device):
        self.hist = torch.zeros((batch, 3, channels), device=device, dtype=torch.float32)

    def reset(self) -> None:
        self.hist.zero_()

    def step_static(self, mod, x: torch.Tensor, active_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        xf = x.float()
        pad = torch.cat((self.hist, xf), dim=1)  # [B, 3+T, D]
        w = mod.weight.float()  # [4, D] matching [t-3, t-2, t-1, t]
        if t == 1:
            conv = (pad * w.unsqueeze(0)).sum(dim=1, keepdim=True)
        else:
            conv = torch.nn.functional.conv1d(
                pad.transpose(1, 2), w.t()[:, None, :], groups=d
            ).transpose(1, 2)
        new_hist = pad[:, -3:, :]
        if active_mask is None:
            self.hist.copy_(new_hist)
        else:
            self.hist.copy_(torch.where(active_mask.view(b, 1, 1), new_hist, self.hist))
        return ((conv + xf) / math.sqrt(5.0)).to(x.dtype)

    def step_dynamic(
        self, mod, x: torch.Tensor, dyn_input: torch.Tensor, active_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, c = x.shape
        h = int(mod.num_heads)
        d_hd = c // h
        xf = x.float()
        pad = torch.cat((self.hist, xf), dim=1)  # [B, 3+T, C]
        wd = mod.weight_proj(dyn_input.to(mod.weight_proj.weight.dtype)).float().view(b, t, h, 4)
        ws = mod.static_weight.float().t().view(1, 1, h, d_hd, 4)
        if t == 1:
            ctx_x = pad.view(b, 4, h, d_hd).flip(1).permute(0, 2, 3, 1).unsqueeze(1)  # [B, 1, H, Dh, 4]
        else:
            ctx_x = (
                pad.transpose(1, 2)
                .unfold(-1, 4, 1)
                .flip(-1)
                .transpose(1, 2)
                .reshape(b, t, h, d_hd, 4)
            )
        w_tot = ws + wd.unsqueeze(-2)
        conv = (ctx_x * w_tot).sum(-1).reshape(b, t, c)
        new_hist = pad[:, -3:, :]
        if active_mask is None:
            self.hist.copy_(new_hist)
        else:
            self.hist.copy_(torch.where(active_mask.view(b, 1, 1), new_hist, self.hist))
        return ((conv + xf) / 3.0).to(x.dtype)


class HostKVOffloadBuffer:
    """CPU DRAM KV store + 2-level block-centroid inner-product top-k retriever (`arXiv:2612.13771`)."""

    def __init__(
        self,
        batch: int,
        kv_heads: int,
        head_dim: int,
        capacity: int,
        *,
        block_size: int = 64,
        topk: int = 64,
        search_mode: str = "clustered",
        pin_memory: bool = False,
    ):
        self.batch = int(batch)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.topk = int(topk)
        self.search_mode = str(search_mode)
        self.capacity = max(self.block_size, ((int(capacity) + self.block_size - 1) // self.block_size) * self.block_size)
        self.max_blocks = self.capacity // self.block_size
        self.k_host = torch.empty(
            (self.batch, self.kv_heads, self.capacity, self.head_dim),
            dtype=torch.float16,
            device="cpu",
            pin_memory=pin_memory,
        )
        self.v_host = torch.empty(
            (self.batch, self.kv_heads, self.capacity, self.head_dim),
            dtype=torch.float16,
            device="cpu",
            pin_memory=pin_memory,
        )
        self.centroids = torch.zeros((self.batch, self.kv_heads, self.max_blocks, self.head_dim), dtype=torch.float32)
        self.length = 0

    def reset(self) -> None:
        self.length = 0
        self.centroids.zero_()

    def host_bytes(self) -> int:
        return (
            self.k_host.numel() * self.k_host.element_size()
            + self.v_host.numel() * self.v_host.element_size()
            + self.centroids.numel() * self.centroids.element_size()
        )

    def append_chunk(self, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
        """Append `[B, N_new, HK, D]` from device or CPU into host store & update centroids."""
        n_new = int(k_chunk.shape[1])
        if n_new <= 0:
            return
        if self.length + n_new > self.capacity:
            raise RuntimeError(f"HostKVOffloadBuffer overflow: {self.length + n_new} > {self.capacity}")
        kc = k_chunk.detach().to("cpu", dtype=torch.float16).transpose(1, 2).contiguous()  # [B, HK, N, D]
        vc = v_chunk.detach().to("cpu", dtype=torch.float16).transpose(1, 2).contiguous()
        s0, s1 = self.length, self.length + n_new
        self.k_host[:, :, s0:s1, :].copy_(kc)
        self.v_host[:, :, s0:s1, :].copy_(vc)
        b_start = s0 // self.block_size
        b_end = (s1 - 1) // self.block_size
        for blk in range(b_start, b_end + 1):
            p0 = blk * self.block_size
            p1 = min(s1, (blk + 1) * self.block_size)
            cnt = p1 - p0
            if cnt > 0:
                self.centroids[:, :, blk, :].copy_(self.k_host[:, :, p0:p1, :].float().mean(dim=2))
        self.length = s1

    def seed_synthetic(self, num_tokens: int, k_proto: torch.Tensor | None = None, v_proto: torch.Tensor | None = None) -> None:
        """Fast populate realistic FP16 host KV entries + centroids for long-context latency sweeps."""
        n = min(int(num_tokens), self.capacity)
        self.length = 0
        if n <= 0:
            return
        if k_proto is None or v_proto is None:
            fill_sz = min(256, n)
            gk = torch.randn((self.batch, self.kv_heads, fill_sz, self.head_dim), dtype=torch.float16) * 0.25
            gv = torch.randn((self.batch, self.kv_heads, fill_sz, self.head_dim), dtype=torch.float16) * 0.25
        else:
            gk = k_proto.detach().to("cpu", dtype=torch.float16).transpose(1, 2).contiguous()
            gv = v_proto.detach().to("cpu", dtype=torch.float16).transpose(1, 2).contiguous()
        rep_n = int(gk.shape[2])
        for s0 in range(0, n, rep_n):
            s1 = min(n, s0 + rep_n)
            self.k_host[:, :, s0:s1, :].copy_(gk[:, :, : s1 - s0, :])
            self.v_host[:, :, s0:s1, :].copy_(gv[:, :, : s1 - s0, :])
        n_full = n // self.block_size
        if n_full > 0:
            mean_k = self.k_host[:, :, : n_full * self.block_size, :].view(
                self.batch, self.kv_heads, n_full, self.block_size, self.head_dim
            ).float().mean(dim=3)
            self.centroids[:, :, :n_full, :].copy_(mean_k)
        rem_start = n_full * self.block_size
        if rem_start < n:
            self.centroids[:, :, n_full, :].copy_(self.k_host[:, :, rem_start:n, :].float().mean(dim=2))
        self.length = n

    @torch.no_grad()
    def search_and_attend(
        self,
        q_cpu: torch.Tensor,  # [B, T_q, HQ, D] on CPU (float16 or float32)
        scale: float,
        out_device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact top-k or 2-level clustered top-k LSE partial on CPU."""
        b, tq, hq, d = q_cpu.shape
        hk = self.kv_heads
        g = hq // hk
        n_tot = self.length
        dev = out_device if out_device is not None else torch.device("cpu")
        if n_tot <= 0:
            return (
                torch.zeros((b, tq, hq, d), device=dev, dtype=torch.float32),
                torch.full((b, tq, hq), _NEG_LARGE, device=dev, dtype=torch.float32),
                torch.zeros((b, tq, hq), device=dev, dtype=torch.float32),
            )
        qf = q_cpu.float().view(b, tq, hk, g, d).permute(0, 2, 1, 3, 4).reshape(b, hk, tq * g, d)  # [B, HK, Tq*G, D]
        k_eff = min(self.topk, n_tot)
        if self.search_mode == "exact" or n_tot <= self.block_size * 4:
            ka = self.k_host[:, :, :n_tot, :].float()
            va = self.v_host[:, :, :n_tot, :].float()
            scores = torch.matmul(qf, ka.transpose(2, 3)) * float(scale)  # [B, HK, Tq*G, N_tot]
            top_s, top_i = torch.topk(scores, k=k_eff, dim=-1)
            # gather V: [B, HK, Tq*G, k_eff, D]
            idx_v = top_i.unsqueeze(-1).expand(-1, -1, -1, -1, d)
            v_sel = torch.gather(va.unsqueeze(2).expand(-1, -1, tq * g, -1, -1), 3, idx_v)
        else:
            n_blk = (n_tot + self.block_size - 1) // self.block_size
            c_valid = self.centroids[:, :, :n_blk, :]  # [B, HK, n_blk, D]
            c_scores = torch.matmul(qf, c_valid.transpose(2, 3))  # [B, HK, Tq*G, n_blk]
            n_probe = max(4, min(n_blk, (k_eff * 2 + self.block_size - 1) // self.block_size + 2))
            blk_idx = torch.topk(c_scores, k=n_probe, dim=-1).indices  # [B, HK, Tq*G, n_probe]
            # Union selected blocks across heads in the KV group per (b, hk) to keep contiguous block gathers fast!
            u = torch.empty((b, tq, hq, d), dtype=torch.float32)
            m = torch.empty((b, tq, hq), dtype=torch.float32)
            z = torch.empty((b, tq, hq), dtype=torch.float32)
            log2e = 1.4426950408889634
            for bi in range(b):
                for gi in range(hk):
                    uniq_blks = torch.unique(blk_idx[bi, gi]).tolist()
                    # Gather key slices for unique probed blocks
                    ks_list = []
                    vs_list = []
                    for blk in uniq_blks:
                        p0 = blk * self.block_size
                        p1 = min(n_tot, p0 + self.block_size)
                        ks_list.append(self.k_host[bi, gi, p0:p1])
                        vs_list.append(self.v_host[bi, gi, p0:p1])
                    kc = torch.cat(ks_list, dim=0).float()  # [M_cand, D]
                    vc = torch.cat(vs_list, dim=0).float()
                    sc = torch.matmul(qf[bi, gi], kc.t()) * float(scale)  # [Tq*G, M_cand]
                    kk = min(k_eff, int(sc.shape[-1]))
                    ts, ti = torch.topk(sc, k=kk, dim=-1)
                    ts_log2 = ts * log2e
                    ml = ts_log2.amax(dim=-1)
                    w = torch.exp2(ts_log2 - ml.unsqueeze(-1))
                    ze = w.sum(dim=-1)
                    uv = torch.matmul(w.unsqueeze(-2), vc[ti]).squeeze(-2)  # [Tq*G, D]
                    u[bi, :, gi * g : (gi + 1) * g, :].copy_(uv.view(tq, g, d))
                    m[bi, :, gi * g : (gi + 1) * g].copy_(ml.view(tq, g))
                    z[bi, :, gi * g : (gi + 1) * g].copy_(ze.view(tq, g))
            return (
                u if out_device is None else u.to(out_device, non_blocking=True),
                m if out_device is None else m.to(out_device, non_blocking=True),
                z if out_device is None else z.to(out_device, non_blocking=True),
            )
        log2e = 1.4426950408889634
        ts_log2 = top_s * log2e
        ml = ts_log2.amax(dim=-1)  # [B, HK, Tq*G]
        w = torch.exp2(ts_log2 - ml.unsqueeze(-1))
        ze = w.sum(dim=-1)
        uv = (w.unsqueeze(-1) * v_sel).sum(dim=3)  # [B, HK, Tq*G, D]
        uv = uv.view(b, hk, tq, g, d).permute(0, 2, 1, 3, 4).reshape(b, tq, hq, d)
        ml = ml.view(b, hk, tq, g).permute(0, 2, 1, 3).reshape(b, tq, hq)
        ze = ze.view(b, hk, tq, g).permute(0, 2, 1, 3).reshape(b, tq, hq)
        return (
            uv if out_device is None else uv.to(out_device, non_blocking=True),
            ml if out_device is None else ml.to(out_device, non_blocking=True),
            ze if out_device is None else ze.to(out_device, non_blocking=True),
        )


class _VisitDecodeState:
    """Mutable per-execution-visit KV cache, conv4 ring buffers, and async queue."""

    def __init__(
        self,
        visit_idx: int,
        layer,
        *,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        cfg: DecodeScheduleConfig,
        pin_cpu_kv: bool = False,
    ):
        self.visit_idx = int(visit_idx)
        self.layer = layer
        self.is_full = bool(layer.is_full)
        self.is_async = bool(layer.is_async_attn)
        self.token_shift = int(layer.async_token_shift) if self.is_async else 0
        self.sa = layer.self_attn
        self.batch = int(batch)
        self.device = device
        self.dtype = dtype
        self.cfg = cfg

        hk = int(self.sa.num_key_value_heads)
        d = int(self.sa.head_dim)
        h_dim = int(layer.post_attention_convolution.hidden_size)
        self.k_conv = _ConvRing4(batch, hk * d, device)
        self.v_conv = _ConvRing4(batch, hk * d, device)
        self.post_attn_conv = _ConvRing4(batch, h_dim, device)
        self.post_mlp_conv = _ConvRing4(batch, h_dim, device)

        self.kv_len = 0
        self.k_dense: torch.Tensor | None = None
        self.v_dense: torch.Tensor | None = None
        self.k_prefix: torch.Tensor | None = None
        self.v_prefix: torch.Tensor | None = None
        self.k_win: torch.Tensor | None = None
        self.v_win: torch.Tensor | None = None
        self.kpos_win: torch.Tensor | None = None
        self.prefix_len = 0
        self.win_len = 0
        self.win_cap = int(self.sa.sliding_window) if not self.is_full else int(layer.self_attn.config.sliding_window_size)
        self.cpu_offload: HostKVOffloadBuffer | None = None

        use_cpu_offload = self.is_full and (cfg.mode == "sparse_cpu")
        if not self.is_full:
            cap = min(int(cfg.max_seq_len), max(1, self.win_cap))
            self.k_win = torch.empty((batch, cap, hk, d), device=device, dtype=dtype)
            self.v_win = torch.empty((batch, cap, hk, d), device=device, dtype=dtype)
            self.kpos_win = torch.full((batch, cap), -1_000_000, device=device, dtype=torch.int32)
            self.win_cap = cap
        elif use_cpu_offload:
            p_cap = max(0, int(cfg.prefix_size))
            w_cap = max(1, int(self.win_cap))
            self.prefix_cap = p_cap
            self.win_cap = w_cap
            if p_cap > 0:
                self.k_prefix = torch.empty((batch, p_cap, hk, d), device=device, dtype=dtype)
                self.v_prefix = torch.empty((batch, p_cap, hk, d), device=device, dtype=dtype)
            self.k_win = torch.empty((batch, w_cap, hk, d), device=device, dtype=dtype)
            self.v_win = torch.empty((batch, w_cap, hk, d), device=device, dtype=dtype)
            self.kpos_win = torch.full((batch, w_cap), -1_000_000, device=device, dtype=torch.int32)
            off_cap = int(cfg.max_cpu_offload_tokens) or max(64, int(cfg.max_seq_len) - p_cap - w_cap + 64)
            self.cpu_offload = HostKVOffloadBuffer(
                batch, hk, d, off_cap,
                block_size=int(cfg.cpu_block_size),
                topk=int(cfg.topk),
                search_mode=str(cfg.cpu_search_mode),
                pin_memory=pin_cpu_kv,
            )
        else:
            cap = int(cfg.max_seq_len)
            self.k_dense = torch.empty((batch, cap, hk, d), device=device, dtype=dtype)
            self.v_dense = torch.empty((batch, cap, hk, d), device=device, dtype=dtype)
        self.slot_kv_len = torch.zeros((batch,), device=device, dtype=torch.int32)
        self._batch_arange = torch.arange(batch, device=device, dtype=torch.long)

        # Async execution queues
        # Elements in y_queue are either:
        # - Tensor [B, 1, Hq*D]
        # - tuple (event, tensor_ref) for CUDA side stream
        # - tuple (Future, gpu_partial_tuple, gate, sink) for sparse_cpu background thread
        self.y_queue: deque = deque()
        self.q_batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.zero_attn_raw = torch.zeros((batch, 1, int(self.sa.num_heads) * d), device=device, dtype=dtype)

    def reset(self) -> None:
        self.k_conv.reset()
        self.v_conv.reset()
        self.post_attn_conv.reset()
        self.post_mlp_conv.reset()
        self.kv_len = 0
        self.prefix_len = 0
        self.win_len = 0
        self.slot_kv_len.zero_()
        if self.kpos_win is not None:
            self.kpos_win.fill_(-1_000_000)
        if self.cpu_offload is not None:
            self.cpu_offload.reset()
        self.y_queue.clear()
        self.q_batch.clear()

    def attention_gpu_bytes(self) -> int:
        total = 0
        for t in (self.k_dense, self.v_dense, self.k_prefix, self.v_prefix, self.k_win, self.v_win, self.kpos_win):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def attention_host_bytes(self) -> int:
        return self.cpu_offload.host_bytes() if self.cpu_offload is not None else 0

    def append_kv(self, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int) -> None:
        """Append `[B, T, HK, D]` new KV states into GPU / offloaded stores."""
        t = int(k_new.shape[1])
        if t <= 0:
            return
        if self.k_dense is not None:
            end = start_pos + t
            if end > self.k_dense.shape[1]:
                raise RuntimeError(f"KV cache exceeded max_seq_len ({end} > {self.k_dense.shape[1]})")
            self.k_dense[:, start_pos:end].copy_(k_new)
            self.v_dense[:, start_pos:end].copy_(v_new)
            self.kv_len = max(self.kv_len, end)
            self.slot_kv_len.fill_(self.kv_len)
            return

        if not self.is_full:
            cap = self.win_cap
            for j in range(t):
                p = start_pos + j
                slot = p % cap
                self.k_win[:, slot : slot + 1].copy_(k_new[:, j : j + 1])
                self.v_win[:, slot : slot + 1].copy_(v_new[:, j : j + 1])
                self.kpos_win[:, slot] = int(p)
            self.kv_len = max(self.kv_len, start_pos + t)
            self.win_len = min(cap, self.kv_len)
            self.slot_kv_len.fill_(self.kv_len)
            return

        # Full attention with GPU prefix + ring window + Host CPU middle offload
        assert self.cpu_offload is not None
        p_cap = self.prefix_cap
        w_cap = self.win_cap
        for j in range(t):
            pos = start_pos + j
            kj = k_new[:, j : j + 1]
            vj = v_new[:, j : j + 1]
            if self.prefix_len < p_cap:
                slot = self.prefix_len
                self.k_prefix[:, slot : slot + 1].copy_(kj)
                self.v_prefix[:, slot : slot + 1].copy_(vj)
                self.prefix_len += 1
            else:
                slot = (pos - p_cap) % w_cap
                if self.win_len == w_cap:
                    # Evict previous resident in this slot to host CPU middle store!
                    evict_k = self.k_win[:, slot : slot + 1]
                    evict_v = self.v_win[:, slot : slot + 1]
                    self.cpu_offload.append_chunk(evict_k, evict_v)
                else:
                    self.win_len += 1
                self.k_win[:, slot : slot + 1].copy_(kj)
                self.v_win[:, slot : slot + 1].copy_(vj)
                self.kpos_win[:, slot] = int(pos)
            self.kv_len += 1

    def seed_synthetic(self, context_len: int) -> None:
        """Populate state cleanly at `context_len` tokens in O(1)/O(context/blk) time for long-context benchmarking."""
        self.reset()
        c_len = int(context_len)
        if c_len <= 0:
            return
        dev = self.device
        dt = self.dtype
        if not self.is_full:
            w_eff = min(c_len, self.win_cap)
            p_start = c_len - w_eff
            gk = torch.randn((self.batch, w_eff, self.k_win.shape[2], self.k_win.shape[3]), device=dev, dtype=dt) * 0.25
            gv = torch.randn_like(gk)
            pos_vec = torch.arange(p_start, p_start + w_eff, device=dev, dtype=torch.int32)
            slots = pos_vec % self.win_cap
            self.k_win[:, slots].copy_(gk)
            self.v_win[:, slots].copy_(gv)
            self.kpos_win[:, slots] = pos_vec.unsqueeze(0).expand(self.batch, -1)
            self.kv_len = c_len
            self.win_len = w_eff
        elif self.k_dense is not None:
            fill = min(512, c_len)
            gk = torch.randn((self.batch, fill, self.k_dense.shape[2], self.k_dense.shape[3]), device=dev, dtype=dt) * 0.25
            gv = torch.randn_like(gk)
            for s0 in range(0, c_len, fill):
                s1 = min(c_len, s0 + fill)
                self.k_dense[:, s0:s1].copy_(gk[:, : s1 - s0])
                self.v_dense[:, s0:s1].copy_(gv[:, : s1 - s0])
            self.kv_len = c_len
        else:
            p_fill = min(self.prefix_cap, c_len)
            if p_fill > 0:
                self.k_prefix[:, :p_fill].normal_(0.0, 0.25)
                self.v_prefix[:, :p_fill].normal_(0.0, 0.25)
                self.prefix_len = p_fill
            rem = max(0, c_len - p_fill)
            w_fill = min(self.win_cap, rem)
            if w_fill > 0:
                p_start = c_len - w_fill
                pos_vec = torch.arange(p_start, p_start + w_fill, device=dev, dtype=torch.int32)
                slots = (pos_vec - self.prefix_cap) % self.win_cap
                self.k_win[:, slots].copy_(torch.randn((self.batch, w_fill, self.k_win.shape[2], self.k_win.shape[3]), device=dev, dtype=dt) * 0.25)
                self.v_win[:, slots].copy_(torch.randn((self.batch, w_fill, self.v_win.shape[2], self.v_win.shape[3]), device=dev, dtype=dt) * 0.25)
                self.kpos_win[:, slots] = pos_vec.unsqueeze(0).expand(self.batch, -1)
                self.win_len = w_fill
            offload_n = max(0, rem - w_fill)
            if offload_n > 0 and self.cpu_offload is not None:
                self.cpu_offload.seed_synthetic(offload_n)
            self.kv_len = c_len
        self.slot_kv_len.fill_(c_len)

        # Ensure pending async queue is pre-populated for steady-state shifted steps!
        if self.token_shift > 0:
            h_model = int(self.layer.post_attention_convolution.hidden_size)
            for _ in range(self.token_shift):
                self.y_queue.append(torch.zeros((self.batch, 1, h_model), device=dev, dtype=dt))

    def append_kv_ragged(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_pos: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        pos_upper: int | None = None,
    ) -> None:
        """Append single-step `[B, 1, HK, D]` KV states using per-slot positions without GPU-CPU syncs."""
        if self.cpu_offload is not None:
            self.append_kv(k_new, v_new, int(slot_pos[0].item()))
            return
        if self.batch <= 0:
            return
        b_idx = self._batch_arange
        if self.k_dense is not None:
            cap = int(self.k_dense.shape[1])
            if pos_upper is None or pos_upper >= cap:
                bad = (slot_pos >= cap) if active_mask is None else (active_mask & (slot_pos >= cap))
                if bool(bad.any()):
                    bad_max = int((slot_pos if active_mask is None else slot_pos[active_mask]).max().item())
                    raise RuntimeError(f"KV cache exceeded max_seq_len ({bad_max + 1} > {cap})")
            if active_mask is None:
                p_idx = slot_pos.long()
                self.k_dense[b_idx, p_idx] = k_new[:, 0]
                self.v_dense[b_idx, p_idx] = v_new[:, 0]
                self.slot_kv_len.copy_(torch.maximum(self.slot_kv_len, slot_pos + 1))
            else:
                p_idx = torch.where(active_mask, slot_pos.long(), 0)
                act_kv = active_mask.view(self.batch, 1, 1)
                self.k_dense[b_idx, p_idx] = torch.where(act_kv, k_new[:, 0], self.k_dense[b_idx, p_idx])
                self.v_dense[b_idx, p_idx] = torch.where(act_kv, v_new[:, 0], self.v_dense[b_idx, p_idx])
                self.slot_kv_len.copy_(
                    torch.where(active_mask, torch.maximum(self.slot_kv_len, slot_pos + 1), self.slot_kv_len)
                )
            if pos_upper is not None:
                self.kv_len = min(cap, max(self.kv_len, pos_upper + 1))
            else:
                self.kv_len = int(self.slot_kv_len.max().item())
            return
        if not self.is_full:
            slots = torch.remainder(slot_pos.long(), self.win_cap)
            if active_mask is None:
                self.k_win[b_idx, slots] = k_new[:, 0]
                self.v_win[b_idx, slots] = v_new[:, 0]
                self.kpos_win[b_idx, slots] = slot_pos
                self.slot_kv_len.copy_(torch.maximum(self.slot_kv_len, slot_pos + 1))
            else:
                act_kv = active_mask.view(self.batch, 1, 1)
                self.k_win[b_idx, slots] = torch.where(act_kv, k_new[:, 0], self.k_win[b_idx, slots])
                self.v_win[b_idx, slots] = torch.where(act_kv, v_new[:, 0], self.v_win[b_idx, slots])
                self.kpos_win[b_idx, slots] = torch.where(active_mask, slot_pos, self.kpos_win[b_idx, slots])
                self.slot_kv_len.copy_(
                    torch.where(active_mask, torch.maximum(self.slot_kv_len, slot_pos + 1), self.slot_kv_len)
                )
            if pos_upper is not None:
                self.kv_len = max(self.kv_len, pos_upper + 1)
            else:
                self.kv_len = int(self.slot_kv_len.max().item())
            self.win_len = min(self.win_cap, self.kv_len)

    def copy_slot_from(self, dst_slots: list[int] | torch.Tensor, src: _VisitDecodeState, src_slot: int = 0) -> None:
        """Copy conv4 history and KV buffer from `src[src_slot]` into `self[dst_slots]`."""
        slots = [int(s) for s in (dst_slots.tolist() if isinstance(dst_slots, torch.Tensor) else dst_slots)]
        if not slots:
            return
        if self.cpu_offload is not None:
            raise NotImplementedError("copy_slot_from is unsupported for sparse_cpu mode")
        length = int(src.slot_kv_len[src_slot].item())
        for conv_dst, conv_src in (
            (self.k_conv, src.k_conv),
            (self.v_conv, src.v_conv),
            (self.post_attn_conv, src.post_attn_conv),
            (self.post_mlp_conv, src.post_mlp_conv),
        ):
            src_h = conv_src.hist[src_slot]
            for d in slots:
                conv_dst.hist[d].copy_(src_h)
        if self.k_dense is not None:
            if length > self.k_dense.shape[1]:
                raise RuntimeError(f"KV cache exceeded max_seq_len ({length} > {self.k_dense.shape[1]})")
            if length > 0:
                src_k = src.k_dense[src_slot, :length]
                src_v = src.v_dense[src_slot, :length]
                for d in slots:
                    self.k_dense[d, :length].copy_(src_k)
                    self.v_dense[d, :length].copy_(src_v)
        elif self.k_win is not None and not self.is_full:
            w_copy = min(length, self.win_cap)
            for d in slots:
                self.kpos_win[d].fill_(-1_000_000)
                if w_copy > 0:
                    self.k_win[d, :w_copy].copy_(src.k_win[src_slot, :w_copy])
                    self.v_win[d, :w_copy].copy_(src.v_win[src_slot, :w_copy])
                    self.kpos_win[d, :w_copy].copy_(src.kpos_win[src_slot, :w_copy])
        for d in slots:
            self.slot_kv_len[d] = length
        self.kv_len = int(self.slot_kv_len.max().item())
        if not self.is_full:
            self.win_len = min(self.win_cap, self.kv_len)


class Inkling2DecodeEngine:
    """KV-cached autoregressive & async-attention decode runtime for Inkling-2 (text & multimodal)."""

    def __init__(
        self,
        model: NativeInkling2ForCausalLM | NativeInkling2ForConditionalGeneration,
        *,
        batch_size: int = 1,
        schedule: DecodeScheduleConfig | None = None,
    ):
        self.model = model
        self.backbone = model.model
        self.cfg = model.config
        if int(self.cfg.async_layer_shift) != 0:
            raise NotImplementedError(
                f"Inkling2DecodeEngine requires async_layer_shift == 0, got {self.cfg.async_layer_shift}"
            )
        self.batch_size = int(batch_size)
        self.sched = schedule or DecodeScheduleConfig()
        self.device = next(model.parameters()).device
        self.dtype = self.backbone.embed_tokens.weight.dtype
        self.visits = _execution_visits(self.backbone)
        self.side_stream = torch.cuda.Stream(device=self.device, priority=0) if self.device.type == "cuda" else None
        self.cpu_pool = (
            ThreadPoolExecutor(max_workers=min(4, max(1, len(self.cfg.global_layers))))
            if self.sched.mode == "sparse_cpu"
            else None
        )
        self.visit_states = [
            _VisitDecodeState(
                v["visit_idx"],
                self.backbone.layers[v["layer_idx"]],
                batch=self.batch_size,
                device=self.device,
                dtype=self.dtype,
                cfg=self.sched,
                pin_cpu_kv=False,
            )
            for v in self.visits
        ]
        self.cur_pos = 0
        self.slot_pos = torch.zeros((self.batch_size,), device=self.device, dtype=torch.int32)
        self.last_vision_embeds: torch.Tensor | None = None
        self._decode_graph = None
        self._graph_tok_buf: torch.Tensor | None = None
        self._graph_act_buf: torch.Tensor | None = None
        self._graph_out_buf: torch.Tensor | None = None
        self._cross_pass_bank = None

    def invalidate_cuda_graph(self) -> None:
        self._decode_graph = None
        self._graph_tok_buf = None
        self._graph_act_buf = None
        self._graph_out_buf = None
        self._cross_pass_bank = None

    def close(self) -> None:
        self.invalidate_cuda_graph()
        if self.cpu_pool is not None:
            self.cpu_pool.shutdown(wait=True)
            self.cpu_pool = None

    def reset(self) -> None:
        for st in self.visit_states:
            st.reset()
        self.cur_pos = 0
        self.slot_pos.zero_()
        self.last_vision_embeds = None

    def seed_synthetic_context(self, context_len: int) -> None:
        """Seed all execution visits at `context_len` tokens for rapid long-context latency & VRAM sweeps."""
        self.cur_pos = int(context_len)
        self.slot_pos.fill_(int(context_len))
        for st in self.visit_states:
            st.seed_synthetic(int(context_len))

    def memory_report(self) -> dict[str, int]:
        attn_gpu = sum(st.attention_gpu_bytes() for st in self.visit_states)
        attn_host = sum(st.attention_host_bytes() for st in self.visit_states)
        return {"attention_gpu_bytes": attn_gpu, "attention_host_bytes": attn_host}

    def _log_tau(self, positions: torch.Tensor) -> torch.Tensor | None:
        if int(positions.max().item()) < int(self.cfg.log_scaling_n_floor):
            return None
        return (
            1.0
            + float(self.cfg.log_scaling_alpha)
            * torch.log(((positions + 1).float() / float(self.cfg.log_scaling_n_floor)).clamp(min=1.0))
        )[..., None, None]

    def _compute_full_rel_sinks(
        self,
        sa: Inkling2FullAttention,
        h_q: torch.Tensor,
        q: torch.Tensor,
        positions: torch.Tensor,
        *,
        pos_upper: int | None = None,
        branchless_tau: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, tq, _ = h_q.shape
        r_proj = sa.rel_l2_clip(sa.r_proj(h_q).view(b, tq, sa.num_heads, -1))
        if branchless_tau:
            use_fast = False
        else:
            max_pos = int(positions.max().item()) if pos_upper is None else int(pos_upper)
            use_fast = max_pos < int(self.cfg.log_scaling_n_floor)
        if use_fast:
            rel_states = r_proj.to(q.dtype)
            q_scaled = q
        else:
            tau = (
                1.0
                + float(self.cfg.log_scaling_alpha)
                * torch.log(((positions + 1).float() / float(self.cfg.log_scaling_n_floor)).clamp(min=1.0))
            )[..., None, None]
            if q.dtype == torch.bfloat16 and q.is_cuda:
                td = tau.to(torch.bfloat16)
                q_scaled = q * td
                rel_states = r_proj.to(torch.bfloat16) * td
            else:
                q_scaled = (q.float() * tau).to(q.dtype)
                rel_states = (r_proj.float() * tau).to(q.dtype)
        rel_bias = (rel_states.float() @ sa.rel_logits_proj.proj.float()).to(q.dtype)
        sinks = sa.sink_proj(h_q).float()
        return q_scaled, rel_bias, sinks

    def _sparse_gpu_decode(
        self,
        st: _VisitDecodeState,
        q: torch.Tensor,
        rel_bias: torch.Tensor,
        sinks: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        sa = st.sa
        n_kv = st.kv_len
        p_len = min(int(self.sched.prefix_size), n_kv)
        w_len = int(self.cfg.sliding_window_size)
        if n_kv <= p_len + w_len:
            return inkling2_decode_attention(
                q, st.k_dense, st.v_dense, rel_bias, sinks, positions,
                valid_len=n_kv, window=0, scale=sa.scaling,
                num_splits=int(self.sched.num_kv_splits),
            )
        # Prefix + sliding window + GPU exact top-k middle
        b, tq, hq, d = q.shape
        hk = st.k_dense.shape[2]
        g = hq // hk
        # Prefix+window dense index mask vs sparse top-k middle via reference vectorized score over [0..n_kv)
        k_all = st.k_dense[:, :n_kv]
        v_all = st.v_dense[:, :n_kv]
        mid_start = p_len
        # Build union dense + topk per query
        win_start = max(p_len, int(positions.min().item()) - w_len + 1)
        mid_end = max(mid_start, win_start)
        parts_u, parts_m, parts_z = [], [], []
        # 1) Dense prefix via decode kernel
        if p_len > 0:
            up, mp, zp = inkling2_decode_attention(
                q, k_all[:, :p_len].contiguous(), v_all[:, :p_len].contiguous(),
                rel_bias, None, positions, valid_len=p_len, window=0, scale=sa.scaling,
                num_splits=1, include_sink=False, return_lse_partials=True,
            )
            parts_u.append(up)
            parts_m.append(mp)
            parts_z.append(zp)
        # 2) Dense window via decode kernel
        if win_start < n_kv:
            kpos_w = torch.arange(win_start, n_kv, device=q.device, dtype=torch.int32)[None].expand(b, -1)
            uw, mw, zw = inkling2_decode_attention(
                q, k_all[:, win_start:n_kv].contiguous(), v_all[:, win_start:n_kv].contiguous(),
                rel_bias, None, positions, key_positions=kpos_w, valid_len=n_kv - win_start,
                window=w_len, scale=sa.scaling, num_splits=1, include_sink=False, return_lse_partials=True,
            )
            parts_u.append(uw)
            parts_m.append(mw)
            parts_z.append(zw)
        # 3) Middle top-k on GPU (zero relative bias since dist >= w_len == r_ext)
        if mid_end > mid_start and int(self.sched.topk) > 0:
            km = k_all[:, mid_start:mid_end].repeat_interleave(g, dim=2).transpose(1, 2).float()
            vm = v_all[:, mid_start:mid_end].repeat_interleave(g, dim=2).transpose(1, 2).float()
            sc = torch.matmul(q.transpose(1, 2).float(), km.transpose(2, 3)) * float(sa.scaling)
            kpos_m = torch.arange(mid_start, mid_end, device=q.device, dtype=torch.int32)[None, None, None, :]
            dist_m = positions.to(torch.int32)[:, None, :, None] - kpos_m
            valid_m = dist_m >= w_len
            sc = sc.masked_fill(~valid_m, _NEG_LARGE)
            kk = min(int(self.sched.topk), int(sc.shape[-1]))
            ts, ti = torch.topk(sc, k=kk, dim=-1)
            has_k = ts > -1e8
            ts_log2 = torch.where(has_k, ts * 1.4426950408889634, torch.full_like(ts, _NEG_LARGE))
            row_has = has_k.any(dim=-1)
            mm = torch.where(row_has, ts_log2.amax(dim=-1), torch.full((b, hq, tq), _NEG_LARGE, device=q.device))
            w_m = torch.where(has_k & row_has.unsqueeze(-1), torch.exp2(ts_log2 - mm.unsqueeze(-1)), torch.zeros_like(ts_log2))
            zm = w_m.sum(dim=-1)
            idx_v = ti.unsqueeze(-1).expand(-1, -1, -1, -1, d)
            vsel = torch.gather(vm.unsqueeze(2).expand(-1, -1, tq, -1, -1), 3, idx_v)
            um = (w_m.unsqueeze(-1) * vsel).sum(dim=3)
            parts_u.append(um.transpose(1, 2))
            parts_m.append(mm.transpose(1, 2))
            parts_z.append(zm.transpose(1, 2))
        return merge_lse_partials_with_sink(parts_u, parts_m, parts_z, sinks=sinks).to(q.dtype)

    def _resolve_async_entry(self, entry, st: _VisitDecodeState) -> torch.Tensor:
        if isinstance(entry, torch.Tensor):
            return entry
        kind = entry[0]
        if kind == "stream":
            _, ev, out_flat = entry
            if torch.cuda.current_stream(self.device) != self.side_stream:
                torch.cuda.current_stream(self.device).wait_event(ev)
            return out_flat
        if kind == "cpu_future":
            _, fut, gp_parts, sinks, gate = entry
            uc_cpu, mc_cpu, zg_cpu = fut.result()
            parts_u, parts_m, parts_z = gp_parts
            parts_u.append(uc_cpu.to(self.device))
            parts_m.append(mc_cpu.to(self.device))
            parts_z.append(zg_cpu.to(self.device))
            merged = merge_lse_partials_with_sink(parts_u, parts_m, parts_z, sinks=sinks)
            attn_raw = merged.to(self.dtype).reshape(self.batch_size, 1, -1)
            return st.sa._finish_gated(attn_raw, gate, self.batch_size, 1, self.dtype)
        raise ValueError(f"unknown async queue entry: {kind}")

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        cached_vision_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact sequence-parallel prefill populating per-visit KV, conv4, and async tail queues."""
        b, s = input_ids.shape
        if b != self.batch_size:
            raise ValueError(f"Expected batch_size={self.batch_size}, got {b}")
        self.reset()
        if s == 0:
            raise ValueError("prefill requires non-empty input_ids")
        position_ids = torch.arange(s, device=self.device, dtype=torch.int32)[None].expand(b, -1)
        visual_mask: torch.Tensor | None = None
        if inputs_embeds is not None:
            hidden = inputs_embeds.to(device=self.device, dtype=self.dtype)
        else:
            hidden = self.backbone.embed_tokens(input_ids)
            if cached_vision_embeds is not None and cached_vision_embeds.numel() > 0:
                vis_embeds = cached_vision_embeds.to(device=hidden.device, dtype=hidden.dtype)
                self.last_vision_embeds = vis_embeds
                vis_mask = input_ids == int(getattr(self.model, "image_token_id", self.cfg.image_token_id))
                if int(vis_mask.sum().item()) != int(vis_embeds.shape[0]):
                    raise ValueError(
                        f"Image token slot count ({int(vis_mask.sum().item())}) != "
                        f"cached_vision_embeds tokens ({int(vis_embeds.shape[0])})"
                    )
                hidden = hidden.masked_scatter(vis_mask.unsqueeze(-1).expand_as(hidden), vis_embeds.reshape(-1))
                if getattr(self.model, "modality_router_sep", False):
                    visual_mask = vis_mask
            elif pixel_values is not None and pixel_values.numel() > 0:
                if not hasattr(self.model, "vision_tower") or self.model.vision_tower is None:
                    raise ValueError("pixel_values passed to a text-only Inkling2 model")
                if image_grid_thw is None:
                    raise ValueError("image_grid_thw is required when pixel_values is provided")
                vis_embeds = self.model.vision_tower(pixel_values, image_grid_thw).to(hidden.dtype)
                self.last_vision_embeds = vis_embeds
                vis_mask = input_ids == int(getattr(self.model, "image_token_id", self.cfg.image_token_id))
                if int(vis_mask.sum().item()) != int(vis_embeds.shape[0]):
                    raise ValueError(
                        f"Image token slot count ({int(vis_mask.sum().item())}) != "
                        f"vision_embeds tokens ({int(vis_embeds.shape[0])})"
                    )
                hidden = hidden.masked_scatter(vis_mask.unsqueeze(-1).expand_as(hidden), vis_embeds.reshape(-1))
                if getattr(self.model, "modality_router_sep", False):
                    visual_mask = vis_mask
        dtype = hidden.dtype
        block_states = hidden.new_zeros((b, s, 0, hidden.shape[-1]))
        prelude, prelude_blocks = None, None
        bank_off = 0
        core_entry = None

        for v in self.visits:
            v_idx = int(v["visit_idx"])
            st = self.visit_states[v_idx]
            layer = self.backbone.layers[int(v["layer_idx"])]
            phase = v["phase"]
            p = int(v["pass_idx"])
            lop = v["loop_op"]

            if self.backbone.has_loop and v_idx == self.backbone.loop_core_start:
                prelude, prelude_blocks = hidden, block_states
                core_entry = hidden
                if str(self.backbone.loop_controller) == "cross_pass":
                    bank_off = prelude_blocks.shape[-2] + (1 if layer.is_block_boundary else 0)

            lctx = None
            if phase == "cross_pass" and p > 0:
                if v["layer_idx"] == self.backbone.loop_core_start:
                    bank, bank_out = block_states[..., bank_off:, :].contiguous(), hidden
                    hidden, block_states = prelude, prelude_blocks
                    self._cross_pass_bank = (bank, bank_out)
                bank, bank_out = self._cross_pass_bank
                lctx = (lop, lop.msg_query(bank, bank_out))
            elif phase == "gated_loop" and p > 0 and lop is not None:
                hidden = lop(hidden, core_entry)

            block_residual = hidden
            fb = dtype == torch.bfloat16
            if layer.is_full:
                q_h, k_h, v_h = (
                    (hidden, hidden, hidden)
                    if layer.attention_input is None
                    else layer.attention_input(block_states, hidden)
                )
                if lctx is not None:
                    cs, ms = lctx[0].controllers, lctx[1]
                    q_h, k_h, v_h = cs[0](q_h, ms[0]), cs[1](k_h, ms[1]), cs[2](v_h, ms[2])
                qn = layer.q_input_layernorm(q_h, force_bf16=fb)
                kn = layer.k_input_layernorm(k_h, force_bf16=fb)
                vn = layer.v_input_layernorm(v_h, force_bf16=fb)
                sa = layer.self_attn
                qp = sa.q_proj(qn).view(b, s, sa.num_heads, sa.head_dim)
                kp = st.k_conv.step_dynamic(sa.k_sconv, sa.k_proj(kn), kn).view(b, s, sa.num_key_value_heads, sa.head_dim)
                vp = st.v_conv.step_dynamic(sa.v_sconv, sa.v_proj(vn), vn).view(b, s, sa.num_key_value_heads, sa.head_dim)
                q, k, v_t = sa.q_l2_clip(qp), sa.k_l2_clip(kp), sa.v_norm(vp)
                st.append_kv(k, v_t, 0)
                gate = sa.gate_proj(qn)
                r_proj = sa.rel_l2_clip(sa.r_proj(qn).view(b, s, sa.num_heads, -1))
                tau = self._log_tau(position_ids)
                if tau is None:
                    q_eff, rel_eff = q, r_proj.to(q.dtype)
                elif q.dtype == torch.bfloat16 and q.is_cuda:
                    td = tau.to(torch.bfloat16)
                    q_eff, rel_eff = q * td, r_proj.to(torch.bfloat16) * td
                else:
                    q_eff = (q.float() * tau).to(q.dtype)
                    rel_eff = (r_proj.float() * tau).to(q.dtype)
                if sa.use_sparse or self.sched.mode in ("sparse_gpu", "sparse_cpu"):
                    attn_raw = inkling2_sparse_attention(
                        q_eff, k, v_t, sa.sink_proj(qn),
                        prefix_size=int(self.sched.prefix_size),
                        window_size=int(self.cfg.sliding_window_size),
                        topk=int(self.sched.topk),
                        scale=sa.scaling,
                        qr=rel_eff,
                        rproj=sa.rel_logits_proj.proj.to(rel_eff.dtype),
                    )
                else:
                    attn_raw = inkling2_attention(
                        q_eff, k, v_t, sa.sink_proj(qn), 0, sa.scaling,
                        qr=rel_eff, rproj=sa.rel_logits_proj.proj.to(rel_eff.dtype),
                    )
                attn_raw = attn_raw.to(dtype).reshape(b, s, -1)
                attn_out = sa._finish_gated(attn_raw, gate, b, s, dtype)
                if st.is_async and st.token_shift > 0:
                    # Queue tail gated+projected outputs `[s - shift .. s - 1]` matching `_Inkling2DecoderLayer.forward`!
                    for idx_q in range(max(0, s - st.token_shift), s):
                        st.y_queue.append(attn_out[:, idx_q : idx_q + 1, :].contiguous())
                    while len(st.y_queue) < st.token_shift:
                        st.y_queue.appendleft(torch.zeros((b, 1, attn_out.shape[-1]), device=self.device, dtype=dtype))
                    attn_out = async_shift_tokens(attn_out, st.token_shift)
            else:
                h_in = hidden if layer.attention_input is None else layer.attention_input(block_states, hidden)
                if lctx is not None:
                    cs, ms = lctx[0].controllers, lctx[1]
                    qh = layer.input_layernorm(cs[0](h_in, ms[0]), force_bf16=fb)
                    kh = layer.input_layernorm(cs[1](h_in, ms[1]), force_bf16=fb)
                    vh = layer.input_layernorm(cs[2](h_in, ms[2]), force_bf16=fb)
                else:
                    qh = kh = vh = layer.input_layernorm(h_in, force_bf16=fb)
                sa = layer.self_attn
                qp = sa.q_proj(qh).view(b, s, sa.num_heads, sa.head_dim)
                kp = st.k_conv.step_static(sa.k_sconv, sa.k_proj(kh)).view(b, s, sa.num_key_value_heads, sa.head_dim)
                vp = st.v_conv.step_static(sa.v_sconv, sa.v_proj(vh)).view(b, s, sa.num_key_value_heads, sa.head_dim)
                q, k, v_t = sa.q_l2_clip(qp), sa.k_l2_clip(kp), sa.v_norm(vp)
                st.append_kv(k, v_t, 0)
                gate = sa.gate_proj(qh)
                qr = sa.rel_l2_clip(sa.r_proj(qh).view(b, s, sa.num_heads, -1))
                attn_raw = inkling2_attention(
                    q, k, v_t, sa.sink_proj(qh), sa.sliding_window, sa.scaling,
                    qr=qr, rproj=sa.rel_logits_proj.proj.to(qr.dtype),
                ).to(dtype).reshape(b, s, -1)
                attn_out = sa._finish_gated(attn_raw, gate, b, s, dtype)

            pa = st.post_attn_conv.step_static(layer.post_attention_convolution, attn_out)
            if layer.is_block_boundary:
                bs_local = torch.cat((block_states, block_residual.unsqueeze(-2)), dim=-2)
                hidden_mid = pa
            else:
                bs_local = block_states
                hidden_mid = (block_residual.float() + pa.float()).to(dtype)
            m_h = layer.mlp_input(bs_local, hidden_mid)
            if lctx is not None:
                m_h = lctx[0].controllers[3](m_h, lctx[1][3])
            mlp_out = layer.mlp(layer.post_attention_layernorm(m_h, force_bf16=fb), visual_mask=visual_mask)
            hidden = (hidden_mid.float() + st.post_mlp_conv.step_static(layer.post_mlp_convolution, mlp_out).float()).to(dtype)
            if layer.is_block_boundary:
                block_states = bs_local
                if self.backbone.has_loop and block_states.shape[-2] > 7:
                    block_states = block_states[..., -7:, :].contiguous()

        hidden = self.backbone.final_input(block_states, hidden)
        hidden = self.backbone.norm(hidden).to(dtype)
        self.cur_pos = s
        self.slot_pos.fill_(s)
        return self.model._softcapped_logits(hidden)

    @torch.no_grad()
    def prefill_slots_from_single(
        self, single_engine: Inkling2DecodeEngine, dst_slots: list[int] | torch.Tensor
    ) -> None:
        """Populate `dst_slots` of this ragged batch engine from `single_engine` (batch_size=1)."""
        if single_engine.batch_size != 1:
            raise ValueError("single_engine must have batch_size == 1")
        if len(self.visit_states) != len(single_engine.visit_states):
            raise ValueError("engine visit count mismatch")
        slots = [int(s) for s in (dst_slots.tolist() if isinstance(dst_slots, torch.Tensor) else dst_slots)]
        for st_dst, st_src in zip(self.visit_states, single_engine.visit_states, strict=True):
            st_dst.copy_slot_from(slots, st_src, src_slot=0)
        pos_val = int(single_engine.slot_pos[0].item())
        for d in slots:
            self.slot_pos[d] = pos_val
        self.cur_pos = int(self.slot_pos.max().item()) if self.batch_size > 0 else 0

    @torch.no_grad()
    def copy_slot_to_single(self, src_slot: int, single_engine: Inkling2DecodeEngine) -> None:
        """Copy one active slot from this batch engine into a `batch_size=1` engine."""
        if single_engine.batch_size != 1:
            raise ValueError("single_engine must have batch_size == 1")
        for st_dst, st_src in zip(single_engine.visit_states, self.visit_states, strict=True):
            st_dst.copy_slot_from([0], st_src, src_slot=int(src_slot))
        pos_val = int(self.slot_pos[int(src_slot)].item())
        single_engine.slot_pos[0] = pos_val
        single_engine.cur_pos = pos_val

    @torch.no_grad()
    def advance_single_tokens(self, token_ids: torch.Tensor | list[int] | tuple[int, ...], *, chunk_size: int = 8) -> torch.Tensor:
        """Feed continuation tokens `[1, S]` or `[S]` into a `batch_size=1` engine without resetting KV."""
        if self.batch_size != 1:
            raise ValueError("advance_single_tokens requires batch_size == 1")
        if not isinstance(token_ids, torch.Tensor):
            token_ids = torch.tensor(list(token_ids), dtype=torch.long, device=self.device)
        else:
            token_ids = token_ids.to(device=self.device, dtype=torch.long)
        if token_ids.ndim == 1:
            toks = token_ids.unsqueeze(0)
        else:
            toks = token_ids
        if toks.shape[0] != 1 or toks.shape[1] == 0:
            raise ValueError(f"Expected non-empty [1, S] token_ids, got {tuple(toks.shape)}")
        if self.sched.mode != "standard":
            raise NotImplementedError("advance_single_tokens only supports standard mode")
        out_chunks: list[torch.Tensor] = []
        total_s = int(toks.shape[1])
        for start in range(0, total_s, max(1, int(chunk_size))):
            chunk = toks[:, start : min(total_s, start + max(1, int(chunk_size)))]
            b, s = chunk.shape
            pos0 = int(self.slot_pos[0].item())
            pos_t = torch.arange(pos0, pos0 + s, device=self.device, dtype=torch.int32)[None]
            hidden = self.backbone.embed_tokens(chunk)
            dtype = hidden.dtype
            block_states = hidden.new_zeros((b, s, 0, hidden.shape[-1]))
            prelude, prelude_blocks = None, None
            bank_off = 0
            core_entry = None
            for v in self.visits:
                v_idx = int(v["visit_idx"])
                st = self.visit_states[v_idx]
                layer = self.backbone.layers[int(v["layer_idx"])]
                phase = v["phase"]
                p = int(v["pass_idx"])
                lop = v["loop_op"]
                if self.backbone.has_loop and v_idx == self.backbone.loop_core_start:
                    prelude, prelude_blocks = hidden, block_states
                    core_entry = hidden
                    if str(self.backbone.loop_controller) == "cross_pass":
                        bank_off = prelude_blocks.shape[-2] + (1 if layer.is_block_boundary else 0)
                lctx = None
                if phase == "cross_pass" and p > 0:
                    if v["layer_idx"] == self.backbone.loop_core_start:
                        bank, bank_out = block_states[..., bank_off:, :].contiguous(), hidden
                        hidden, block_states = prelude, prelude_blocks
                        self._cross_pass_bank = (bank, bank_out)
                    bank, bank_out = self._cross_pass_bank
                    lctx = (lop, lop.msg_query(bank, bank_out))
                elif phase == "gated_loop" and p > 0 and lop is not None:
                    hidden = lop(hidden, core_entry)
                block_residual = hidden
                fb = dtype == torch.bfloat16
                if layer.is_full:
                    q_h, k_h, v_h = (
                        (hidden, hidden, hidden)
                        if layer.attention_input is None
                        else layer.attention_input(block_states, hidden)
                    )
                    if lctx is not None:
                        cs, ms = lctx[0].controllers, lctx[1]
                        q_h, k_h, v_h = cs[0](q_h, ms[0]), cs[1](k_h, ms[1]), cs[2](v_h, ms[2])
                    qn = layer.q_input_layernorm(q_h, force_bf16=fb)
                    kn = layer.k_input_layernorm(k_h, force_bf16=fb)
                    vn = layer.v_input_layernorm(v_h, force_bf16=fb)
                    sa = layer.self_attn
                    qp = sa.q_proj(qn).view(b, s, sa.num_heads, sa.head_dim)
                    kp = st.k_conv.step_dynamic(sa.k_sconv, sa.k_proj(kn), kn).view(b, s, sa.num_key_value_heads, sa.head_dim)
                    vp = st.v_conv.step_dynamic(sa.v_sconv, sa.v_proj(vn), vn).view(b, s, sa.num_key_value_heads, sa.head_dim)
                    q, k, v_t = sa.q_l2_clip(qp), sa.k_l2_clip(kp), sa.v_norm(vp)
                    st.append_kv(k, v_t, pos0)
                    gate = sa.gate_proj(qn)
                    q_eff, rel_bias, sinks = self._compute_full_rel_sinks(sa, qn, q, pos_t)
                    attn_raw = inkling2_decode_attention(
                        q_eff, st.k_dense, st.v_dense, rel_bias, sinks, pos_t,
                        valid_len=st.slot_kv_len, max_valid_len=st.kv_len, window=0, scale=sa.scaling,
                        num_splits=int(self.sched.num_kv_splits),
                    ).to(dtype).reshape(b, s, -1)
                    attn_out = sa._finish_gated(attn_raw, gate, b, s, dtype)
                else:
                    h_in = hidden if layer.attention_input is None else layer.attention_input(block_states, hidden)
                    if lctx is not None:
                        cs, ms = lctx[0].controllers, lctx[1]
                        qh = layer.input_layernorm(cs[0](h_in, ms[0]), force_bf16=fb)
                        kh = layer.input_layernorm(cs[1](h_in, ms[1]), force_bf16=fb)
                        vh = layer.input_layernorm(cs[2](h_in, ms[2]), force_bf16=fb)
                    else:
                        qh = kh = vh = layer.input_layernorm(h_in, force_bf16=fb)
                    sa = layer.self_attn
                    qp = sa.q_proj(qh).view(b, s, sa.num_heads, sa.head_dim)
                    kp = st.k_conv.step_static(sa.k_sconv, sa.k_proj(kh)).view(b, s, sa.num_key_value_heads, sa.head_dim)
                    vp = st.v_conv.step_static(sa.v_sconv, sa.v_proj(vh)).view(b, s, sa.num_key_value_heads, sa.head_dim)
                    q, k, v_t = sa.q_l2_clip(qp), sa.k_l2_clip(kp), sa.v_norm(vp)
                    st.append_kv(k, v_t, pos0)
                    gate = sa.gate_proj(qh)
                    qr = sa.rel_l2_clip(sa.r_proj(qh).view(b, s, sa.num_heads, -1))
                    rel_bias = (qr.float() @ sa.rel_logits_proj.proj.float()).to(q.dtype)
                    sinks = sa.sink_proj(qh).float()
                    attn_raw = inkling2_decode_attention(
                        q, st.k_win, st.v_win, rel_bias, sinks, pos_t,
                        key_positions=st.kpos_win, valid_len=st.slot_kv_len.clamp(max=st.win_cap),
                        max_valid_len=st.win_len,
                        window=int(sa.sliding_window), scale=sa.scaling, num_splits=1,
                    ).to(dtype).reshape(b, s, -1)
                    attn_out = sa._finish_gated(attn_raw, gate, b, s, dtype)
                pa = st.post_attn_conv.step_static(layer.post_attention_convolution, attn_out)
                if layer.is_block_boundary:
                    bs_local = torch.cat((block_states, block_residual.unsqueeze(-2)), dim=-2)
                    hidden_mid = pa
                else:
                    bs_local = block_states
                    hidden_mid = (block_residual.float() + pa.float()).to(dtype)
                m_h = layer.mlp_input(bs_local, hidden_mid)
                if lctx is not None:
                    m_h = lctx[0].controllers[3](m_h, lctx[1][3])
                mlp_out = layer.mlp(layer.post_attention_layernorm(m_h, force_bf16=fb))
                hidden = (hidden_mid.float() + st.post_mlp_conv.step_static(layer.post_mlp_convolution, mlp_out).float()).to(dtype)
                if layer.is_block_boundary:
                    block_states = bs_local
                    if self.backbone.has_loop and block_states.shape[-2] > 7:
                        block_states = block_states[..., -7:, :].contiguous()
            hidden = self.backbone.final_input(block_states, hidden)
            hidden = self.backbone.norm(hidden).to(dtype)
            self.slot_pos[0] = pos0 + s
            self.cur_pos = pos0 + s
            out_chunks.append(self.model._softcapped_logits(hidden))
        return torch.cat(out_chunks, dim=1)

    @torch.no_grad()
    def _decode_step_eager(
        self,
        token_ids: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        graph_capture: bool = False,
    ) -> torch.Tensor:
        """Execute a single autoregressive decode step (`[B, 1] -> [B, 1, valid_vocab]`)."""
        b, s = token_ids.shape
        if b != self.batch_size or s != 1:
            raise ValueError(f"Expected [batch_size={self.batch_size}, 1], got {tuple(token_ids.shape)}")
        act = active_mask
        pos_vec = self.slot_pos
        pos_upper = max(0, int(self.sched.max_seq_len) - 1) if graph_capture else int(self.cur_pos)
        pos_t = pos_vec.unsqueeze(1)
        hidden = self.backbone.embed_tokens(token_ids)
        dtype = hidden.dtype
        block_states = hidden.new_zeros((b, 1, 0, hidden.shape[-1]))
        prelude, prelude_blocks = None, None
        bank_off = 0
        core_entry = None
        main_stream = None if graph_capture else (torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None)

        for v in self.visits:
            v_idx = int(v["visit_idx"])
            st = self.visit_states[v_idx]
            layer = self.backbone.layers[int(v["layer_idx"])]
            phase = v["phase"]
            p = int(v["pass_idx"])
            lop = v["loop_op"]

            if self.backbone.has_loop and v_idx == self.backbone.loop_core_start:
                prelude, prelude_blocks = hidden, block_states
                core_entry = hidden
                if str(self.backbone.loop_controller) == "cross_pass":
                    bank_off = prelude_blocks.shape[-2] + (1 if layer.is_block_boundary else 0)

            lctx = None
            if phase == "cross_pass" and p > 0:
                if v["layer_idx"] == self.backbone.loop_core_start:
                    bank, bank_out = block_states[..., bank_off:, :].contiguous(), hidden
                    hidden, block_states = prelude, prelude_blocks
                    self._cross_pass_bank = (bank, bank_out)
                bank, bank_out = self._cross_pass_bank
                lctx = (lop, lop.msg_query(bank, bank_out))
            elif phase == "gated_loop" and p > 0 and lop is not None:
                hidden = lop(hidden, core_entry)

            block_residual = hidden
            fb = dtype == torch.bfloat16

            if layer.is_full:
                q_h, k_h, v_h = (
                    (hidden, hidden, hidden)
                    if layer.attention_input is None
                    else layer.attention_input(block_states, hidden)
                )
                if lctx is not None:
                    cs, ms = lctx[0].controllers, lctx[1]
                    q_h, k_h, v_h = cs[0](q_h, ms[0]), cs[1](k_h, ms[1]), cs[2](v_h, ms[2])
                qn = layer.q_input_layernorm(q_h, force_bf16=fb)
                kn = layer.k_input_layernorm(k_h, force_bf16=fb)
                vn = layer.v_input_layernorm(v_h, force_bf16=fb)
                sa = layer.self_attn
                qp = sa.q_proj(qn).view(b, 1, sa.num_heads, sa.head_dim)
                kp = st.k_conv.step_dynamic(sa.k_sconv, sa.k_proj(kn), kn, active_mask=act).view(b, 1, sa.num_key_value_heads, sa.head_dim)
                vp = st.v_conv.step_dynamic(sa.v_sconv, sa.v_proj(vn), vn, active_mask=act).view(b, 1, sa.num_key_value_heads, sa.head_dim)
                q, k, v_t = sa.q_l2_clip(qp), sa.k_l2_clip(kp), sa.v_norm(vp)
                st.append_kv_ragged(k, v_t, pos_vec, active_mask=act, pos_upper=pos_upper)
                gate = sa.gate_proj(qn)
                q_eff, rel_bias, sinks = self._compute_full_rel_sinks(
                    sa, qn, q, pos_t, pos_upper=pos_upper, branchless_tau=graph_capture
                )

                if self.sched.disable_async_target_attention and st.is_async:
                    attn_out = sa._finish_gated(st.zero_attn_raw, gate, b, 1, dtype)
                elif not st.is_async or st.token_shift == 0:
                    # Synchronous attention (standard / sparse_gpu / sparse_cpu blocking)
                    if self.sched.mode == "sparse_cpu":
                        parts_u, parts_m, parts_z = [], [], []
                        if st.prefix_len > 0:
                            up, mp, zp = inkling2_decode_attention(
                                q_eff, st.k_prefix, st.v_prefix, rel_bias, None, pos_t,
                                valid_len=st.prefix_len, window=0, scale=sa.scaling,
                                num_splits=1, include_sink=False, return_lse_partials=True,
                            )
                            parts_u.append(up)
                            parts_m.append(mp)
                            parts_z.append(zp)
                        if st.win_len > 0:
                            uw, mw, zw = inkling2_decode_attention(
                                q_eff, st.k_win, st.v_win, rel_bias, None, pos_t,
                                key_positions=st.kpos_win, valid_len=st.win_len, window=int(self.cfg.sliding_window_size),
                                scale=sa.scaling, num_splits=1, include_sink=False, return_lse_partials=True,
                            )
                            parts_u.append(uw)
                            parts_m.append(mw)
                            parts_z.append(zw)
                        if st.cpu_offload is not None and st.cpu_offload.length > 0:
                            q_cpu = q_eff.detach().to("cpu", dtype=torch.float32)
                            uc, mc, zg = st.cpu_offload.search_and_attend(q_cpu, sa.scaling, self.device)
                            parts_u.append(uc)
                            parts_m.append(mc)
                            parts_z.append(zg)
                        attn_raw = merge_lse_partials_with_sink(parts_u, parts_m, parts_z, sinks=sinks).to(dtype).reshape(b, 1, -1)
                    elif self.sched.mode == "sparse_gpu":
                        attn_raw = self._sparse_gpu_decode(st, q_eff, rel_bias, sinks, pos_t).to(dtype).reshape(b, 1, -1)
                    else:
                        max_v = int(st.k_dense.shape[1]) if (graph_capture and st.k_dense is not None) else st.kv_len
                        attn_raw = inkling2_decode_attention(
                            q_eff, st.k_dense, st.v_dense, rel_bias, sinks, pos_t,
                            valid_len=st.slot_kv_len, max_valid_len=max_v, window=0, scale=sa.scaling,
                            num_splits=int(self.sched.num_kv_splits),
                        ).to(dtype).reshape(b, 1, -1)
                    attn_out = sa._finish_gated(attn_raw, gate, b, 1, dtype)
                else:
                    # Asynchronous 1/n-token shifted attention!
                    shift = st.token_shift
                    if self.sched.mode == "async_batched":
                        st.q_batch.append((q_eff, rel_bias, sinks, gate, pos_t))
                        if len(st.q_batch) == shift + 1:
                            qb = torch.cat([x[0] for x in st.q_batch], dim=1)
                            rbb = torch.cat([x[1] for x in st.q_batch], dim=1)
                            sb = torch.cat([x[2] for x in st.q_batch], dim=1)
                            gb = torch.cat([x[3] for x in st.q_batch], dim=1)
                            pb = torch.cat([x[4] for x in st.q_batch], dim=1)
                            batched_raw = inkling2_decode_attention(
                                qb, st.k_dense, st.v_dense, rbb, sb, pb,
                                valid_len=st.kv_len, window=0, scale=sa.scaling,
                                num_splits=int(self.sched.num_kv_splits),
                            ).to(dtype).reshape(b, shift + 1, -1)
                            batched_out = sa._finish_gated(batched_raw, gb, b, shift + 1, dtype)
                            for k_step in range(shift + 1):
                                st.y_queue.append(batched_out[:, k_step : k_step + 1, :])
                            st.q_batch.clear()
                        attn_out = self._resolve_async_entry(st.y_queue.popleft(), st)
                    elif self.sched.mode == "sparse_cpu" and self.sched.async_parallel:
                        # Compute GPU (prefix+window) partial now; submit CPU search to thread pool; await t-n future
                        parts_u, parts_m, parts_z = [], [], []
                        if st.prefix_len > 0:
                            up, mp, zp = inkling2_decode_attention(
                                q_eff, st.k_prefix, st.v_prefix, rel_bias, None, pos_t,
                                valid_len=st.prefix_len, window=0, scale=sa.scaling,
                                num_splits=1, include_sink=False, return_lse_partials=True,
                            )
                            parts_u.append(up)
                            parts_m.append(mp)
                            parts_z.append(zp)
                        if st.win_len > 0:
                            uw, mw, zw = inkling2_decode_attention(
                                q_eff, st.k_win, st.v_win, rel_bias, None, pos_t,
                                key_positions=st.kpos_win, valid_len=st.win_len, window=int(self.cfg.sliding_window_size),
                                scale=sa.scaling, num_splits=1, include_sink=False, return_lse_partials=True,
                            )
                            parts_u.append(uw)
                            parts_m.append(mw)
                            parts_z.append(zw)
                        if st.cpu_offload is not None and st.cpu_offload.length > 0 and self.cpu_pool is not None:
                            q_cpu = q_eff.detach().to("cpu", dtype=torch.float32)
                            fut: Future = self.cpu_pool.submit(st.cpu_offload.search_and_attend, q_cpu, sa.scaling, None)
                            st.y_queue.append(("cpu_future", fut, (parts_u, parts_m, parts_z), sinks, gate))
                        else:
                            raw_now = merge_lse_partials_with_sink(parts_u, parts_m, parts_z, sinks=sinks).to(dtype).reshape(b, 1, -1)
                            st.y_queue.append(sa._finish_gated(raw_now, gate, b, 1, dtype))
                        attn_out = self._resolve_async_entry(st.y_queue.popleft(), st)
                    elif self.sched.mode in ("async_parallel", "sparse_gpu") and self.side_stream is not None:
                        ev_ready = torch.cuda.Event()
                        ev_ready.record(main_stream)
                        with torch.cuda.stream(self.side_stream):
                            self.side_stream.wait_event(ev_ready)
                            if self.sched.mode == "sparse_gpu":
                                raw_t = self._sparse_gpu_decode(st, q_eff, rel_bias, sinks, pos_t)
                            else:
                                raw_t = inkling2_decode_attention(
                                    q_eff, st.k_dense, st.v_dense, rel_bias, sinks, pos_t,
                                    valid_len=st.kv_len, window=0, scale=sa.scaling,
                                    num_splits=int(self.sched.num_kv_splits),
                                )
                            out_t = sa._finish_gated(raw_t.to(dtype).reshape(b, 1, -1), gate, b, 1, dtype)
                            ev_done = torch.cuda.Event()
                            ev_done.record(self.side_stream)
                        st.y_queue.append(("stream", ev_done, out_t))
                        attn_out = self._resolve_async_entry(st.y_queue.popleft(), st)
                    else:
                        if self.sched.mode == "sparse_gpu":
                            raw_t = self._sparse_gpu_decode(st, q_eff, rel_bias, sinks, pos_t)
                        else:
                            raw_t = inkling2_decode_attention(
                                q_eff, st.k_dense, st.v_dense, rel_bias, sinks, pos_t,
                                valid_len=st.kv_len, window=0, scale=sa.scaling,
                                num_splits=int(self.sched.num_kv_splits),
                            )
                        st.y_queue.append(sa._finish_gated(raw_t.to(dtype).reshape(b, 1, -1), gate, b, 1, dtype))
                        attn_out = self._resolve_async_entry(st.y_queue.popleft(), st)
            else:
                h_in = hidden if layer.attention_input is None else layer.attention_input(block_states, hidden)
                if lctx is not None:
                    cs, ms = lctx[0].controllers, lctx[1]
                    qh = layer.input_layernorm(cs[0](h_in, ms[0]), force_bf16=fb)
                    kh = layer.input_layernorm(cs[1](h_in, ms[1]), force_bf16=fb)
                    vh = layer.input_layernorm(cs[2](h_in, ms[2]), force_bf16=fb)
                else:
                    qh = kh = vh = layer.input_layernorm(h_in, force_bf16=fb)
                sa = layer.self_attn
                qp = sa.q_proj(qh).view(b, 1, sa.num_heads, sa.head_dim)
                kp = st.k_conv.step_static(sa.k_sconv, sa.k_proj(kh), active_mask=act).view(b, 1, sa.num_key_value_heads, sa.head_dim)
                vp = st.v_conv.step_static(sa.v_sconv, sa.v_proj(vh), active_mask=act).view(b, 1, sa.num_key_value_heads, sa.head_dim)
                q, k, v_t = sa.q_l2_clip(qp), sa.k_l2_clip(kp), sa.v_norm(vp)
                st.append_kv_ragged(k, v_t, pos_vec, active_mask=act, pos_upper=pos_upper)
                gate = sa.gate_proj(qh)
                qr = sa.rel_l2_clip(sa.r_proj(qh).view(b, 1, sa.num_heads, -1))
                rel_bias = (qr.float() @ sa.rel_logits_proj.proj.float()).to(q.dtype)
                sinks = sa.sink_proj(qh).float()
                max_w = st.win_cap if graph_capture else st.win_len
                attn_raw = inkling2_decode_attention(
                    q, st.k_win, st.v_win, rel_bias, sinks, pos_t,
                    key_positions=st.kpos_win, valid_len=st.slot_kv_len.clamp(max=st.win_cap),
                    max_valid_len=max_w,
                    window=int(sa.sliding_window), scale=sa.scaling,
                    num_splits=1,
                ).to(dtype).reshape(b, 1, -1)
                attn_out = sa._finish_gated(attn_raw, gate, b, 1, dtype)

            pa = st.post_attn_conv.step_static(layer.post_attention_convolution, attn_out, active_mask=act)
            if layer.is_block_boundary:
                bs_local = torch.cat((block_states, block_residual.unsqueeze(-2)), dim=-2)
                hidden_mid = pa
            else:
                bs_local = block_states
                hidden_mid = (block_residual.float() + pa.float()).to(dtype)
            m_h = layer.mlp_input(bs_local, hidden_mid)
            if lctx is not None:
                m_h = lctx[0].controllers[3](m_h, lctx[1][3])
            mlp_out = layer.mlp(layer.post_attention_layernorm(m_h, force_bf16=fb))
            hidden = (hidden_mid.float() + st.post_mlp_conv.step_static(layer.post_mlp_convolution, mlp_out, active_mask=act).float()).to(dtype)
            if layer.is_block_boundary:
                block_states = bs_local
                if self.backbone.has_loop and block_states.shape[-2] > 7:
                    block_states = block_states[..., -7:, :].contiguous()

        self._cross_pass_bank = None
        hidden = self.backbone.final_input(block_states, hidden)
        hidden = self.backbone.norm(hidden).to(dtype)
        self.slot_pos.copy_((pos_vec + 1) if act is None else torch.where(act, pos_vec + 1, pos_vec))
        self.cur_pos = (pos_upper + 1) if b > 0 else 0
        return self.model._softcapped_logits(hidden)

    @torch.no_grad()
    def _ensure_decode_graph(self, tok_dtype: torch.dtype) -> None:
        if self._decode_graph is not None and self._graph_tok_buf is not None and self._graph_tok_buf.dtype == tok_dtype:
            return
        self.invalidate_cuda_graph()
        self._graph_tok_buf = torch.zeros((self.batch_size, 1), device=self.device, dtype=tok_dtype)
        # Keep active_mask all-False during warmup and graph capture so live prefilled KV/conv state is untouched.
        self._graph_act_buf = torch.zeros((self.batch_size,), device=self.device, dtype=torch.bool)
        saved_cur = self.cur_pos
        saved_state = [(st.kv_len, st.win_len) for st in self.visit_states]
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(cap_stream), torch.no_grad():
                for _ in range(2):
                    _ = self._decode_step_eager(self._graph_tok_buf, active_mask=self._graph_act_buf, graph_capture=True)
            torch.cuda.current_stream(self.device).wait_stream(cap_stream)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream), torch.no_grad():
                self._graph_out_buf = self._decode_step_eager(
                    self._graph_tok_buf, active_mask=self._graph_act_buf, graph_capture=True
                )
            torch.cuda.current_stream(self.device).wait_stream(cap_stream)
            self._decode_graph = g
        finally:
            self.cur_pos = saved_cur
            for st, (kv_l, win_l) in zip(self.visit_states, saved_state, strict=True):
                st.kv_len = kv_l
                st.win_len = win_l

    @torch.no_grad()
    def decode_step(self, token_ids: torch.Tensor, *, active_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Execute a single autoregressive decode step (`[B, 1] -> [B, 1, valid_vocab]`)."""
        b, s = token_ids.shape
        if b != self.batch_size or s != 1:
            raise ValueError(f"Expected [batch_size={self.batch_size}, 1], got {tuple(token_ids.shape)}")
        use_graph = (
            self.sched.use_cuda_graph
            and self.device.type == "cuda"
            and self.sched.mode == "standard"
            and self.batch_size >= 2
            and not torch.is_grad_enabled()
            and self.cur_pos < int(self.sched.max_seq_len)
        )
        if not use_graph:
            return self._decode_step_eager(token_ids, active_mask=active_mask, graph_capture=False)

        self._ensure_decode_graph(token_ids.dtype)
        assert self._decode_graph is not None
        assert self._graph_tok_buf is not None and self._graph_act_buf is not None and self._graph_out_buf is not None
        self._graph_tok_buf.copy_(token_ids)
        if active_mask is None:
            self._graph_act_buf.fill_(True)
        else:
            self._graph_act_buf.copy_(active_mask)
        self._decode_graph.replay()
        self.cur_pos = min(int(self.sched.max_seq_len), self.cur_pos + 1)
        for st in self.visit_states:
            if st.is_full:
                st.kv_len = min(int(st.k_dense.shape[1]), max(st.kv_len, self.cur_pos))
            else:
                st.kv_len = max(st.kv_len, self.cur_pos)
                st.win_len = min(st.win_cap, st.kv_len)
        return self._graph_out_buf


__all__ = [
    "DecodeScheduleConfig",
    "HostKVOffloadBuffer",
    "Inkling2DecodeEngine",
]