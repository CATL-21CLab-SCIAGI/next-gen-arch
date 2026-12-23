"""Document-local Current and Successor History reads over key-channel DeltaNet."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from archlab.architectures.tilelang_attention import reference_normal, tilelang_attention
from archlab.architectures.tilelang_delta import tilelang_kda_attention


def _unit_key(x: torch.Tensor) -> torch.Tensor:
    wide = x if x.dtype == torch.float64 else x.float()
    return (wide * (wide.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


def _causal_conv4(x: torch.Tensor, weight: torch.Tensor, doc_id: torch.Tensor | None) -> torch.Tensor:
    """Four depthwise taps in convolution order, with no reads across document starts."""
    wide = x if x.dtype == torch.float64 else x.float()
    taps = weight.to(wide.dtype)
    output = wide * taps[:, 3]
    for lag in range(1, min(x.shape[1], 4)):
        past = wide[:, :-lag]
        if doc_id is not None:
            past = past * (doc_id[:, :-lag] == doc_id[:, lag:]).unsqueeze(-1)
        output = output + F.pad(past * taps[:, 3 - lag], (0, 0, lag, 0))
    return F.silu(output.to(x.dtype))


def successor_history(
    lookup: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    doc_id: torch.Tensor | None,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match each preceding key and return the attention-weighted keys and values of its successors."""
    batch, length, _, head_dim = lookup.shape
    if window < 1:
        raise ValueError("History window must be positive")
    if length <= 2:
        return torch.zeros_like(keys), torch.zeros_like(values)
    if doc_id is None:
        doc_id = torch.zeros((batch, length), device=lookup.device, dtype=torch.int32)

    # At key column i+2, store predecessor i and target i+1. Standard
    # inclusive causal attention at query t then reads predecessors at most t-2.
    valid = F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False)
    history_docs = (2 * doc_id + valid).to(torch.int32).contiguous()
    predecessor = F.pad(keys[:, :-2], (0, 0, 0, 0, 2, 0)).contiguous()
    scale = 2 * math.sqrt(head_dim)

    def read(target: torch.Tensor) -> torch.Tensor:
        successor = F.pad(target[:, 1:-1], (0, 0, 0, 0, 2, 0)).contiguous()
        if lookup.is_cuda:
            result = tilelang_attention(
                lookup, predecessor, successor, scaling=scale, long_window=window,
                normal_kernel="gqa", doc_id=history_docs,
            )
        else:
            wide = lookup if lookup.dtype == torch.float64 else lookup.float()
            result = reference_normal(
                wide, predecessor.to(wide.dtype), successor.to(wide.dtype), window, scale, doc_id=history_docs,
            )
        return (result * valid[..., None, None]).to(target.dtype)

    return read(keys), read(values)


class ReadCalibratedKDA(nn.Module):
    """Four-head KDA with Current and S96 History as in TrainNova #540.

    The enclosing block supplies RMS-normalized input. Timeline and document
    boundaries reset on every visit. The TileLang path uses the unit-key
    post-write identity, with the normal BF16 rounding of stored addresses.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        heads: int = 4,
        head_dim: int = 128,
        history_rank: int = 96,
        first_history_window: int = 4096,
        repeat_history_window: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not 0 < history_rank <= hidden_size or min(heads, head_dim, first_history_window, repeat_history_window) < 1:
            raise ValueError("invalid Current/History KDA dimensions or windows")
        self.hidden_size = hidden_size
        self.heads, self.head_dim, self.history_rank = heads, head_dim, history_rank
        self.first_history_window, self.repeat_history_window = first_history_window, repeat_history_window
        self.eps = eps
        channels = heads * head_dim
        self.q_proj = nn.Linear(hidden_size, channels, bias=False)
        self.k_proj = nn.Linear(hidden_size, channels, bias=False)
        self.v_proj = nn.Linear(hidden_size, channels, bias=False)
        self.q_conv = nn.Parameter(torch.empty(channels, 4))
        self.k_conv = nn.Parameter(torch.empty(channels, 4))
        self.v_conv = nn.Parameter(torch.empty(channels, 4))
        self.f_proj = nn.Sequential(nn.Linear(hidden_size, head_dim, bias=False), nn.Linear(head_dim, channels, bias=False))
        self.g_proj = nn.Sequential(nn.Linear(hidden_size, head_dim, bias=False), nn.Linear(head_dim, channels, bias=True))
        self.b_proj = nn.Linear(hidden_size, heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(heads))
        self.dt_bias = nn.Parameter(torch.empty(heads, head_dim))
        self.current_gate = nn.Parameter(torch.empty(heads, hidden_size))
        self.current_bias = nn.Parameter(torch.empty(heads))
        self.affinity_gate = nn.Parameter(torch.empty(heads))
        self.history_basis = nn.Parameter(torch.empty(history_rank, hidden_size))
        self.history_gain = nn.Parameter(torch.empty(heads))
        self.output_norm = nn.Parameter(torch.empty(head_dim))
        self.o_proj = nn.Linear(channels, hidden_size, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Restore the independent S96 basis and identity read gates."""
        def samples(parameter):
            return torch.empty(parameter.shape, dtype=torch.float32, device="cpu")

        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.copy_(samples(module.weight).normal_(std=0.02, generator=generator))
                if module.bias is not None:
                    module.bias.zero_()
        for conv in (self.q_conv, self.k_conv, self.v_conv):
            conv.copy_(samples(conv).normal_(std=0.02, generator=generator))
        self.A_log.copy_(samples(self.A_log).uniform_(1.0, 16.0, generator=generator).log())
        dt = samples(self.dt_bias).uniform_(math.log(0.001), math.log(0.1), generator=generator).exp()
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.output_norm.fill_(1.0)
        for param in (self.current_gate, self.current_bias, self.affinity_gate, self.history_gain):
            param.zero_()
        basis_rng = torch.Generator(device="cpu").manual_seed(353037)
        basis, _ = torch.linalg.qr(torch.randn(self.hidden_size, self.history_rank, device="cpu", generator=basis_rng))
        self.history_basis.copy_(basis.T)
        for param in (self.A_log, self.dt_bias, self.current_bias, self.affinity_gate, self.history_gain, self.output_norm):
            param._no_weight_decay = True

    def _project(
        self,
        x: torch.Tensor,
        linear: nn.Linear,
        conv: torch.Tensor,
        doc_id: torch.Tensor | None,
    ) -> torch.Tensor:
        return _causal_conv4(linear(x), conv, doc_id).unflatten(-1, (self.heads, self.head_dim))

    def _read(self, x: torch.Tensor, doc_id: torch.Tensor | None, window: int) -> torch.Tensor:
        query = _unit_key(self._project(x, self.q_proj, self.q_conv, doc_id))
        key = _unit_key(self._project(x, self.k_proj, self.k_conv, doc_id))
        value = self._project(x, self.v_proj, self.v_conv, doc_id)
        wide_dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        beta = self.b_proj(x).to(wide_dtype).sigmoid().to(value.dtype)
        raw_decay = self.f_proj(x).reshape_as(query).to(wide_dtype)
        decay = -self.A_log.to(wide_dtype).exp()[:, None] * F.softplus(raw_decay + self.dt_bias.to(wide_dtype))
        affinity = (query.to(wide_dtype) * key.to(wide_dtype)).sum(-1)
        gamma = (
            F.linear(x, self.current_gate, self.current_bias).to(wide_dtype) + self.affinity_gate.to(wide_dtype) * affinity
        ).tanh().unsqueeze(-1)
        coded = F.linear(x, self.history_basis)
        reconstructed = F.linear(coded, self.history_basis.T) * math.sqrt(self.hidden_size / self.history_rank)
        history_keys = _unit_key(self._project(reconstructed, self.k_proj, self.k_conv, doc_id))
        history_values = self._project(reconstructed, self.v_proj, self.v_conv, doc_id)
        recovered_key, recovered_value = successor_history(key, history_keys, history_values, doc_id, window)
        eta = self.history_gain.to(wide_dtype).tanh().view(1, 1, self.heads, 1)
        scale = self.head_dim**-0.5

        # For a unit write key, the post-write prediction residual equals the
        # pre-write residual multiplied by (1 - beta). One corrected query
        # therefore obtains both calibrated reads from the original state.
        beta_wide = beta.to(wide_dtype).unsqueeze(-1)
        key_norm_squared = key.to(wide_dtype).square().sum(-1, keepdim=True)
        numerator = 1 - beta_wide
        denominator = numerator + beta_wide * (1 - key_norm_squared)
        stable = denominator > numerator * 0.5
        correction = numerator / torch.where(stable, denominator, torch.ones_like(denominator))
        correction = torch.where(stable, correction, torch.ones_like(correction))
        gamma = gamma * torch.where(numerator > 0, correction, torch.zeros_like(correction))
        effective_query = (query.to(wide_dtype) - gamma * key - eta * recovered_key).to(query.dtype)
        read = tilelang_kda_attention(
            effective_query, key, value, decay, beta, scale=scale, doc_id=doc_id, normalize_qk=False,
        )
        return (read.to(wide_dtype) + scale * (gamma * value + eta * recovered_value)).to(value.dtype)

    def forward(
        self, hidden: torch.Tensor, doc_id: torch.Tensor | None = None, *, visit_idx: int = 0,
    ) -> torch.Tensor:
        window = self.first_history_window if visit_idx == 0 else self.repeat_history_window
        if self.training and torch.is_grad_enabled():
            read = checkpoint(self._read, hidden, doc_id, window, use_reentrant=False, preserve_rng_state=False)
        else:
            read = self._read(hidden, doc_id, window)
        wide_dtype = torch.float64 if read.dtype == torch.float64 else torch.float32
        normalized = F.rms_norm(read, (self.head_dim,), self.output_norm, self.eps)
        gate = self.g_proj(hidden).reshape_as(read).to(wide_dtype).sigmoid()
        return self.o_proj((normalized.to(wide_dtype) * gate).to(read.dtype).flatten(-2))

    def useful_flops_per_token(self, sequence: int, *, visit_idx: int, backward: bool = True) -> float:
        """Dense sequence upper bound, before actual document clipping."""
        length = max(0, sequence - 2)
        window = min(length, self.first_history_window if visit_idx == 0 else self.repeat_history_window)
        pairs = length * window - window * (window - 1) // 2
        channels = self.heads * self.head_dim
        matrix_weights = sum(module.weight.numel() for module in self.modules() if isinstance(module, nn.Linear))
        matrix_weights += self.k_proj.weight.numel() + self.v_proj.weight.numel()
        matrix_weights += self.current_gate.numel() + 2 * self.history_basis.numel()
        conv_and_kda = 2 * (5 * channels * 4 + 3 * self.heads * self.head_dim**2)
        history = 8 * channels * pairs / max(1, sequence)
        return (3 if backward else 1) * (2 * matrix_weights + conv_and_kda + history)
