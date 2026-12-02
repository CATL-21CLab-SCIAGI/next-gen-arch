"""HeadwiseMuon and FP32-master optimizers (`MasterAdamW`, `MasterHeadwiseMuon`) with EP-aware clipping."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn

from archlab.architectures.tilelang_ops import tl_multi_tensor_cast
from archlab.architectures.tilelang_quant import bump_optim_step_version

_EXCLUDED_MUON_SUBSTRINGS = (
    "embed",
    "lm_head",
    "router",
    "shared_head",
    "mtp_head",
    "matrix_stream",
    "visit_gains",
    "edc",
    "ctrl_",
    "loop_gate",
    "pool_gate",
    "mhc",
    "triadic_",
    "short_kv_delta",
    "norm",
    "bias",
    "scale",
    "score_correction",
)


def orthogonalized_direction(gradient: torch.Tensor) -> torch.Tensor:
    """Eight fast Newton-Schulz steps and two stabilization steps per matrix."""
    if gradient.ndim < 2 or gradient.dtype != torch.float32:
        raise ValueError("complete FP32 matrices are required")
    transpose = gradient.shape[-2] > gradient.shape[-1]
    x = gradient.mT if transpose else gradient
    norm = x.norm(dim=(-2, -1), keepdim=True)
    # Guard exact zero without adding an epsilon that changes nonzero updates.
    x = x / torch.where(norm > 0, norm, torch.ones_like(norm))
    for a, b, c in [(3.4445, -4.775, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2:
        xx = x @ x.mT
        x = a * x + (b * xx + c * (xx @ xx)) @ x
    return x.mT if transpose else x


class HeadwiseMuon(torch.optim.Optimizer):
    """Muon optimizer where group `head_dim` selects consecutive row blocks (`None` = full matrix)."""

    def __init__(self, params, lr: float = 1e-5, momentum: float = 0.95, weight_decay: float = 0.1, update_rms: float = 0.18):
        values = (lr, momentum, weight_decay, update_rms)
        if any(not math.isfinite(x) for x in values) or lr < 0 or not 0 <= momentum < 1 or weight_decay < 0 or update_rms <= 0:
            raise ValueError("invalid Muon hyperparameters")
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, weight_decay=weight_decay, update_rms=update_rms, head_dim=None),
        )
        seen: set[int] = set()
        for group in self.param_groups:
            for p in group["params"]:
                if id(p) in seen or p.ndim not in (2, 3) or p.dtype != torch.float32 or not p.requires_grad:
                    raise ValueError("unique trainable complete FP32 matrix parameters are required")
                if hasattr(p, "to_local"):
                    raise ValueError("orthogonalizing distributed shards is not supported")
                seen.add(id(p))
                head_dim = group["head_dim"]
                if p.ndim == 3 and head_dim is not None:
                    raise ValueError("head_dim is only supported for 2D matrices")
                if head_dim is not None and (type(head_dim) is not int or head_dim < 1 or p.shape[0] % head_dim):
                    raise ValueError("head_dim must divide matrix rows")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse or p.grad.dtype != torch.float32:
                    raise ValueError("dense globally reduced FP32 gradients are required")
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                m = state["momentum_buffer"]
                m.mul_(group["momentum"]).add_(p.grad)
                direction = p.grad + group["momentum"] * m
                head_dim = group["head_dim"]
                matrices = direction if head_dim is None else direction.unflatten(0, (-1, head_dim))
                update = orthogonalized_direction(matrices)
                scale = group["update_rms"] * math.sqrt(max(matrices.shape[-2:]))
                p.mul_(1.0 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape_as(p), alpha=-group["lr"] * scale)
        return loss


def _extract_parameters(target) -> list[nn.Parameter]:
    if isinstance(target, nn.Module):
        return [p for p in target.parameters() if p.requires_grad]
    return [p for p in target if p.requires_grad]


def _extract_named_parameters(target) -> list[tuple[str, nn.Parameter]]:
    if isinstance(target, nn.Module):
        return [(name, p) for name, p in target.named_parameters() if p.requires_grad]
    return [(f"param_{idx}", p) for idx, p in enumerate(target) if p.requires_grad]


def _cast_grads_to_masters(parameters: list[nn.Parameter], masters: list[nn.Parameter], grad_buffers: list[torch.Tensor]) -> None:
    cast_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    dst_grads: list[torch.Tensor] = []
    src_grads: list[torch.Tensor] = []
    kept: list[torch.Tensor] = []
    for p, master, buf in zip(parameters, masters, grad_buffers, strict=True):
        if p.grad is None:
            master.grad = None
            continue
        master.grad = buf
        g = p.grad
        if g.is_cuda and g.dtype == torch.bfloat16 and buf.dtype == torch.float32:
            if not g.is_contiguous():
                g = g.contiguous()
                kept.append(g)
            cast_pairs.append((g, buf))
        else:
            dst_grads.append(buf)
            src_grads.append(g)
    if cast_pairs:
        tl_multi_tensor_cast(cast_pairs, to_fp32=True)
    if dst_grads:
        torch._foreach_copy_(dst_grads, src_grads)


@torch.no_grad()
def _cast_masters_to_params(
    bf16_pairs: list[tuple[nn.Parameter, nn.Parameter]],
    fp32_pairs: list[tuple[nn.Parameter, nn.Parameter]],
) -> None:
    if bf16_pairs:
        tl_multi_tensor_cast(bf16_pairs, to_fp32=False)
    if fp32_pairs:
        torch._foreach_copy_([p for _, p in fp32_pairs], [m for m, _ in fp32_pairs])


def _clip_master_grads(
    parameters: list[nn.Parameter],
    masters: list[nn.Parameter],
    *,
    has_ep: bool,
    grad_clip: float,
) -> torch.Tensor:
    active_masters = [m for m in masters if m.grad is not None]
    if not active_masters:
        dev = masters[0].device if masters else torch.device("cpu")
        return torch.zeros((), device=dev, dtype=torch.float32)
    active_grads = [m.grad for m in active_masters]
    if has_ep and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dev = active_masters[0].device
        ep_g = [m.grad for p, m in zip(parameters, masters, strict=True) if m.grad is not None and getattr(p, "_is_ep_expert", False)]
        rep_g = [m.grad for p, m in zip(parameters, masters, strict=True) if m.grad is not None and not getattr(p, "_is_ep_expert", False)]
        ep_sq = torch.stack(torch._foreach_norm(ep_g, 2.0)).double().pow(2).sum() if ep_g else torch.zeros((), device=dev, dtype=torch.float64)
        rep_sq = torch.stack(torch._foreach_norm(rep_g, 2.0)).double().pow(2).sum() if rep_g else torch.zeros((), device=dev, dtype=torch.float64)
        dist.all_reduce(ep_sq, op=dist.ReduceOp.SUM)
        norm = torch.sqrt(rep_sq + ep_sq).float()
        if not torch.isfinite(norm):
            raise RuntimeError(f"Non-finite gradient norm in master optimizer: {norm.item()}")
        if grad_clip > 0.0:
            clip_coef = float((grad_clip / norm.clamp_min(1e-6)).clamp(max=1.0).item())
            if clip_coef < 1.0:
                torch._foreach_mul_(active_grads, clip_coef)
        return norm
    if grad_clip > 0.0:
        return torch.nn.utils.clip_grad_norm_(active_masters, grad_clip, error_if_nonfinite=True)
    norms = torch.stack(torch._foreach_norm(active_grads, 2.0))
    norm = norms.norm(2.0).float()
    if not torch.isfinite(norm):
        raise RuntimeError(f"Non-finite gradient norm in master optimizer: {norm.item()}")
    return norm


class MasterAdamW:
    """FP32 master-weight AdamW with bulk BF16<->FP32 casting and EP-aware norm clipping."""

    def __init__(
        self,
        model_or_params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        *,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        grad_clip: float = 1.0,
    ):
        self.parameters = _extract_parameters(model_or_params)
        self.grad_clip = float(grad_clip)
        self._has_ep = any(getattr(p, "_is_ep_expert", False) for p in self.parameters)
        self.masters = [nn.Parameter(p.detach().float().clone()) for p in self.parameters]
        self.grad_buffers = [torch.empty_like(m) for m in self.masters]
        self._bf16_pairs = [
            (m, p) for m, p in zip(self.masters, self.parameters, strict=True) if p.is_cuda and p.dtype == torch.bfloat16
        ]
        self._fp32_pairs = [
            (m, p) for m, p in zip(self.masters, self.parameters, strict=True) if not (p.is_cuda and p.dtype == torch.bfloat16)
        ]
        use_fused = bool(self.masters) and all(m.is_cuda for m in self.masters)
        no_decay = [m for p, m in zip(self.parameters, self.masters, strict=True) if getattr(p, "_no_weight_decay", False)]
        decay = [m for p, m in zip(self.parameters, self.masters, strict=True) if not getattr(p, "_no_weight_decay", False)]
        adam_groups = []
        if decay:
            adam_groups.append({"params": decay, "weight_decay": float(weight_decay)})
        if no_decay:
            adam_groups.append({"params": no_decay, "weight_decay": 0.0})
        self.optimizer = torch.optim.AdamW(
            adam_groups or self.masters,
            lr=float(lr),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
            fused=use_fused,
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    @torch.no_grad()
    def step(self, lr: float | None = None) -> torch.Tensor:
        if lr is not None:
            self.set_lr(lr)
        _cast_grads_to_masters(self.parameters, self.masters, self.grad_buffers)
        norm = _clip_master_grads(self.parameters, self.masters, has_ep=self._has_ep, grad_clip=self.grad_clip)
        self.optimizer.step()
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        bump_optim_step_version()
        return norm

    def state_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "masters": [m.detach().cpu() for m in self.masters],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, object]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        for m, value in zip(self.masters, state["masters"], strict=True):
            m.data.copy_(value.to(device=m.device, dtype=m.dtype))
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        bump_optim_step_version()


def _should_use_muon(name: str, param: nn.Parameter, *, muon_experts: bool) -> bool:
    is_ep = getattr(param, "_is_ep_expert", False)
    if is_ep:
        return bool(muon_experts and param.ndim in (2, 3) and min(param.shape[-2:]) >= 64)
    if param.ndim != 2 or min(param.shape) < 64:
        return False
    lowered = name.lower()
    return not any(tok in lowered for tok in _EXCLUDED_MUON_SUBSTRINGS)


def _attention_head_dim(name: str, param: nn.Parameter, attn_head_dim: int | None) -> int | None:
    if attn_head_dim is None or param.ndim != 2 or type(attn_head_dim) is not int or attn_head_dim < 1:
        return None
    lowered = name.lower()
    if not any(tag in lowered for tag in ("qkv_proj", "q_proj", "k_proj", "v_proj")):
        return None
    if param.shape[0] % attn_head_dim == 0 and param.shape[0] >= 2 * attn_head_dim:
        return attn_head_dim
    return None


class MasterHeadwiseMuon:
    """Hybrid FP32-master optimizer: HeadwiseMuon on trunk 2D matrices + AdamW on embeddings/heads/scalars."""

    def __init__(
        self,
        model_or_named_params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        *,
        muon_lr: float | None = None,
        momentum: float = 0.95,
        update_rms: float = 0.18,
        muon_experts: bool = False,
        head_dim: int | None = None,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        grad_clip: float = 1.0,
    ):
        named = _extract_named_parameters(model_or_named_params)
        if head_dim is None and isinstance(model_or_named_params, nn.Module):
            cfg = getattr(model_or_named_params, "config", None)
            if cfg is not None:
                cand = getattr(cfg, "head_dim", None)
                if type(cand) is int and cand > 0:
                    head_dim = cand
        self.grad_clip = float(grad_clip)
        self.adam_lr = float(lr)
        self.muon_lr = float(lr if muon_lr is None else muon_lr)
        self._muon_lr_ratio = (self.muon_lr / self.adam_lr) if self.adam_lr > 0.0 else 1.0
        self.parameters = [p for _, p in named]
        self._has_ep = any(getattr(p, "_is_ep_expert", False) for p in self.parameters)
        self.masters = [nn.Parameter(p.detach().float().clone()) for p in self.parameters]
        self.grad_buffers = [torch.empty_like(m) for m in self.masters]
        self._bf16_pairs = [
            (m, p) for m, p in zip(self.masters, self.parameters, strict=True) if p.is_cuda and p.dtype == torch.bfloat16
        ]
        self._fp32_pairs = [
            (m, p) for m, p in zip(self.masters, self.parameters, strict=True) if not (p.is_cuda and p.dtype == torch.bfloat16)
        ]

        muon_headwise: list[nn.Parameter] = []
        muon_full: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_no_decay: list[nn.Parameter] = []
        self._headwise_names: list[str] = []
        self._full_muon_names: list[str] = []
        self._adam_names: list[str] = []

        for (name, p), master in zip(named, self.masters, strict=True):
            if _should_use_muon(name, p, muon_experts=muon_experts) and not getattr(p, "_no_weight_decay", False):
                hd = _attention_head_dim(name, p, head_dim)
                if hd is not None:
                    muon_headwise.append(master)
                    self._headwise_names.append(name)
                else:
                    muon_full.append(master)
                    self._full_muon_names.append(name)
            else:
                if getattr(p, "_no_weight_decay", False):
                    adam_no_decay.append(master)
                else:
                    adam_decay.append(master)
                self._adam_names.append(name)

        muon_groups = []
        if muon_headwise:
            muon_groups.append(
                dict(
                    params=muon_headwise,
                    lr=self.muon_lr,
                    momentum=float(momentum),
                    weight_decay=float(weight_decay),
                    update_rms=float(update_rms),
                    head_dim=head_dim,
                )
            )
        if muon_full:
            muon_groups.append(
                dict(
                    params=muon_full,
                    lr=self.muon_lr,
                    momentum=float(momentum),
                    weight_decay=float(weight_decay),
                    update_rms=float(update_rms),
                    head_dim=None,
                )
            )
        self.muon: HeadwiseMuon | None = None
        if muon_groups:
            self.muon = HeadwiseMuon(
                muon_groups,
                lr=self.muon_lr,
                momentum=momentum,
                weight_decay=weight_decay,
                update_rms=update_rms,
            )

        self.adamw: torch.optim.AdamW | None = None
        adam_all = adam_decay + adam_no_decay
        if adam_all:
            use_fused = all(m.is_cuda for m in adam_all)
            adam_groups = []
            if adam_decay:
                adam_groups.append({"params": adam_decay, "weight_decay": float(weight_decay)})
            if adam_no_decay:
                adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0})
            self.adamw = torch.optim.AdamW(
                adam_groups,
                lr=self.adam_lr,
                betas=betas,
                eps=float(eps),
                weight_decay=float(weight_decay),
                fused=use_fused,
            )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def set_lr(self, lr: float) -> None:
        self.adam_lr = float(lr)
        self.muon_lr = float(lr) * self._muon_lr_ratio
        if self.adamw is not None:
            for group in self.adamw.param_groups:
                group["lr"] = self.adam_lr
        if self.muon is not None:
            for group in self.muon.param_groups:
                group["lr"] = self.muon_lr

    def metadata(self) -> dict[str, object]:
        return {
            "optimizer": "headwise_muon",
            "muon_headwise_tensors": len(self._headwise_names),
            "muon_full_tensors": len(self._full_muon_names),
            "adamw_tensors": len(self._adam_names),
            "muon_lr_ratio": self._muon_lr_ratio,
        }

    @torch.no_grad()
    def step(self, lr: float | None = None) -> torch.Tensor:
        if lr is not None:
            self.set_lr(lr)
        _cast_grads_to_masters(self.parameters, self.masters, self.grad_buffers)
        norm = _clip_master_grads(self.parameters, self.masters, has_ep=self._has_ep, grad_clip=self.grad_clip)
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        bump_optim_step_version()
        return norm

    def state_dict(self) -> dict[str, object]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
            "masters": [m.detach().cpu() for m in self.masters],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, object]) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if self.adamw is not None and state.get("adamw") is not None:
            self.adamw.load_state_dict(state["adamw"])
        for m, value in zip(self.masters, state["masters"], strict=True):
            m.data.copy_(value.to(device=m.device, dtype=m.dtype))
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        bump_optim_step_version()
