"""HeadwiseMuon and FP32-master optimizers (`MasterAdamW`, `MasterHeadwiseMuon`) with EP/ZeRO-1 support."""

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
    "vision_tower",
    "vision_merger",
    "vision_",
    "visual",
    "merger",
    "patch_embed",
    "class_embedding",
)

_VISION_SUBSTRINGS = ("vision_tower", "vision_merger", "vision_", "visual")


def _is_vision_param(name: str) -> bool:
    lowered = name.lower()
    return any(tok in lowered for tok in _VISION_SUBSTRINGS)


def orthogonalized_direction(gradient: torch.Tensor, *, ns_dtype: str = "fp32") -> torch.Tensor:
    """Eight fast Newton-Schulz steps and two stabilization steps per matrix.

    ``ns_dtype="bf16"`` executes the 8 fast Newton-Schulz steps in BFloat16 Tensor Cores
    before running the final 2 stabilization steps in FP32, giving a major speedup on block-scaled
    while preserving FP32 output contract.
    """
    if gradient.ndim < 2 or gradient.dtype != torch.float32:
        raise ValueError("complete FP32 matrices are required")
    if ns_dtype not in ("fp32", "bf16"):
        raise ValueError(f"unsupported ns_dtype: {ns_dtype!r}")
    transpose = gradient.shape[-2] > gradient.shape[-1]
    x = gradient.mT if transpose else gradient
    r, c = int(x.shape[-2]), int(x.shape[-1])
    if x.is_cuda and x.ndim > 2:
        flat_x = x.reshape(-1, r, c)
        b_mat = int(flat_x.shape[0])
        if b_mat > 1:
            max_batch = max(1, (128 * 1024 * 1024) // max(1, r * c))
            if b_mat > max_batch:
                out = torch.empty_like(flat_x)
                for s in range(0, b_mat, max_batch):
                    e = min(b_mat, s + max_batch)
                    out[s:e] = orthogonalized_direction(flat_x[s:e], ns_dtype=ns_dtype)
                res = out.reshape_as(x)
                return res.mT if transpose else res
    norm = x.norm(dim=(-2, -1), keepdim=True)
    # Guard exact zero without adding an epsilon that changes nonzero updates.
    x = x / torch.where(norm > 0, norm, torch.ones_like(norm))
    if ns_dtype == "bf16":
        xb = x.to(torch.bfloat16)
        if xb.ndim == 3 and xb.is_cuda:
            b_mat = int(xb.shape[0])
            xx = torch.empty((b_mat, r, r), device=xb.device, dtype=torch.bfloat16)
            xx2 = torch.empty_like(xx)
            for a, b, c_coef in [(3.4445, -4.775, 2.0315)] * 8:
                torch.bmm(xb, xb.mT, out=xx)
                torch.bmm(xx, xx, out=xx2)
                xx2.mul_(c_coef).add_(xx, alpha=b)
                xb = torch.bmm(xx2, xb).add_(xb, alpha=a)
            x = xb.float()
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                xx_f = torch.empty((b_mat, r, r), device=x.device, dtype=torch.float32)
                xx2_f = torch.empty_like(xx_f)
                for a, b, c_coef in [(2.0, -1.5, 0.5)] * 2:
                    torch.bmm(x, x.mT, out=xx_f)
                    torch.bmm(xx_f, xx_f, out=xx2_f)
                    xx2_f.mul_(c_coef).add_(xx_f, alpha=b)
                    x = torch.bmm(xx2_f, x).add_(x, alpha=a)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            for a, b, c_coef in [(3.4445, -4.775, 2.0315)] * 8:
                xx = xb @ xb.mT
                xb = a * xb + (b * xx + c_coef * (xx @ xx)) @ xb
            x = xb.float()
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if x.is_cuda else False
            if x.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = True
            try:
                for a, b, c_coef in [(2.0, -1.5, 0.5)] * 2:
                    xx = x @ x.mT
                    x = a * x + (b * xx + c_coef * (xx @ xx)) @ x
            finally:
                if x.is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    else:
        if x.ndim == 3 and x.is_cuda:
            b_mat = int(x.shape[0])
            xx = torch.empty((b_mat, r, r), device=x.device, dtype=torch.float32)
            xx2 = torch.empty_like(xx)
            for a, b, c_coef in [(3.4445, -4.775, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2:
                torch.bmm(x, x.mT, out=xx)
                torch.bmm(xx, xx, out=xx2)
                xx2.mul_(c_coef).add_(xx, alpha=b)
                x = torch.bmm(xx2, x).add_(x, alpha=a)
        else:
            for a, b, c_coef in [(3.4445, -4.775, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2:
                xx = x @ x.mT
                x = a * x + (b * xx + c_coef * (xx @ xx)) @ x
    return x.mT if transpose else x


class HeadwiseMuon(torch.optim.Optimizer):
    """Muon optimizer where group `head_dim` selects consecutive row blocks (`None` = full matrix)."""

    def __init__(
        self,
        params,
        lr: float = 1e-5,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        update_rms: float = 0.18,
        ns_dtype: str = "fp32",
    ):
        values = (lr, momentum, weight_decay, update_rms)
        if any(not math.isfinite(x) for x in values) or lr < 0 or not 0 <= momentum < 1 or weight_decay < 0 or update_rms <= 0:
            raise ValueError("invalid Muon hyperparameters")
        if ns_dtype not in ("fp32", "bf16"):
            raise ValueError(f"unsupported ns_dtype: {ns_dtype!r}")
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                update_rms=update_rms,
                head_dim=None,
                ns_dtype=ns_dtype,
            ),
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
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            weight_decay = float(group["weight_decay"])
            update_rms = float(group["update_rms"])
            head_dim = group["head_dim"]
            ns_dtype = str(group.get("ns_dtype", "fp32"))

            buckets: dict[tuple[int, ...], list[nn.Parameter]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse or p.grad.dtype != torch.float32:
                    raise ValueError("dense globally reduced FP32 gradients are required")
                buckets.setdefault(tuple(p.shape), []).append(p)

            for shape, plist in buckets.items():
                chunk_sz = (
                    max(1, (64 * 1024 * 1024) // max(1, math.prod(shape)))
                    if (len(plist) > 1 and plist[0].is_cuda)
                    else len(plist)
                )
                for start in range(0, len(plist), chunk_sz):
                    sub = plist[start : start + chunk_sz]
                    if len(sub) == 1:
                        p = sub[0]
                        state = self.state[p]
                        if not state:
                            state["momentum_buffer"] = torch.zeros_like(p)
                        m = state["momentum_buffer"]
                        m.mul_(momentum).add_(p.grad)
                        direction = p.grad + momentum * m
                        matrices = direction if head_dim is None else direction.unflatten(0, (-1, head_dim))
                        update = orthogonalized_direction(matrices, ns_dtype=ns_dtype)
                        scale = update_rms * math.sqrt(max(matrices.shape[-2:]))
                        p.mul_(1.0 - lr * weight_decay)
                        p.add_(update.reshape_as(p), alpha=-lr * scale)
                        continue

                    ms: list[torch.Tensor] = []
                    grads: list[torch.Tensor] = []
                    for p in sub:
                        state = self.state[p]
                        if not state:
                            state["momentum_buffer"] = torch.zeros_like(p)
                        ms.append(state["momentum_buffer"])
                        grads.append(p.grad)
                    torch._foreach_mul_(ms, momentum)
                    torch._foreach_add_(ms, grads)
                    dirs = torch._foreach_add(grads, ms, alpha=momentum)
                    stacked = torch.stack(dirs, dim=0)
                    matrices = stacked if head_dim is None else stacked.unflatten(1, (-1, head_dim))
                    update = orthogonalized_direction(matrices, ns_dtype=ns_dtype)
                    scale = update_rms * math.sqrt(max(matrices.shape[-2:]))
                    torch._foreach_mul_(sub, 1.0 - lr * weight_decay)
                    upd_views = list(update.reshape(len(sub), *shape).unbind(0))
                    torch._foreach_add_(sub, upd_views, alpha=-lr * scale)
        return loss


def _extract_parameters(target) -> list[nn.Parameter]:
    if isinstance(target, nn.Module):
        return [p for p in target.parameters() if p.requires_grad]
    return [p for p in target if p.requires_grad]


def _extract_named_parameters(target) -> list[tuple[str, nn.Parameter]]:
    if isinstance(target, nn.Module):
        return [(name, p) for name, p in target.named_parameters() if p.requires_grad]
    return [(f"param_{idx}", p) for idx, p in enumerate(target) if p.requires_grad]


def _lpt_partition_parameters(named_params: list[tuple[str, nn.Parameter]], world: int) -> list[int]:
    """Deterministically assign full parameters across DP ranks via greedy longest-processing-time."""
    loads = [0] * world
    owners = [0] * len(named_params)
    order = sorted(range(len(named_params)), key=lambda idx: (-int(named_params[idx][1].numel()), idx))
    for idx in order:
        r = min(range(world), key=lambda k: (loads[k], k))
        owners[idx] = r
        loads[r] += int(named_params[idx][1].numel())
    return owners


def _allgather_zero1_weights(
    parameters: list[nn.Parameter], owners: list[int], rank: int, world: int
) -> None:
    """Broadcast ZeRO-1 updated model parameters from owning DP ranks using one chunk buffer per dtype."""
    by_dtype: dict[torch.dtype, dict[int, list[nn.Parameter]]] = {}
    for p, owner in zip(parameters, owners, strict=True):
        by_dtype.setdefault(p.dtype, {}).setdefault(owner, []).append(p)
    for dt, rank_map in by_dtype.items():
        counts = [sum(int(p.numel()) for p in rank_map.get(r, ())) for r in range(world)]
        chunk = max(counts)
        if chunk == 0:
            continue
        dev = parameters[0].device
        buf = torch.empty((chunk,), device=dev, dtype=dt)
        for r in range(world):
            c = counts[r]
            if c == 0:
                continue
            r_ps = rank_map.get(r, ())
            off = 0
            views = []
            for p in r_ps:
                n = int(p.numel())
                views.append(buf[off : off + n].view_as(p))
                off += n
            if rank == r:
                torch._foreach_copy_(views, r_ps)
            dist.broadcast(buf[:c], src=r)
            if rank != r:
                torch._foreach_copy_(r_ps, views)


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
    zero1: bool = False,
) -> torch.Tensor:
    active_masters = [m for m in masters if m.grad is not None]
    dist_ready = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if zero1 and dist_ready:
        dev = active_masters[0].device if active_masters else (masters[0].device if masters else torch.device("cuda"))
        active_grads = [m.grad for m in active_masters]
        local_sq = torch.stack(torch._foreach_norm(active_grads, 2.0)).double().pow(2).sum() if active_grads else torch.zeros((), device=dev, dtype=torch.float64)
        dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        norm = torch.sqrt(local_sq).float()
        if not torch.isfinite(norm):
            raise RuntimeError(f"Non-finite gradient norm in ZeRO-1 optimizer: {norm.item()}")
        if grad_clip > 0.0 and active_grads:
            clip_coef = float((grad_clip / norm.clamp_min(1e-6)).clamp(max=1.0).item())
            if clip_coef < 1.0:
                torch._foreach_mul_(active_grads, clip_coef)
        return norm
    if not active_masters:
        dev = masters[0].device if masters else torch.device("cpu")
        return torch.zeros((), device=dev, dtype=torch.float32)
    active_grads = [m.grad for m in active_masters]
    if has_ep and dist_ready:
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
    """FP32 master-weight AdamW with bulk BF16<->FP32 casting, optional ViT LR scaling, and EP/ZeRO-1."""

    def __init__(
        self,
        model_or_params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        *,
        vit_lr_mult: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        grad_clip: float = 1.0,
        accumulate_fp32: bool = False,
        zero1: bool = False,
        in_place_grad_cast: bool = False,
    ):
        if in_place_grad_cast and accumulate_fp32:
            raise ValueError("in_place_grad_cast=True cannot be combined with accumulate_fp32=True")
        named = _extract_named_parameters(model_or_params)
        self.all_parameters = [p for _, p in named]
        self.grad_clip = float(grad_clip)
        self.vit_lr_mult = float(vit_lr_mult)
        self._has_ep = any(getattr(p, "_is_ep_expert", False) for p in self.all_parameters)
        dist_ready = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        self._world = dist.get_world_size() if dist_ready else 1
        self.zero1 = bool(zero1 and self._world > 1 and not self._has_ep and not accumulate_fp32)
        self._rank = dist.get_rank() if self.zero1 else 0
        if self.zero1:
            self._owners = _lpt_partition_parameters(named, self._world)
            owned_idx = [i for i, o in enumerate(self._owners) if o == self._rank]
            self.parameters = [self.all_parameters[i] for i in owned_idx]
            self._non_owned_parameters = [self.all_parameters[i] for i, o in enumerate(self._owners) if o != self._rank]
            owned_named = [named[i] for i in owned_idx]
        else:
            self._owners = [0] * len(named)
            self.parameters = self.all_parameters
            self._non_owned_parameters = []
            owned_named = named

        self.in_place_grad_cast = bool(in_place_grad_cast)
        self.masters = [nn.Parameter(p.detach().float().clone()) for p in self.parameters]
        self.grad_buffers = [] if self.in_place_grad_cast else [torch.empty_like(m) for m in self.masters]
        self.accumulate_fp32 = accumulate_fp32
        if accumulate_fp32:
            for parameter, master, buffer in zip(self.parameters, self.masters, self.grad_buffers, strict=True):
                parameter.register_post_accumulate_grad_hook(
                    lambda param, m=master, b=buffer: self._accumulate_grad(param, m, b)
                )
        self._bf16_pairs = [
            (m, p) for m, p in zip(self.masters, self.parameters, strict=True) if p.is_cuda and p.dtype == torch.bfloat16
        ]
        self._fp32_pairs = [
            (m, p) for m, p in zip(self.masters, self.parameters, strict=True) if not (p.is_cuda and p.dtype == torch.bfloat16)
        ]
        use_fused = bool(self.masters) and all(m.is_cuda for m in self.masters)

        adam_groups = []
        base_decay, base_no_decay, vit_decay, vit_no_decay = [], [], [], []
        for (name, p), m in zip(owned_named, self.masters, strict=True):
            is_vit = self.vit_lr_mult != 1.0 and _is_vision_param(name)
            no_wd = getattr(p, "_no_weight_decay", False)
            if is_vit:
                (vit_no_decay if no_wd else vit_decay).append(m)
            else:
                (base_no_decay if no_wd else base_decay).append(m)
        if base_decay:
            adam_groups.append({"params": base_decay, "weight_decay": float(weight_decay), "lr_mult": 1.0})
        if base_no_decay:
            adam_groups.append({"params": base_no_decay, "weight_decay": 0.0, "lr_mult": 1.0})
        if vit_decay:
            adam_groups.append({"params": vit_decay, "weight_decay": float(weight_decay), "lr_mult": self.vit_lr_mult})
        if vit_no_decay:
            adam_groups.append({"params": vit_no_decay, "weight_decay": 0.0, "lr_mult": self.vit_lr_mult})
        self.optimizer = torch.optim.AdamW(
            adam_groups or self.masters,
            lr=float(lr),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
            fused=use_fused,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr) * float(group.get("lr_mult", 1.0))

    @staticmethod
    @torch.no_grad()
    def _accumulate_grad(parameter: nn.Parameter, master: nn.Parameter, buffer: torch.Tensor) -> None:
        if master.grad is None:
            buffer.copy_(parameter.grad)
            master.grad = buffer
        else:
            buffer.add_(parameter.grad)
        parameter.grad = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.accumulate_fp32 or self.in_place_grad_cast:
            self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.all_parameters:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr) * float(group.get("lr_mult", 1.0))

    @torch.no_grad()
    def step(self, lr: float | None = None) -> torch.Tensor:
        if lr is not None:
            self.set_lr(lr)
        if not self.accumulate_fp32:
            if self.in_place_grad_cast:
                if self.zero1:
                    for p in self._non_owned_parameters:
                        if p.grad is not None:
                            p.grad = None
                for p, m in zip(self.parameters, self.masters, strict=True):
                    if p.grad is None:
                        m.grad = None
                        continue
                    g = p.grad.detach()
                    m.grad = g.contiguous() if g.dtype == torch.float32 else g.float().contiguous()
                    p.grad = None
            else:
                _cast_grads_to_masters(self.parameters, self.masters, self.grad_buffers)
                if self.zero1:
                    self.zero_grad(set_to_none=True)
        elif self.zero1:
            self.zero_grad(set_to_none=True)
        norm = _clip_master_grads(
            self.parameters, self.masters, has_ep=self._has_ep, grad_clip=self.grad_clip, zero1=self.zero1
        )
        if self.masters:
            self.optimizer.step()
            if self.in_place_grad_cast:
                for m in self.masters:
                    m.grad = None
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        if self.zero1:
            _allgather_zero1_weights(self.all_parameters, self._owners, self._rank, self._world)
        bump_optim_step_version()
        return norm

    def state_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "masters": [m.detach().cpu() for m in self.masters],
            "zero1": self.zero1,
            "world": self._world,
            "rank": self._rank,
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, object]) -> None:
        if bool(state.get("zero1", False)) != self.zero1:
            raise ValueError(f"Checkpoint zero1={state.get('zero1')} does not match optimizer zero1={self.zero1}")
        if self.zero1 and (int(state.get("world", 1)) != self._world or int(state.get("rank", 0)) != self._rank):
            raise ValueError("ZeRO-1 checkpoint rank/world mismatch")
        self.optimizer.load_state_dict(state["optimizer"])
        for m, value in zip(self.masters, state["masters"], strict=True):
            m.data.copy_(value.to(device=m.device, dtype=m.dtype))
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        if self.zero1:
            _allgather_zero1_weights(self.all_parameters, self._owners, self._rank, self._world)
        bump_optim_step_version()


def _should_use_muon(name: str, param: nn.Parameter, *, muon_experts: bool) -> bool:
    is_ep = getattr(param, "_is_ep_expert", False)
    if is_ep:
        return bool(muon_experts and param.ndim in (2, 3) and min(param.shape[-2:]) >= 64)
    if param.ndim == 3 and min(param.shape[-2:]) >= 64:
        # Handle unsharded DP (`ep_size == 1`) grouped 3D MoE expert tensors identically.
        lowered = name.lower()
        if any(tok in lowered for tok in ("gate_up_proj", "down_proj", "fc1", "fc2")):
            return bool(muon_experts)
    if param.ndim != 2 or min(param.shape) < 64:
        return False
    lowered = name.lower()
    return not any(tok in lowered for tok in _EXCLUDED_MUON_SUBSTRINGS)


def _attention_head_dim(name: str, param: nn.Parameter, attn_head_dim: int | None) -> int | None:
    if attn_head_dim is None or param.ndim != 2 or type(attn_head_dim) is not int or attn_head_dim < 1:
        return None
    lowered = name.lower()
    if _is_vision_param(name):
        return None
    if not any(tag in lowered for tag in ("qkv_proj", "q_proj", "k_proj", "v_proj")):
        return None
    if param.shape[0] % attn_head_dim == 0 and param.shape[0] >= 2 * attn_head_dim:
        return attn_head_dim
    return None


class MasterHeadwiseMuon:
    """Hybrid FP32-master optimizer: batched HeadwiseMuon on trunk 2D/3D matrices + AdamW on embeddings/heads/ViT/scalars."""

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
        vit_lr_mult: float = 0.1,
        ns_dtype: str = "bf16",
        head_dim: int | None = None,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        grad_clip: float = 1.0,
        zero1: bool = False,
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
        self.vit_lr_mult = float(vit_lr_mult)
        self.ns_dtype = str(ns_dtype)
        self.all_parameters = [p for _, p in named]
        self._has_ep = any(getattr(p, "_is_ep_expert", False) for p in self.all_parameters)
        dist_ready = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        self._world = dist.get_world_size() if dist_ready else 1
        self.zero1 = bool(zero1 and self._world > 1 and not self._has_ep)
        self._rank = dist.get_rank() if self.zero1 else 0
        if self.zero1:
            self._owners = _lpt_partition_parameters(named, self._world)
            owned_idx = [i for i, o in enumerate(self._owners) if o == self._rank]
            self.parameters = [self.all_parameters[i] for i in owned_idx]
            owned_named = [named[i] for i in owned_idx]
        else:
            self._owners = [0] * len(named)
            self.parameters = self.all_parameters
            owned_named = named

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
        adam_vit_decay: list[nn.Parameter] = []
        adam_vit_no_decay: list[nn.Parameter] = []
        self._headwise_names: list[str] = []
        self._full_muon_names: list[str] = []
        self._adam_names: list[str] = []
        self._vit_adam_names: list[str] = []

        for (name, p), master in zip(owned_named, self.masters, strict=True):
            if _should_use_muon(name, p, muon_experts=muon_experts) and not getattr(p, "_no_weight_decay", False):
                hd = _attention_head_dim(name, p, head_dim)
                if hd is not None:
                    muon_headwise.append(master)
                    self._headwise_names.append(name)
                else:
                    muon_full.append(master)
                    self._full_muon_names.append(name)
            else:
                no_wd = getattr(p, "_no_weight_decay", False)
                if _is_vision_param(name):
                    (adam_vit_no_decay if no_wd else adam_vit_decay).append(master)
                    self._vit_adam_names.append(name)
                else:
                    (adam_no_decay if no_wd else adam_decay).append(master)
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
                    ns_dtype=self.ns_dtype,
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
                    ns_dtype=self.ns_dtype,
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
                ns_dtype=self.ns_dtype,
            )

        self.adamw: torch.optim.AdamW | None = None
        adam_all = adam_decay + adam_no_decay + adam_vit_decay + adam_vit_no_decay
        if adam_all:
            use_fused = all(m.is_cuda for m in adam_all)
            adam_groups = []
            if adam_decay:
                adam_groups.append({"params": adam_decay, "weight_decay": float(weight_decay), "lr_mult": 1.0})
            if adam_no_decay:
                adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0, "lr_mult": 1.0})
            if adam_vit_decay:
                adam_groups.append({"params": adam_vit_decay, "weight_decay": float(weight_decay), "lr_mult": self.vit_lr_mult})
            if adam_vit_no_decay:
                adam_groups.append({"params": adam_vit_no_decay, "weight_decay": 0.0, "lr_mult": self.vit_lr_mult})
            self.adamw = torch.optim.AdamW(
                adam_groups,
                lr=self.adam_lr,
                betas=betas,
                eps=float(eps),
                weight_decay=float(weight_decay),
                fused=use_fused,
            )
            for group in self.adamw.param_groups:
                group["lr"] = self.adam_lr * float(group.get("lr_mult", 1.0))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.all_parameters:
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
                group["lr"] = self.adam_lr * float(group.get("lr_mult", 1.0))
        if self.muon is not None:
            for group in self.muon.param_groups:
                group["lr"] = self.muon_lr

    def metadata(self) -> dict[str, object]:
        return {
            "optimizer": "headwise_muon",
            "muon_headwise_tensors": len(self._headwise_names),
            "muon_full_tensors": len(self._full_muon_names),
            "adamw_tensors": len(self._adam_names),
            "vit_adamw_tensors": len(self._vit_adam_names),
            "vit_lr_mult": self.vit_lr_mult,
            "muon_lr_ratio": self._muon_lr_ratio,
            "ns_dtype": self.ns_dtype,
            "zero1": self.zero1,
        }

    @torch.no_grad()
    def step(self, lr: float | None = None) -> torch.Tensor:
        if lr is not None:
            self.set_lr(lr)
        _cast_grads_to_masters(self.parameters, self.masters, self.grad_buffers)
        if self.zero1:
            self.zero_grad(set_to_none=True)
        norm = _clip_master_grads(
            self.parameters, self.masters, has_ep=self._has_ep, grad_clip=self.grad_clip, zero1=self.zero1
        )
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        if self.zero1:
            _allgather_zero1_weights(self.all_parameters, self._owners, self._rank, self._world)
        bump_optim_step_version()
        return norm

    def state_dict(self) -> dict[str, object]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
            "masters": [m.detach().cpu() for m in self.masters],
            "zero1": self.zero1,
            "world": self._world,
            "rank": self._rank,
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, object]) -> None:
        if bool(state.get("zero1", False)) != self.zero1:
            raise ValueError(f"Checkpoint zero1={state.get('zero1')} does not match optimizer zero1={self.zero1}")
        if self.zero1 and (int(state.get("world", 1)) != self._world or int(state.get("rank", 0)) != self._rank):
            raise ValueError("ZeRO-1 checkpoint rank/world mismatch")
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if self.adamw is not None and state.get("adamw") is not None:
            self.adamw.load_state_dict(state["adamw"])
        for m, value in zip(self.masters, state["masters"], strict=True):
            m.data.copy_(value.to(device=m.device, dtype=m.dtype))
        _cast_masters_to_params(self._bf16_pairs, self._fp32_pairs)
        if self.zero1:
            _allgather_zero1_weights(self.all_parameters, self._owners, self._rank, self._world)
        bump_optim_step_version()
