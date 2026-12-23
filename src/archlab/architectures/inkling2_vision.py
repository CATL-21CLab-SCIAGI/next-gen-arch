"""Faithful Inkling-2 Vision Transformer encoder, 2D axial RoPE, 2x2 merger, and image preprocessor."""

from __future__ import annotations

import io
import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except Exception:  # pragma: no cover - optional CUDA dependency
    _flash_attn_varlen_func = None


class NativeInkling2VisionConfig:
    """Configuration for Inkling-2 ViT (`vit-base-12l` default for `mm-r2-q38`, `vit-mini-23l` for Inkling-2-Mini)."""

    PRESETS: dict[str, dict[str, object]] = {
        "vit-base-12l": dict(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            mlp_ratio=4.0,
            num_channels=3,
            patch_size=20,
            spatial_merge_size=2,
            posemb_grid_size=32,
            projection_hidden_dim=3072,
            projector_bias=False,
            text_hidden_size=1536,
            layer_norm_eps=1e-5,
            layer_scale_init_value=0.1,
            rope_theta=10000.0,
            initializer_range=0.02,
            gradient_checkpointing=False,
        ),
        "vit-mini-23l": dict(
            hidden_size=1024,
            num_hidden_layers=23,
            num_attention_heads=16,
            intermediate_size=4096,
            mlp_ratio=4.0,
            num_channels=3,
            patch_size=20,
            spatial_merge_size=2,
            posemb_grid_size=32,
            projection_hidden_dim=4096,
            projector_bias=False,
            text_hidden_size=2304,
            layer_norm_eps=1e-5,
            layer_scale_init_value=0.1,
            rope_theta=10000.0,
            initializer_range=0.02,
            gradient_checkpointing=False,
        ),
    }

    def __init__(self, preset: str = "vit-base-12l", **overrides: object):
        if preset not in self.PRESETS:
            raise ValueError(f"unknown inkling2 vision preset: {preset!r}")
        base: dict[str, object] = {"preset": preset}
        base.update(self.PRESETS[preset])
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        if base.get("intermediate_size") is None:
            base["intermediate_size"] = int(int(base["hidden_size"]) * float(base["mlp_ratio"]))
        for k, v in base.items():
            setattr(self, k, v)
        self.head_dim = int(self.hidden_size) // int(self.num_attention_heads)
        self.cell_size = int(self.patch_size) * int(self.spatial_merge_size)


def _rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved channel pairs `(x1, x2)` -> `(-x2, x1)`."""
    x_pair = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x_pair.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def _apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = q.dtype, k.dtype
    qf, kf = q.float(), k.float()
    c, s = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_out = (qf * c) + (_rotate_pairwise(qf) * s)
    k_out = (kf * c) + (_rotate_pairwise(kf) * s)
    return q_out.to(oq), k_out.to(ok)


def get_vision_position_ids(patch_grid_thw: torch.Tensor, merge_size: int) -> torch.Tensor:
    """Return `(total_patches, 2)` `(row, col)` coordinates in `merge x merge` block order."""
    device = patch_grid_thw.device
    out: list[torch.Tensor] = []
    for t, h, w in patch_grid_thw.tolist():
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // merge_size, merge_size, w // merge_size, merge_size)
        hpos = hpos.reshape(block_shape).transpose(1, 2).flatten()
        wpos = wpos.reshape(block_shape).transpose(1, 2).flatten()
        out.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(out, dim=0)


def _axis_bilinear_taps_weights(
    index: torch.Tensor, size: torch.Tensor, side: int, align_corners: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    idx_f = index.to(torch.float32)
    if align_corners:
        src = idx_f * (side - 1) / torch.clamp(size - 1, min=1)
    else:
        src = (idx_f + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    dist = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1.0 - dist).clamp(min=0.0)
    return taps, weights


def get_vision_bilinear_indices_and_weights(
    patch_grid_thw: torch.Tensor,
    num_grid_per_side: int,
    *,
    spatial_merge_size: int = 2,
    align_corners: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized 4-tap bilinear indices & weights for learned 2D pos embeddings."""
    device = patch_grid_thw.device
    merge = int(spatial_merge_size)
    counts = patch_grid_thw[:, 0] * patch_grid_thw[:, 1] * patch_grid_thw[:, 2]
    heights = torch.repeat_interleave(patch_grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(patch_grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=device) - starts) % (heights * widths)

    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    ht, hw = _axis_bilinear_taps_weights(row, heights, num_grid_per_side, align_corners=align_corners)
    wt, ww = _axis_bilinear_taps_weights(col, widths, num_grid_per_side, align_corners=align_corners)
    indices = (ht[:, :, None] * num_grid_per_side + wt[:, None, :]).reshape(-1, 4)
    weights = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    return indices, weights


class Inkling2VisionRotaryEmbedding(nn.Module):
    """Axial 2D Rotary Position Embedding for `(row, col)` patch tokens."""

    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        dim = int(config.head_dim)
        spatial_dim = dim // 2
        inv_freq = 1.0 / (float(config.rope_theta) ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        cos = torch.cat([freqs.cos()[:, 1], freqs.cos()[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        sin = torch.cat([freqs.sin()[:, 1], freqs.sin()[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        return cos, sin


class Inkling2VisionEmbeddings(nn.Module):
    """Patch embedding + bilinear interpolated 2D pos embedding + per-image `[CLS]` token."""

    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        self.patch_size = int(config.patch_size)
        self.merge_size = int(config.spatial_merge_size)
        self.grid_size = int(config.posemb_grid_size)
        self.patch_embedding = nn.Linear(
            int(config.num_channels) * self.patch_size**2, int(config.hidden_size), bias=False
        )
        self.position_embedding = nn.Embedding(self.grid_size**2, int(config.hidden_size))
        self.class_embedding = nn.Parameter(torch.zeros(int(config.hidden_size)))
        self.cls_position_embedding = nn.Parameter(torch.zeros(int(config.hidden_size)))

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_grid_thw_cpu: torch.Tensor,
        patch_index: torch.Tensor,
    ) -> torch.Tensor:
        merge, patch = self.merge_size, self.patch_size
        patches = pixel_values.reshape(-1, merge, patch, merge, patch, pixel_values.shape[-1]).transpose(2, 3)
        patch_embeddings = self.patch_embedding(patches.reshape(-1, self.patch_embedding.in_features))

        interp_indices, interp_weights = get_vision_bilinear_indices_and_weights(
            patch_grid_thw_cpu,
            num_grid_per_side=self.grid_size,
            spatial_merge_size=merge,
            align_corners=False,
        )
        interp_indices = interp_indices.to(pixel_values.device, non_blocking=True)
        interp_weights = interp_weights.to(pixel_values.device, non_blocking=True)
        pos_embeds = (self.position_embedding(interp_indices).float() * interp_weights[:, :, None]).sum(1)
        patch_embeddings = patch_embeddings + pos_embeds.to(patch_embeddings.dtype)

        cls_embed = (self.class_embedding + self.cls_position_embedding).to(patch_embeddings.dtype)
        total_tokens = patch_embeddings.shape[0] + int(patch_grid_thw_cpu.shape[0])
        embeddings = cls_embed.unsqueeze(0).expand(total_tokens, -1).clone()
        embeddings[patch_index] = patch_embeddings
        return embeddings


class Inkling2VisionAttention(nn.Module):
    """Bidirectional varlen vision attention using FlashAttention varlen on CUDA or SDPA fallback."""

    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        self.embed_dim = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_lens_list: list[int] | None = None,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb_vision(q, k, cos, sin)

        if (
            _flash_attn_varlen_func is not None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            attn_out = _flash_attn_varlen_func(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                dropout_p=0.0,
                softmax_scale=self.scaling,
                causal=False,
            )
            return self.out_proj(attn_out.reshape(seq_len, self.embed_dim))

        # Per-image bidirectional SDPA fallback (CPU and non-flash-attn paths).
        lengths = seq_lens_list if seq_lens_list is not None else (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        qt = q.transpose(0, 1).unsqueeze(0)  # (1, H, S, D)
        kt = k.transpose(0, 1).unsqueeze(0)
        vt = v.transpose(0, 1).unsqueeze(0)
        outs = []
        for qs, ks, vs in zip(
            torch.split(qt, lengths, dim=2),
            torch.split(kt, lengths, dim=2),
            torch.split(vt, lengths, dim=2),
            strict=True,
        ):
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False, scale=self.scaling)
            outs.append(o)
        attn_out = torch.cat(outs, dim=2).squeeze(0).transpose(0, 1).reshape(seq_len, self.embed_dim)
        return self.out_proj(attn_out)


class Inkling2VisionMLP(nn.Module):
    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(int(config.hidden_size), int(config.intermediate_size), bias=True)
        self.fc2 = nn.Linear(int(config.intermediate_size), int(config.hidden_size), bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states)))


class Inkling2VisionEncoderLayer(nn.Module):
    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        self.self_attn = Inkling2VisionAttention(config)
        self.mlp = Inkling2VisionMLP(config)
        self.layernorm_before = nn.LayerNorm(int(config.hidden_size), eps=float(config.layer_norm_eps))
        self.layernorm_after = nn.LayerNorm(int(config.hidden_size), eps=float(config.layer_norm_eps))
        init_ls = float(config.layer_scale_init_value)
        self.lambda_1 = nn.Parameter(torch.full((int(config.hidden_size),), init_ls, dtype=torch.float32))
        self.lambda_2 = nn.Parameter(torch.full((int(config.hidden_size),), init_ls, dtype=torch.float32))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_lens_list: list[int] | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.self_attn(
            self.layernorm_before(hidden_states),
            cu_seqlens,
            max_seqlen,
            position_embeddings,
            seq_lens_list=seq_lens_list,
        )
        hidden_states = residual + (self.lambda_1.to(h.dtype) * h)
        residual = hidden_states
        m = self.mlp(self.layernorm_after(hidden_states))
        return residual + (self.lambda_2.to(m.dtype) * m)


class Inkling2VisionMerger(nn.Module):
    """Projects 2x2 merged ViT patch features to the LLM hidden space."""

    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        in_dim = (int(config.spatial_merge_size) ** 2) * int(config.hidden_size)
        proj_dim = int(config.projection_hidden_dim)
        bias = bool(config.projector_bias)
        self.linear_1 = nn.Linear(in_dim, proj_dim, bias=bias)
        self.linear_2 = nn.Linear(proj_dim, int(config.text_hidden_size), bias=bias)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(image_features)))


class NativeInkling2VisionModel(nn.Module):
    """Complete Inkling-2 ViT + 2x2 Spatial Merger outputting `(N_img_tokens, text_hidden_size)`."""

    def __init__(self, config: NativeInkling2VisionConfig):
        super().__init__()
        self.config = config
        self.embeddings = Inkling2VisionEmbeddings(config)
        self.pre_layernorm = nn.LayerNorm(int(config.hidden_size), eps=float(config.layer_norm_eps))
        self.rotary_emb = Inkling2VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList([Inkling2VisionEncoderLayer(config) for _ in range(int(config.num_hidden_layers))])
        self.merger = Inkling2VisionMerger(config)
        self.gradient_checkpointing = bool(getattr(config, "gradient_checkpointing", False))

    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode flattened `(N_cells, 40, 40, 3)` normalized patches with `(N_imgs, 3)` `[1, gh, gw]` grids."""
        if pixel_values.numel() == 0:
            return pixel_values.new_empty((0, int(self.config.text_hidden_size)), dtype=self.merger.linear_2.weight.dtype)
        merge = int(self.config.spatial_merge_size)
        device = pixel_values.device
        grid_cpu = image_grid_thw.detach().cpu().to(torch.long)
        patch_grid_thw = grid_cpu * torch.tensor([1, merge, merge], dtype=torch.long)
        patches_per_image = patch_grid_thw.prod(-1)
        num_patches = int(pixel_values.shape[0]) * (merge**2)
        seq_lens = patches_per_image + 1
        seq_lens_list = [int(v) for v in seq_lens.tolist()]
        max_seqlen = max(seq_lens_list)
        cu_seqlens = F.pad(seq_lens.cumsum(0), (1, 0)).to(device=device, dtype=torch.int32)

        image_ids = torch.arange(1, patch_grid_thw.shape[0] + 1, dtype=torch.long)
        patch_index = (torch.arange(num_patches, dtype=torch.long) + torch.repeat_interleave(image_ids, patches_per_image)).to(
            device, non_blocking=True
        )

        x = pixel_values.to(self.embeddings.patch_embedding.weight.dtype)
        hidden_states = self.embeddings(x, patch_grid_thw, patch_index)
        hidden_states = self.pre_layernorm(hidden_states)

        pos_ids = get_vision_position_ids(patch_grid_thw, merge).to(device, non_blocking=True)
        pos_full = pos_ids.new_zeros((hidden_states.shape[0], 2)).index_copy(0, patch_index, pos_ids + 1)
        cos, sin = self.rotary_emb(hidden_states, pos_full)
        pos_emb = (cos, sin)

        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if use_ckpt:
                def _fn(h: torch.Tensor, _l=layer):
                    return _l(h, cu_seqlens, max_seqlen, pos_emb, seq_lens_list=seq_lens_list)
                hidden_states = grad_checkpoint(_fn, hidden_states, use_reentrant=False)
            else:
                hidden_states = layer(hidden_states, cu_seqlens, max_seqlen, pos_emb, seq_lens_list=seq_lens_list)

        patch_states = hidden_states[patch_index]
        merged = patch_states.reshape(-1, (merge**2) * hidden_states.shape[-1])
        return self.merger(merged)


def init_inkling2_vision_weights(vision_model: NativeInkling2VisionModel, std: float = 0.02, seed: int = 42) -> None:
    """Initialize ViT parameters with Inkling-2 standard conventions and `_no_weight_decay` markers."""
    dev = next(vision_model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(int(seed) ^ 0x494E4B56)
    init_ls = float(vision_model.config.layer_scale_init_value)
    with torch.no_grad():
        for name, param in vision_model.named_parameters():
            if (
                param.ndim == 1
                or "position_embedding" in name
                or "class_embedding" in name
                or "cls_position_embedding" in name
                or "lambda_" in name
                or "norm" in name
            ):
                param._no_weight_decay = True
            if "lambda_" in name:
                param.fill_(init_ls)
            elif name.endswith(".weight") and "layernorm" in name.lower():
                param.fill_(1.0)
            elif name.endswith(".bias"):
                param.zero_()
            else:
                param.normal_(mean=0.0, std=float(std), generator=gen)


def preprocess_inkling2_images(
    images: Iterable[bytes | Image.Image],
    *,
    cell_size: int = 40,
    max_side: int | None = None,
    pad_mode: str = "zero",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode, pad bottom-right to multiple of `cell_size=40`, normalize to `[-1, 1]`, and tile `(N_tok, 40, 40, 3)`."""
    if pad_mode not in ("zero", "inkling2"):
        raise ValueError(f"unknown pad_mode: {pad_mode!r}")
    all_cells: list[np.ndarray] = []
    grids: list[list[int]] = []
    for item in images:
        if isinstance(item, (bytes, bytearray, memoryview)):
            img = Image.open(io.BytesIO(item))
        else:
            img = item
        if img.mode == "RGBA":
            if pad_mode == "inkling2":
                rgba = np.asarray(img, dtype=np.int32)
                ih, iw = rgba.shape[:2]
                rows_c = (np.arange(ih, dtype=np.int32)[:, None] // 8)
                cols_c = (np.arange(iw, dtype=np.int32)[None, :] // 8)
                bg = np.where((rows_c + cols_c) % 2 == 0, 204, 153)[:, :, None]
                alpha = rgba[:, :, 3:4]
                rgb = ((rgba[:, :, :3] * alpha + bg * (255 - alpha) + 127) // 255).astype(np.uint8)
                img = Image.fromarray(rgb, mode="RGB")
            else:
                bg = Image.new("RGB", img.size, (128, 128, 128))
                bg.paste(img, mask=img.split()[3])
                img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if max_side is not None and max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            w = max(cell_size, min(max_side, int(round(w * scale))))
            h = max(cell_size, min(max_side, int(round(h * scale))))
            img = img.resize((w, h), Image.Resampling.BICUBIC)
        gh = max(1, math.ceil(h / cell_size))
        gw = max(1, math.ceil(w / cell_size))
        pad_h = gh * cell_size
        pad_w = gw * cell_size
        arr = np.asarray(img, dtype=np.float32)  # (h, w, 3)
        if pad_mode == "inkling2":
            if h != pad_h or w != pad_w:
                canvas = np.full((pad_h, pad_w, 3), -1.0, dtype=np.float32)
                canvas[:h, :w, :] = arr
                arr = canvas
            arr = (arr / 255.0 - 0.5) / 0.5
        else:
            arr = (arr / 255.0 - 0.5) / 0.5  # [-1, 1]
            if h != pad_h or w != pad_w:
                canvas = np.zeros((pad_h, pad_w, 3), dtype=np.float32)
                canvas[:h, :w, :] = arr
                arr = canvas
        # Tile into (gh, cell_size, gw, cell_size, 3) -> (gh * gw, cell_size, cell_size, 3)
        cells = arr.reshape(gh, cell_size, gw, cell_size, 3).transpose(0, 2, 1, 3, 4).reshape(
            gh * gw, cell_size, cell_size, 3
        )
        all_cells.append(cells)
        grids.append([1, gh, gw])

    if not all_cells:
        return torch.empty((0, cell_size, cell_size, 3), dtype=torch.float32), torch.empty((0, 3), dtype=torch.long)
    packed = np.concatenate(all_cells, axis=0)
    return torch.from_numpy(packed), torch.tensor(grids, dtype=torch.long)


def vision_model_flops(config: NativeInkling2VisionConfig, n_patch_tokens: int, *, backward: bool = True) -> float:
    """Useful per-batch ViT + merger FLOPs given raw merged LM visual tokens (`N_img_tok`)."""
    if n_patch_tokens <= 0:
        return 0.0
    m = int(config.spatial_merge_size)
    raw_patches = n_patch_tokens * (m**2)
    h = int(config.hidden_size)
    inter = int(config.intermediate_size)
    layers = int(config.num_hidden_layers)
    in_feat = int(config.num_channels) * (int(config.patch_size) ** 2)
    proj = int(config.projection_hidden_dim)
    th = int(config.text_hidden_size)
    mat_flops = (
        raw_patches * in_feat * h
        + raw_patches * layers * (4 * h * h + 2 * h * inter)
        + n_patch_tokens * ((m**2) * h * proj + proj * th)
    )
    # Approximate quadratic self-attention inside average ~100-patch image
    attn_flops = 4.0 * raw_patches * min(256, raw_patches) * h * layers
    return (3.0 if backward else 1.0) * (2.0 * mat_flops + attn_flops)


__all__ = [
    "Inkling2VisionAttention",
    "Inkling2VisionEmbeddings",
    "Inkling2VisionEncoderLayer",
    "Inkling2VisionMLP",
    "Inkling2VisionMerger",
    "Inkling2VisionRotaryEmbedding",
    "NativeInkling2VisionConfig",
    "NativeInkling2VisionModel",
    "get_vision_bilinear_indices_and_weights",
    "get_vision_position_ids",
    "init_inkling2_vision_weights",
    "preprocess_inkling2_images",
    "vision_model_flops",
]
