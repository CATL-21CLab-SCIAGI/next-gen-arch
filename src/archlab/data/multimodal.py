"""Packed multimodal dataset and asynchronous CPU->pinned prefetcher for Inkling-2-MM."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from archlab.architectures.inkling2_vision import preprocess_inkling2_images
from archlab.data.windows import compute_doc_ids

EOS_ID = 248044
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
_ERR_SENTINEL = object()


def _pack_rows_to_batch(
    rows_pool: list[dict],
    cursor: list[int],
    microbatch: int,
    sequence: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    """Pack consecutive multimodal rows into `(B, sequence)` tokens/labels/masks + aligned image payloads."""
    b_x = np.full((microbatch, sequence), EOS_ID, dtype=np.int64)
    b_y = np.full((microbatch, sequence), EOS_ID, dtype=np.int64)
    b_m = np.zeros((microbatch, sequence), dtype=np.float32)
    batch_imgs: list[bytes] = []
    target_len = sequence + 1
    n_pool = len(rows_pool)

    for b in range(microbatch):
        ids_buf: list[int] = []
        msk_buf: list[int] = []
        row_imgs: list[bytes] = []
        row_grids: list[list[int]] = []
        attempts = 0

        while len(ids_buf) < target_len and attempts < n_pool * 2:
            r = rows_pool[cursor[0] % n_pool]
            cursor[0] += 1
            attempts += 1

            r_ids = list(r["input_ids"])
            r_msk = list(r["loss_mask"])
            r_imgs = list(r["image_bytes"] or ())
            r_grids = [list(g) for g in (r["image_grid_hw"] or ())]

            # Trim trailing text tokens if single document exceeds target_len (never cutting any vision span).
            if len(r_ids) > target_len:
                last_vis_end = 0
                for pos, tok in enumerate(r_ids):
                    if tok == VISION_END_ID:
                        last_vis_end = pos + 1
                cut = target_len - 1
                if last_vis_end + 8 > cut:
                    continue
                r_ids = r_ids[:cut] + [EOS_ID]
                r_msk = r_msk[:cut] + [1]

            if ids_buf and len(ids_buf) + len(r_ids) > target_len:
                # Undo cursor step so next packed sequence consumes this whole sample cleanly.
                cursor[0] -= 1
                break

            vis_pads = sum(1 for t in r_ids if t == IMAGE_PAD_ID)
            grid_toks = sum(int(g[0]) * int(g[1]) for g in r_grids)
            if vis_pads != grid_toks:
                continue

            ids_buf.extend(r_ids)
            msk_buf.extend(r_msk)
            row_imgs.extend(r_imgs)
            row_grids.extend(r_grids)

        if len(ids_buf) < target_len:
            pad_n = target_len - len(ids_buf)
            ids_buf.extend([EOS_ID] * pad_n)
            msk_buf.extend([0] * pad_n)

        seq_ids = np.asarray(ids_buf[:target_len], dtype=np.int64)
        seq_msk = np.asarray(msk_buf[:target_len], dtype=np.float32)
        b_x[b] = seq_ids[:-1]
        b_y[b] = seq_ids[1:]
        # Ensure we never mask-in prediction of an image pad token, and never count trailing pad EOS.
        pad_target_zero = (seq_ids[1:] == IMAGE_PAD_ID) | (seq_ids[1:] == VISION_START_ID) | (seq_ids[1:] == VISION_END_ID)
        row_m = seq_msk[1:].copy()
        row_m[pad_target_zero] = 0.0
        b_m[b] = row_m
        batch_imgs.extend(row_imgs)

    # Compute pixel patches and exact (N_img, 3) grid_thw together on CPU
    if batch_imgs:
        px_f32, grid_thw = preprocess_inkling2_images(batch_imgs)
        px_bf16 = px_f32.to(torch.bfloat16)
    else:
        px_bf16 = torch.empty((0, 40, 40, 3), dtype=torch.bfloat16)
        grid_thw = torch.empty((0, 3), dtype=torch.long)

    expected_pads = int((b_x == IMAGE_PAD_ID).sum())
    actual_cells = int(px_bf16.shape[0])
    grid_sum = int(grid_thw.prod(-1).sum().item()) if grid_thw.numel() > 0 else 0
    if expected_pads != actual_cells or expected_pads != grid_sum:
        raise AssertionError(
            f"Multimodal batch token/patch mismatch: pads={expected_pads} px={actual_cells} grid_sum={grid_sum}"
        )
    return b_x, b_y, b_m, px_bf16, grid_thw


class MultimodalPackedDataset:
    """Rank-sharded Parquet multimodal reader packing WebP images + Qwen3.8 tokens into fixed `sequence` batches."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        sequence: int = 2048,
        *,
        seed: int = 42,
        rank: int = 0,
        world: int = 1,
        start_step: int = 0,
    ):
        self.root = Path(root)
        self.split = "validation" if split in ("validation", "valid", "val") else "train"
        self.sequence = int(sequence)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.eos_token_id = EOS_ID

        sub = self.root / ("val" if self.split == "validation" else "train")
        shards = sorted(sub.glob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No multimodal parquet shards under {sub}")
        self.all_shards = shards
        self.epoch = 0
        self._shard_order: list[Path] = []
        self._shard_pos = 0
        self._rows_buf: list[dict] = []
        self._row_cursor = [0]
        if self.split == "validation" and len(self.all_shards) > 1:
            self._load_interleaved_val()
        else:
            self._refresh_epoch_shards(start_epoch=(int(start_step) // max(1, len(shards) * 8)))

    def _load_interleaved_val(self) -> None:
        self._shard_order = list(self.all_shards)
        self._shard_pos = len(self._shard_order)
        self._row_stride = self.world
        self._row_offset = self.rank
        per_shard: list[list[dict]] = []
        for path in self._shard_order:
            table = pq.read_table(path, columns=["input_ids", "loss_mask", "image_bytes", "image_grid_hw"])
            rows = table.to_pylist()[self.rank :: self.world]
            if rows:
                per_shard.append(rows)
        interleaved: list[dict] = []
        if per_shard:
            max_len = max(len(s) for s in per_shard)
            for idx in range(max_len):
                for s in per_shard:
                    if idx < len(s):
                        interleaved.append(s[idx])
        self._rows_buf = interleaved
        self._row_cursor = [0]

    def _refresh_epoch_shards(self, start_epoch: int | None = None) -> None:
        if start_epoch is not None:
            self.epoch = int(start_epoch)
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        order = [self.all_shards[int(i)] for i in rng.permutation(len(self.all_shards))] if self.split == "train" else list(self.all_shards)
        # Partition shards across ranks; if fewer shards than world, all ranks share and row-stride.
        if len(order) >= self.world:
            self._shard_order = order[self.rank :: self.world]
            self._row_stride = 1
            self._row_offset = 0
        else:
            self._shard_order = order
            self._row_stride = self.world
            self._row_offset = self.rank
        self._shard_pos = 0

    def _load_next_shard(self) -> None:
        if self.split == "validation" and len(self.all_shards) > 1:
            self._load_interleaved_val()
            return
        if self._shard_pos >= len(self._shard_order):
            self.epoch += 1
            self._refresh_epoch_shards()
        path = self._shard_order[self._shard_pos]
        self._shard_pos += 1
        last_err: OSError | None = None
        for attempt in range(3):
            try:
                table = pq.read_table(path, columns=["input_ids", "loss_mask", "image_bytes", "image_grid_hw"])
                break
            except OSError as exc:
                last_err = exc
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        else:  # pragma: no cover
            assert last_err is not None
            raise last_err
        rows = table.to_pylist()
        if self._row_stride > 1:
            rows = rows[self._row_offset :: self._row_stride]
        if self.split == "train":
            rng = np.random.default_rng(self.seed + self.epoch * 1009 + self._shard_pos * 37 + self.rank)
            idx = rng.permutation(len(rows))
            rows = [rows[int(i)] for i in idx]
        self._rows_buf = rows
        self._row_cursor = [0]

    def next_cpu_batch(
        self, microbatch: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._rows_buf or self._row_cursor[0] >= len(self._rows_buf):
            self._load_next_shard()
        b_x, b_y, b_m, px_bf16, grid_thw = _pack_rows_to_batch(
            self._rows_buf, self._row_cursor, microbatch, self.sequence
        )
        if self._row_cursor[0] >= len(self._rows_buf):
            # Trigger reload on next call so tail rows don't repeat within the shard
            self._rows_buf = []
        x_t = torch.from_numpy(b_x)
        y_t = torch.from_numpy(b_y)
        m_t = torch.from_numpy(b_m)
        if torch.cuda.is_available():
            x_t = x_t.pin_memory()
            y_t = y_t.pin_memory()
            m_t = m_t.pin_memory()
            if px_bf16.numel() > 0:
                px_bf16 = px_bf16.pin_memory()
            if grid_thw.numel() > 0:
                grid_thw = grid_thw.pin_memory()
        return x_t, y_t, m_t, px_bf16, grid_thw

    def state_dict(self) -> dict[str, object]:
        return {
            "epoch": int(self.epoch),
            "shard_pos": int(self._shard_pos),
            "row_cursor": int(self._row_cursor[0]),
            "buf_empty": bool(not self._rows_buf),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self._refresh_epoch_shards(start_epoch=int(state.get("epoch", 0)))
        sp = int(state.get("shard_pos", 0))
        self._rows_buf = []
        self._row_cursor = [0]
        if sp > 0 and not bool(state.get("buf_empty", False)):
            self._shard_pos = min(sp - 1, max(0, len(self._shard_order) - 1))
            self._load_next_shard()
            self._row_cursor = [min(int(state.get("row_cursor", 0)), len(self._rows_buf))]
        else:
            self._shard_pos = sp

    def cached_val_batches(
        self, microbatch: int, num_batches: int, device: torch.device
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]]:
        """Materialize `num_batches` deterministic held-out CPU batches once for repeated evaluation."""
        out = []
        nb = device.type == "cuda"
        for _ in range(max(1, int(num_batches))):
            x_t, y_t, m_t, px_bf16, grid_thw = self.next_cpu_batch(microbatch)
            out.append((x_t, y_t, m_t, px_bf16, grid_thw, nb))
        return out

    def receipt(self) -> dict[str, object]:
        manifest_path = self.root / "MANIFEST.json"
        meta = {}
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            meta = {"train_totals": m.get("train_totals"), "val": m.get("val")}
        return {
            "format": "inkling2-mm-q38-v1",
            "root": str(self.root),
            "split": self.split,
            "shards_total": len(self.all_shards),
            "shards_rank": len(self._shard_order),
            "sequence": self.sequence,
            "eos_token_id": self.eos_token_id,
            **meta,
        }


class AsyncMultimodalPrefetcher:
    """Single-producer background prefetcher preparing pinned CPU multimodal batches cleanly ahead of GPUs."""

    def __init__(
        self,
        dataset: MultimodalPackedDataset,
        microbatch: int,
        *,
        prefetch: int = 4,
        device: torch.device | None = None,
    ):
        self.dataset = dataset
        self.microbatch = int(microbatch)
        self._device = device
        self.last_state: dict[str, object] = dataset.state_dict()
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch)))
        self._stop = threading.Event()
        self._exc: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            if self._device is not None and self._device.type == "cuda":
                torch.cuda.set_device(self._device)
            while not self._stop.is_set():
                item = self.dataset.next_cpu_batch(self.microbatch)
                snap = self.dataset.state_dict()
                while not self._stop.is_set():
                    try:
                        self._queue.put((item, snap), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover
            self._exc = exc
            while not self._stop.is_set():
                try:
                    self._queue.put((_ERR_SENTINEL, None), timeout=0.1)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        continue

    def next_batch(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]:
        while True:
            if self._exc is not None:
                raise RuntimeError("Multimodal prefetcher worker failed") from self._exc
            try:
                item, snap = self._queue.get(timeout=1.0)
                break
            except queue.Empty:
                if self._stop.is_set() and self._exc is None:
                    raise RuntimeError("Multimodal prefetcher stopped before delivering batch") from None
        if item is _ERR_SENTINEL or self._exc is not None:
            raise RuntimeError("Multimodal prefetcher worker failed") from self._exc
        (x_t, y_t, m_t, px_bf16, grid_thw) = item
        self.last_state = snap
        nb = device.type == "cuda"
        x_dev = x_t.to(device=device, non_blocking=nb)
        y_dev = y_t.to(device=device, non_blocking=nb)
        m_dev = m_t.to(device=device, non_blocking=nb)
        px_dev = px_bf16.to(device=device, non_blocking=nb)
        # image_grid_thw is small metadata; VisionEncoder converts grid to CPU long anyway
        return (
            x_dev,
            y_dev,
            m_dev,
            {
                "doc_id": compute_doc_ids(x_dev, eot_token_id=EOS_ID),
                "pixel_values": px_dev,
                "image_grid_thw": grid_thw,
            },
        )

    def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


__all__ = [
    "AsyncMultimodalPrefetcher",
    "EOS_ID",
    "IMAGE_PAD_ID",
    "MultimodalPackedDataset",
    "VISION_END_ID",
    "VISION_START_ID",
]
