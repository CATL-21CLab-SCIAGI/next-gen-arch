"""Streaming window loaders (`ManifestStreamWindows` for Dolma3/FineWeb-Edu, `BinShardWindows`, `ParquetWindows`)."""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import re
import struct
from pathlib import Path

import numpy as np
import torch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_doc_ids(input_ids: torch.Tensor, eot_token_id: int = 50256) -> torch.Tensor:
    """Compute monotonically non-decreasing per-token document IDs delimited by `eot_token_id`."""
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch, seq_len >= 1)")
    boundaries = torch.nn.functional.pad((input_ids[:, :-1] == int(eot_token_id)).to(torch.int32), (1, 0))
    return boundaries.cumsum(dim=1, dtype=torch.int32)


class ParquetWindows:
    """Document-contained fixed windows from verified Parquet files with single-supervision overlaps."""

    def __init__(self, root: str | Path, split: str, sequence: int, seed: int, max_rows: int = 0):
        import pyarrow as pa
        import pyarrow.parquet as pq

        if type(sequence) is not int or sequence < 1 or max_rows < 0:
            raise ValueError("invalid window sequence length or row limit")
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        spec = self.manifest["files"][split]
        self.split = split
        self.path = root / spec["name"]
        if _sha256_file(self.path) != spec["sha256"]:
            raise ValueError(f"data checksum mismatch: {self.path}")
        batches, count = [], 0
        for batch in pq.ParquetFile(self.path).iter_batches(
            batch_size=128, columns=["input_ids", "loss_mask", "problem_sha256"]
        ):
            if max_rows and count + len(batch) > max_rows:
                batch = batch.slice(0, max_rows - count)
            batches.append(batch)
            count += len(batch)
            if max_rows and count >= max_rows:
                break
        table = pa.Table.from_batches(batches).combine_chunks()
        self.ids, self.masks = table["input_ids"].chunk(0), table["loss_mask"].chunk(0)
        self.hashes = table["problem_sha256"].to_pylist()
        self.sequence = sequence
        windows = []
        self.skipped_short_rows = self.skipped_short_tokens = self.skipped_short_supervised_tokens = 0
        self.repeated_context_tokens = self.overlap_masked_supervised_tokens = 0
        self.retained_supervised_tokens = self.tail_windows = 0
        for row in range(len(self.ids)):
            ids, masks = self.ids[row].values, self.masks[row].values
            if len(ids) != len(masks):
                raise ValueError("unaligned loss mask")
            row_masks = masks.to_numpy(zero_copy_only=False)
            if not np.isin(row_masks, [0, 1]).all():
                raise ValueError("loss masks must be binary target-token masks")
            if len(ids) <= sequence:
                self.skipped_short_rows += 1
                self.skipped_short_tokens += len(ids)
                self.skipped_short_supervised_tokens += int(row_masks[1:].sum())
                continue
            row_windows = []
            starts = range(0, len(ids) - sequence, sequence)
            for start in starts:
                if row_masks[start + 1 : start + sequence + 1].any():
                    row_windows.append((row, start, 0))
            covered_end = starts[-1] + sequence
            if covered_end < len(ids) - 1:
                start = len(ids) - sequence - 1
                overlap = covered_end - start
                if row_masks[covered_end + 1 :].any():
                    row_windows.append((row, start, overlap))
                    self.tail_windows += 1
                    self.overlap_masked_supervised_tokens += int(row_masks[start + 1 : covered_end + 1].sum())
            last_end = -1
            for _, start, _ in row_windows:
                self.repeated_context_tokens += max(0, last_end - start + 1)
                last_end = start + sequence
            self.retained_supervised_tokens += int(row_masks[1:].sum())
            windows.extend(row_windows)
        if not windows:
            raise ValueError("no complete supervised windows in selected rows")
        order = np.random.default_rng(seed).permutation(len(windows))
        self.windows = [windows[i] for i in order]
        self.order_sha256 = hashlib.sha256(json.dumps(self.windows).encode()).hexdigest()
        id_offsets = self.ids.offsets.to_numpy(zero_copy_only=False)[self.ids.offset :]
        mask_offsets = self.masks.offsets.to_numpy(zero_copy_only=False)[self.masks.offset :]
        self._flat_ids = np.asarray(self.ids.values.to_numpy(zero_copy_only=False), dtype=np.int64)
        self._flat_masks = np.asarray(self.masks.values.to_numpy(zero_copy_only=False), dtype=np.float32)
        self._seq_range = np.arange(self.sequence + 1, dtype=np.int64)
        self._win_id_starts = np.array([int(id_offsets[r]) + s for r, s, _ in self.windows], dtype=np.int64)
        self._win_mask_starts = np.array([int(mask_offsets[r]) + s for r, s, _ in self.windows], dtype=np.int64)
        self._win_overlaps = np.array([ov for _, _, ov in self.windows], dtype=np.int64)

    def assert_disjoint(self, other) -> None:
        if isinstance(other, ParquetWindows) and (set(self.hashes) & set(other.hashes)):
            raise ValueError("train/validation problem overlap")

    def batch(self, indices, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = np.asarray(list(indices), dtype=np.int64) % len(self.windows)
        id_pos = self._win_id_starts[idx, None] + self._seq_range[None, :]
        mask_pos = self._win_mask_starts[idx, None] + self._seq_range[None, 1:]
        vals_np = self._flat_ids[id_pos]
        masks_np = self._flat_masks[mask_pos].copy()
        ov = self._win_overlaps[idx]
        for i in np.flatnonzero(ov):
            masks_np[i, : ov[i]] = 0.0
        values = torch.from_numpy(vals_np).to(device=device, dtype=torch.long)
        masks_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.float32)
        return (values[:, :-1].contiguous(), values[:, 1:].contiguous(), masks_t)

    def receipt(self) -> dict[str, object]:
        return dict(
            format="parquet-windows-v1",
            path=str(self.path),
            sha256=self.manifest["files"][self.split]["sha256"],
            rows=len(self.ids),
            windows=len(self.windows),
            sequence=self.sequence,
            order_sha256=self.order_sha256,
            dropped_tail_tokens=0,
            tail_windows=self.tail_windows,
            repeated_context_tokens=self.repeated_context_tokens,
            overlap_masked_supervised_tokens=self.overlap_masked_supervised_tokens,
            retained_supervised_tokens=self.retained_supervised_tokens,
            skipped_short_rows=self.skipped_short_rows,
            skipped_short_tokens=self.skipped_short_tokens,
            skipped_short_supervised_tokens=self.skipped_short_supervised_tokens,
        )


class BinShardWindows:
    """Zero-copy memmap reader for pre-tokenized uint16 .bin shards (magic 20240520)."""

    MAGIC = 20240520
    HEADER_BYTES = 1024

    def __init__(self, root: str | Path, split: str, sequence: int, seed: int = 0, max_rows: int = 0, val_split: str = "tune"):
        if type(sequence) is not int or sequence < 1:
            raise ValueError("invalid window sequence length")
        self.root = Path(root)
        self.split = split
        self.sequence = sequence
        self.seed = int(seed)
        self.val_split = str(val_split)
        shards_dir = self.root / "shards" if (self.root / "shards").is_dir() else self.root
        if split == "train":
            files = sorted(shards_dir.glob("*train*.bin"))
        else:
            val_files = sorted(shards_dir.glob("*val*.bin"))
            if self.val_split == "final" and len(val_files) >= 2:
                files = [val_files[1]]
            elif val_files:
                files = [val_files[0]]
            else:
                files = []
        if not files:
            raise FileNotFoundError(f"no {split} .bin shards found under {shards_dir}")
        self.files = files
        self.mmaps = []
        self.shard_windows = []
        self.cum_windows = [0]
        total_tokens = 0
        for p in files:
            with open(p, "rb") as f:
                hdr = struct.unpack("<256i", f.read(self.HEADER_BYTES))
            if hdr[0] != self.MAGIC or hdr[1] != 1:
                raise ValueError(f"unexpected .bin header in {p}: magic={hdr[0]} ver={hdr[1]}")
            ntok = int(hdr[2])
            mm = np.memmap(p, dtype=np.uint16, mode="r", offset=self.HEADER_BYTES, shape=(ntok,))
            nwin = max(0, (ntok - 1) // sequence)
            self.mmaps.append(mm)
            self.shard_windows.append(nwin)
            self.cum_windows.append(self.cum_windows[-1] + nwin)
            total_tokens += ntok
        self.total_windows = self.cum_windows[-1]
        if max_rows and max_rows < self.total_windows:
            self.total_windows = int(max_rows)
        self.total_tokens = total_tokens
        self.windows = range(self.total_windows)
        if split == "train" and self.seed:
            rng = np.random.default_rng(self.seed)
            shard_order = rng.permutation(len(self.files)).tolist()
            self.files = [self.files[i] for i in shard_order]
            self.mmaps = [self.mmaps[i] for i in shard_order]
            self.shard_windows = [self.shard_windows[i] for i in shard_order]
            self.cum_windows = [0]
            for nwin in self.shard_windows:
                self.cum_windows.append(self.cum_windows[-1] + nwin)
        completed = self.root / "completed.json"
        self._manifest_sha = (
            _sha256_file(completed)
            if completed.is_file()
            else hashlib.sha256(",".join(f"{p.name}:{p.stat().st_size}" for p in files).encode()).hexdigest()
        )
        self.order_sha256 = hashlib.sha256(
            f"bin:{self._manifest_sha}:{split}:{val_split}:{sequence}:{self.seed}:{self.total_windows}".encode()
        ).hexdigest()

    def assert_disjoint(self, other) -> None:
        if isinstance(other, BinShardWindows):
            if {p.resolve() for p in self.files} & {p.resolve() for p in other.files}:
                raise ValueError("train/validation .bin shard overlap")

    def batch(self, indices, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_list = [int(i) % self.total_windows for i in indices]
        arr = np.empty((len(idx_list), self.sequence + 1), dtype=np.uint16)
        for row, widx in enumerate(idx_list):
            s_id = int(np.searchsorted(self.cum_windows, widx, side="right")) - 1
            local_w = widx - self.cum_windows[s_id]
            off = local_w * self.sequence
            arr[row] = self.mmaps[s_id][off : off + self.sequence + 1]
        values = torch.from_numpy(arr.view(np.int16)).to(device=device, dtype=torch.long) & 0xFFFF
        masks_t = torch.ones((len(idx_list), self.sequence), device=device, dtype=torch.float32)
        return (values[:, :-1].contiguous(), values[:, 1:].contiguous(), masks_t)

    def receipt(self) -> dict[str, object]:
        return dict(
            format="uint16-bin-shards-20240520",
            path=str(self.root),
            split=self.split,
            val_split=self.val_split if self.split != "train" else None,
            shards=len(self.files),
            first_shard=self.files[0].name,
            manifest_sha256=self._manifest_sha,
            windows=self.total_windows,
            sequence=self.sequence,
            order_sha256=self.order_sha256,
            total_tokens=self.total_tokens,
            retained_supervised_tokens=self.total_windows * self.sequence,
        )


class ManifestStreamWindows:
    """Manifest-pinned uint16 GPT-2 token stream (`mcore-fineweb-gpt2-stream-v1`, incl. Dolma3) with EOT masking."""

    MAGIC = 20240520
    HEADER_BYTES = 1024
    EOT = 50256

    def __init__(
        self,
        root: str | Path,
        split: str,
        sequence: int,
        seed: int = 0,
        max_rows: int = 0,
        val_split: str = "tune",
        *,
        verify_sha256: bool = True,
    ):
        if type(sequence) is not int or sequence < 1 or max_rows < 0:
            raise ValueError("invalid sequence or max_rows")
        p = Path(root)
        if p.is_file():
            mpath = p.resolve(strict=True)
        elif p.is_dir():
            cand = (
                "manifest-final.json"
                if (split != "train" and val_split == "final" and (p / "manifest-final.json").is_file())
                else ("manifest-tune.json" if (p / "manifest-tune.json").is_file() else "manifest-final.json")
            )
            mpath = (p / cand).resolve(strict=True)
        else:
            raise FileNotFoundError(root)
        manifest = json.loads(mpath.read_text())
        if manifest.get("format") != "mcore-fineweb-gpt2-stream-v1" or int(manifest.get("eot_token_id", -1)) != self.EOT:
            raise ValueError(f"unsupported stream manifest contract: {mpath}")
        stream_split = "valid" if split in ("validation", "valid") else "train"
        spec = manifest["splits"][stream_split]
        self.manifest = manifest
        self.manifest_path = mpath
        self.manifest_sha256 = _sha256_file(mpath)
        self.split = split
        self.stream_split = stream_split
        self.sequence = sequence
        self.seed = int(seed)
        self.spec = spec
        self.start = int(spec["start_token"])
        self.input_tokens = int(spec["input_tokens"])

        cache_root = Path(os.environ.get("ARCHLAB_DATA_CACHE", Path.home() / ".cache" / "archlab"))
        cache_path = cache_root / "stream_sha256_cache.json"
        sha_cache = json.loads(cache_path.read_text()) if (verify_sha256 and cache_path.is_file()) else {}
        cache_dirty = False
        self.shard_paths: list[Path] = []
        self.mmaps: list[np.memmap] = []
        self.ends: list[int] = []
        total = 0
        shards_dir = mpath.parent / "shards"
        for entry in spec["files"]:
            name = entry["name"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.bin", name) or ".." in name:
                raise ValueError(f"bad shard name: {name}")
            spath = (shards_dir / name).resolve(strict=True)
            st = spath.stat()
            if st.st_size != int(entry["bytes"]):
                raise ValueError(f"shard size mismatch: {spath}")
            with spath.open("rb") as f:
                hdr = struct.unpack("<256i", f.read(self.HEADER_BYTES))
            if hdr[0] != self.MAGIC or hdr[1] != 1 or int(hdr[2]) != int(entry["tokens"]) or any(hdr[3:]):
                raise ValueError(f"invalid shard header: {spath}")
            if verify_sha256:
                ckey = f"{spath}:{st.st_size}:{st.st_mtime_ns}"
                got_sha = sha_cache.get(ckey)
                if got_sha != entry["sha256"]:
                    got_sha = _sha256_file(spath)
                    if got_sha != entry["sha256"]:
                        raise ValueError(f"shard sha256 mismatch: {spath}")
                    sha_cache[ckey] = got_sha
                    cache_dirty = True
            cnt = int(entry["tokens"])
            self.shard_paths.append(spath)
            self.mmaps.append(np.memmap(spath, mode="r", dtype="<u2", offset=self.HEADER_BYTES, shape=(cnt,)))
            total += cnt
            self.ends.append(total)
            if total >= self.start + self.input_tokens + 1:
                break
        if self.start + self.input_tokens + 1 > total:
            raise ValueError("stream split lacks declared input_tokens + lookahead")
        if cache_dirty:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(sha_cache, sort_keys=True))
            tmp.replace(cache_path)

        self._bisect_right = bisect.bisect_right
        self.total_rows = (self.input_tokens + sequence - 1) // sequence
        self.num_windows = min(int(max_rows), self.total_rows) if max_rows else self.total_rows
        self.windows = range(self.num_windows)
        if stream_split == "train" and self.seed > 0:
            self.row_permutation = np.random.RandomState(self.seed).permutation(self.input_tokens // sequence).astype(np.int64)
        else:
            self.row_permutation = None
        self.order_sha256 = hashlib.sha256(
            f"stream:{self.manifest_sha256}:{stream_split}:{sequence}:{self.seed}:{self.num_windows}".encode()
        ).hexdigest()

    def assert_disjoint(self, other) -> None:
        if isinstance(other, (ManifestStreamWindows, BinShardWindows)):
            other_paths = set(other.shard_paths) if isinstance(other, ManifestStreamWindows) else {p.resolve() for p in other.files}
            if set(self.shard_paths) & other_paths:
                raise ValueError("train/validation shard overlap")

    def _read(self, begin: int, length: int) -> np.ndarray:
        out = np.empty(length, dtype=np.uint16)
        cursor = 0
        while cursor < length:
            si = self._bisect_right(self.ends, begin)
            prev = self.ends[si - 1] if si else 0
            n = min(length - cursor, self.ends[si] - begin)
            out[cursor : cursor + n] = self.mmaps[si][begin - prev : begin - prev + n]
            begin += n
            cursor += n
        return out

    def _batch(
        self, indices, device, *, wrap: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        idx_list = list(indices)
        seq = self.sequence
        w_arr = np.full((len(idx_list), seq + 1), self.EOT, dtype=np.uint16)
        cnts = np.zeros((len(idx_list),), dtype=np.int32)
        for i, idx in enumerate(idx_list):
            row = int(idx) % self.num_windows if wrap else int(idx)
            if not 0 <= row < self.num_windows:
                continue
            src = (
                int(self.row_permutation[row])
                if (self.row_permutation is not None and row < len(self.row_permutation))
                else row
            )
            cnt = max(0, min(seq, self.input_tokens - row * seq))
            if cnt:
                w_arr[i, : cnt + 1] = self._read(self.start + src * seq, cnt + 1)
                cnts[i] = cnt
        w_gpu = torch.from_numpy(w_arr.view(np.int16)).to(device=device, dtype=torch.long) & 0xFFFF
        cnts_gpu = torch.from_numpy(cnts).to(device=device)
        x = w_gpu[:, :-1].contiguous()
        y = w_gpu[:, 1:].contiguous()
        pos_valid = torch.arange(seq, device=device)[None, :] < cnts_gpu[:, None]
        mask = ((y != self.EOT) & pos_valid).float()
        return x, y, mask, pos_valid, int(cnts.sum())

    def batch(self, indices, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._batch(indices, device, wrap=True)[:3]

    def packed_batch(
        self, indices, device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]:
        """Read one finite batch with TrainNova's EOT-start document packing."""
        x, y, mask, valid, count = self._batch(indices, device, wrap=False)
        input_validity = None
        if count != x.numel():
            # The lookahead is the last real label, and never a padded input.
            x = x.masked_fill(~valid, self.EOT)
            input_validity = valid
        positions = torch.arange(self.sequence, device=device).expand_as(x)
        starts = (x == self.EOT) & valid & (positions != 0)
        if input_validity is not None:
            starts |= ~valid & torch.nn.functional.pad(valid[:, :-1], (1, 0))
        document_ids = starts.cumsum(dim=1, dtype=torch.int32)
        segment_start = torch.where(starts, positions, 0).cummax(dim=1).values
        position_ids = positions - segment_start
        return x, y, mask, {
            "doc_id": document_ids,
            "position_ids": position_ids,
            "input_validity": input_validity,
        }

    def receipt(self) -> dict[str, object]:
        return dict(
            format="mcore-fineweb-gpt2-stream-v1",
            dataset=self.manifest.get("dataset"),
            tokenizer_fingerprint=self.manifest.get("tokenizer_fingerprint"),
            manifest=str(self.manifest_path),
            manifest_sha256=self.manifest_sha256,
            split=self.split,
            stream_split=self.stream_split,
            shards=len(self.shard_paths),
            windows=self.num_windows,
            sequence=self.sequence,
            order_sha256=self.order_sha256,
            input_tokens=self.input_tokens,
            retained_supervised_tokens=int(self.spec.get("supervised_tokens", self.input_tokens)),
            eot_token_id=self.EOT,
        )


def open_windows(
    root: str | Path,
    split: str,
    sequence: int,
    seed: int = 0,
    max_rows: int = 0,
    val_split: str = "tune",
):
    """Open `MegatronMixWindows`, `ManifestStreamWindows`, `BinShardWindows`, or `ParquetWindows`."""
    if str(root) == "qwen38-383b":
        from archlab.data.megatron_mix import MegatronMixWindows

        return MegatronMixWindows(str(root), split, sequence, seed=seed, max_rows=max_rows)
    p = Path(root)
    if p.is_dir() and (p / "megatron-mix.json").is_file():
        from archlab.data.megatron_mix import MegatronMixWindows

        return MegatronMixWindows(p, split, sequence, seed=seed, max_rows=max_rows)
    if p.is_file() and p.suffix == ".json":
        head = json.loads(p.read_text(encoding="utf-8"))
        if head.get("format") == "megatron-mix-v1":
            from archlab.data.megatron_mix import MegatronMixWindows

            return MegatronMixWindows(p, split, sequence, seed=seed, max_rows=max_rows)
    if (p.is_file() and p.suffix == ".json") or (p.is_dir() and any(p.glob("manifest-*.json"))):
        return ManifestStreamWindows(root, split, sequence, seed=seed, max_rows=max_rows, val_split=val_split)
    shards_dir = p / "shards" if (p / "shards").is_dir() else p
    if any(shards_dir.glob("*train*.bin")) or any(shards_dir.glob("*val*.bin")):
        return BinShardWindows(root, split, sequence, seed=seed, max_rows=max_rows, val_split=val_split)
    return ParquetWindows(root, split, sequence, seed, max_rows)
