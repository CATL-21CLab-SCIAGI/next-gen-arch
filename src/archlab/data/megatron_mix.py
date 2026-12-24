"""Zero-copy memmap multi-domain reader for the 383.4B pre-tokenized Qwen3.8 Megatron `.bin` corpus."""

from __future__ import annotations

import bisect
import glob
import hashlib
import json
import os
import queue
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

QWEN38_EOS_ID = 248044
DEFAULT_RESERVE_VAL_TOKENS = 4_194_304

QWEN38_383B_SPEC: dict[str, object] = {
    "format": "megatron-mix-v1",
    "preset": "qwen38-383b",
    "eos_token_id": QWEN38_EOS_ID,
    "tokenizer": "",
    "domains": [
        {
            "name": "fineweb_edu",
            "train_glob": "data/fineweb-edu-100b-qwen38-de4b8e4d43b9/train/part-*.bin",
            "val_glob": "data/fineweb-edu-100b-qwen38-de4b8e4d43b9/val/part-*.bin",
            "reserve_val_tokens": 0,
            "stage1_weight": 0.30,
            "stage2_weight": 0.12,
        },
        {
            "name": "nemotron_rqa",
            "train_glob": "data/nemotron-pretraining-specialized-v1-indexed/shards/Nemotron-Pretraining-Specialized-v1/Nemotron-Pretraining-RQA/*.bin",
            "val_glob": None,
            "reserve_val_tokens": DEFAULT_RESERVE_VAL_TOKENS,
            "stage1_weight": 0.28,
            "stage2_weight": 0.22,
        },
        {
            "name": "nemotron_stem",
            "train_glob": "data/nemotron-pretraining-specialized-v1-indexed/shards/Nemotron-Pretraining-Specialized-v1/Nemotron-Pretraining-STEM-SFT/*.bin",
            "val_glob": None,
            "reserve_val_tokens": DEFAULT_RESERVE_VAL_TOKENS,
            "stage1_weight": 0.22,
            "stage2_weight": 0.28,
        },
        {
            "name": "nemotron_math",
            "train_glob": "data/nemotron-pretraining-specialized-v1-indexed/shards/Nemotron-Pretraining-Specialized-v1/Nemotron-Pretraining-Math-Textbooks/*.bin",
            "val_glob": None,
            "reserve_val_tokens": DEFAULT_RESERVE_VAL_TOKENS,
            "stage1_weight": 0.09,
            "stage2_weight": 0.17,
        },
        {
            "name": "nemotron_reasoning",
            "train_glob": "data/nemotron-pretraining-specialized-v1-indexed/shards/Nemotron-Pretraining-Specialized-v1/Nemotron-Pretraining-InfiniByte-Reasoning/*.bin",
            "val_glob": None,
            "reserve_val_tokens": DEFAULT_RESERVE_VAL_TOKENS,
            "stage1_weight": 0.06,
            "stage2_weight": 0.14,
        },
        {
            "name": "nemotron_wiki",
            "train_glob": "data/nemotron-pretraining-specialized-v1-indexed/shards/Nemotron-Pretraining-Specialized-v1/Nemotron-Pretraining-Wiki-Rewrite/*.bin",
            "val_glob": None,
            "reserve_val_tokens": DEFAULT_RESERVE_VAL_TOKENS,
            "stage1_weight": 0.03,
            "stage2_weight": 0.03,
        },
        {
            "name": "nemotron_scicode",
            "train_glob": "data/nemotron-pretraining-specialized-v1-indexed/shards/Nemotron-Pretraining-Specialized-v1/Nemotron-Pretraining-Scientific-Coding/*.bin",
            "val_glob": None,
            "reserve_val_tokens": DEFAULT_RESERVE_VAL_TOKENS,
            "stage1_weight": 0.02,
            "stage2_weight": 0.04,
        },
    ],
}


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


class _FeistelPermuter:
    """Stateless O(1)-memory bijection over `[0, total_windows)` per epoch via cycle-walking Feistel."""

    def __init__(self, n: int, seed: int):
        if n <= 0:
            raise ValueError("total_windows must be positive")
        self.n = int(n)
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        bits = max(2, (self.n - 1).bit_length())
        if bits % 2 == 1:
            bits += 1
        self.half_bits = bits // 2
        self.half_mask = (1 << self.half_bits) - 1

    def _feistel(self, val: int, epoch_seed: int) -> int:
        L = (val >> self.half_bits) & self.half_mask
        R = val & self.half_mask
        for r in range(4):
            f = _splitmix64(R ^ epoch_seed ^ (r * 0xD6E8FEB86659FD93)) & self.half_mask
            L, R = R, L ^ f
        return (L << self.half_bits) | R

    def map_index(self, idx: int) -> int:
        if self.n == 1:
            return 0
        epoch, pos = divmod(idx, self.n)
        if self.seed == 0 and epoch == 0:
            return pos
        epoch_seed = _splitmix64(self.seed ^ (epoch * 0x9E3779B97F4A7C15))
        x = pos
        while True:
            x = self._feistel(x, epoch_seed)
            if x < self.n:
                return x


class _StripedBlockPermuter:
    """O(1) stateless bijection that groups random contiguous blocks into cache-friendly stripes.

    Partitions `[0, n)` into `n_full_blocks = n // block_windows` contiguous blocks plus an optional
    remainder tail. Block IDs are permuted per epoch via `_FeistelPermuter`, and within each stripe
    of `stripe_blocks` blocks consecutive draws cycle across distinct blocks at `inner_pos = 0, 1, ...`
    so each 2 MiB block fetch amortizes across `block_windows` draws while keeping steps diverse.
    """

    def __init__(self, n: int, seed: int, block_windows: int = 256, stripe_blocks: int = 32):
        if n <= 0 or block_windows < 1 or stripe_blocks < 1:
            raise ValueError("invalid striped permuter geometry")
        self.n = int(n)
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.block_windows = int(block_windows)
        self.stripe_blocks = int(stripe_blocks)
        self.n_full_blocks = self.n // self.block_windows
        self.n_full_items = self.n_full_blocks * self.block_windows
        self.stripe_items = self.stripe_blocks * self.block_windows
        self.block_perm = _FeistelPermuter(max(1, self.n_full_blocks), self.seed)

    def map_index(self, idx: int) -> int:
        if self.n == 1:
            return 0
        epoch, pos = divmod(int(idx), self.n)
        if pos >= self.n_full_items or self.n_full_blocks == 0:
            return pos
        stripe_idx, offset = divmod(pos, self.stripe_items)
        stripe_base = stripe_idx * self.stripe_blocks
        g = min(self.stripe_blocks, self.n_full_blocks - stripe_base)
        inner_pos, slot = divmod(offset, g)
        blk = self.block_perm.map_index(epoch * self.n_full_blocks + stripe_base + slot)
        return blk * self.block_windows + inner_pos


@dataclass(frozen=True)
class _BinSegment:
    path: Path
    resolved: Path
    start_tok: int
    num_tok: int
    n_windows: int
    cum_start: int


class _DomainReader:
    """Reader for one domain across byte-disjoint `.bin` intervals (striped `os.pread` cache or memmap)."""

    def __init__(
        self,
        name: str,
        segments: list[tuple[Path, int, int]],
        sequence: int,
        seed: int,
        shuffle: bool,
        *,
        block_windows: int = 256,
        stripe_blocks: int = 32,
        cache_blocks: int | None = None,
    ):
        self.name = name
        self.sequence = int(sequence)
        self.block_windows = int(block_windows)
        self.stripe_blocks = int(stripe_blocks)
        self.segments: list[_BinSegment] = []
        self._mmaps: list[np.memmap] = []
        self._fds: list[int] = []
        self._cum_ends: list[int] = []
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._inflight: dict[tuple[int, int], threading.Event] = {}
        self._cache_lock = threading.Lock()
        self._cache_maxsize = max(48, self.stripe_blocks + 16) if cache_blocks is None else max(1, int(cache_blocks))
        self._closed = False
        cur = 0
        self.total_tokens = 0
        for p, start_tok, num_tok in segments:
            n_win = max(0, (int(num_tok) - 1) // self.sequence)
            if n_win <= 0:
                continue
            rp = p.resolve()
            self.segments.append(_BinSegment(p, rp, int(start_tok), int(num_tok), n_win, cur))
            cur += n_win
            self._cum_ends.append(cur)
            self.total_tokens += int(num_tok)
        if cur == 0:
            raise ValueError(f"Domain {name!r} has zero complete windows for sequence={sequence}")
        self.total_windows = cur
        dom_seed = (int(seed) ^ int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")) if shuffle else 0
        self.use_striped = bool(shuffle and self.total_windows >= self.block_windows * 4)
        if self.use_striped:
            self.perm: _FeistelPermuter | _StripedBlockPermuter = _StripedBlockPermuter(
                self.total_windows, dom_seed, block_windows=self.block_windows, stripe_blocks=self.stripe_blocks
            )
            for seg in self.segments:
                self._fds.append(os.open(seg.resolved, os.O_RDONLY))
        else:
            self.perm = _FeistelPermuter(self.total_windows, dom_seed)
            for seg in self.segments:
                total_file_tok = seg.resolved.stat().st_size // 4
                self._mmaps.append(np.memmap(seg.resolved, dtype="<i4", mode="r", shape=(total_file_tok,)))

    def _pread_block(self, si: int, block_start_win: int) -> np.ndarray:
        seg = self.segments[si]
        fd = self._fds[si]
        count = min(self.block_windows, seg.n_windows - block_start_win)
        n_tok = count * self.sequence + 1
        n_bytes = n_tok * 4
        byte_off = (seg.start_tok + block_start_win * self.sequence) * 4
        buf = bytearray(n_bytes)
        mv = memoryview(buf)
        done = 0
        while done < n_bytes:
            chunk = os.pread(fd, n_bytes - done, byte_off + done)
            if not chunk:
                raise EOFError(
                    f"Short pread on {seg.resolved} at offset {byte_off + done}: got {done}/{n_bytes} bytes"
                )
            end = done + len(chunk)
            mv[done:end] = chunk
            done = end
        return np.frombuffer(buf, dtype="<i4")

    def _get_block(self, si: int, block_start_win: int) -> np.ndarray:
        key = (si, block_start_win)
        while True:
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    return cached
                ev = self._inflight.get(key)
                if ev is None:
                    ev = threading.Event()
                    self._inflight[key] = ev
                    owner = True
                else:
                    owner = False
            if owner:
                break
            ev.wait()
        arr: np.ndarray | None = None
        try:
            arr = self._pread_block(si, block_start_win)
            return arr
        finally:
            with self._cache_lock:
                if arr is not None:
                    self._cache[key] = arr
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_maxsize:
                        self._cache.popitem(last=False)
                done_ev = self._inflight.pop(key, None)
                if done_ev is not None:
                    done_ev.set()

    def read_window(self, draw_idx: int, out_row: np.ndarray) -> None:
        w = self.perm.map_index(int(draw_idx))
        si = bisect.bisect_right(self._cum_ends, w)
        seg = self.segments[si]
        local_w = w - seg.cum_start
        if self.use_striped:
            block_start = (local_w // self.block_windows) * self.block_windows
            in_block = local_w - block_start
            blk = self._get_block(si, block_start)
            off = in_block * self.sequence
            out_row[:] = blk[off : off + self.sequence + 1]
            return
        off = seg.start_tok + local_w * self.sequence
        out_row[:] = self._mmaps[si][off : off + self.sequence + 1]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        fds, self._fds = self._fds, []
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        with self._cache_lock:
            self._cache.clear()
        self._mmaps.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _build_macro_schedule(weights: list[float], period: int, seed: int) -> tuple[list[int], list[int], list[list[int]]]:
    """Build deterministic shuffled length-`period` domain schedule + O(1) prefix count table."""
    total_w = sum(max(0.0, float(w)) for w in weights)
    if total_w <= 0.0:
        raise ValueError("Stage domain weights must sum to > 0")
    norm_w = [max(0.0, float(w)) / total_w for w in weights]
    raw = [w * period for w in norm_w]
    counts = [int(x) for x in raw]
    rem = period - sum(counts)
    order = sorted(range(len(weights)), key=lambda i: -(raw[i] - counts[i]))
    for i in order[:rem]:
        counts[i] += 1
    sched: list[int] = []
    for d, c in enumerate(counts):
        sched.extend([d] * c)
    # Deterministic Fisher-Yates shuffle without relying on Python hash randomization
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    perm = rng.permutation(len(sched))
    sched = [sched[int(i)] for i in perm]
    # prefix_counts[d][pos] = occurrences of domain d in sched[:pos], len = period + 1
    prefix: list[list[int]] = [[0] * (period + 1) for _ in range(len(weights))]
    for pos, d in enumerate(sched):
        for k in range(len(weights)):
            prefix[k][pos + 1] = prefix[k][pos] + (1 if k == d else 0)
    return sched, counts, prefix


def _resolve_domain_segments(
    entry: dict[str, object], split: str
) -> list[tuple[Path, int, int]]:
    train_files = [Path(p) for p in sorted(glob.glob(str(entry["train_glob"])))]
    if not train_files:
        raise FileNotFoundError(f"No .bin files matched train_glob for domain {entry['name']!r}: {entry['train_glob']}")
    reserve = int(entry.get("reserve_val_tokens", 0))
    val_glob = entry.get("val_glob")
    if val_glob:
        val_files = [Path(p) for p in sorted(glob.glob(str(val_glob)))]
        if not val_files:
            raise FileNotFoundError(f"No .bin files matched val_glob for domain {entry['name']!r}: {val_glob}")
        target_files = train_files if split == "train" else val_files
        segs: list[tuple[Path, int, int]] = []
        for p in target_files:
            sz = p.stat().st_size
            if sz % 4 != 0:
                raise ValueError(f"Expected int32 .bin file size divisible by 4: {p} ({sz})")
            segs.append((p, 0, sz // 4))
        return segs

    if reserve <= 0:
        raise ValueError(f"Domain {entry['name']!r} lacks val_glob and has reserve_val_tokens={reserve}")
    last = train_files[-1]
    last_tok = last.stat().st_size // 4
    if last_tok <= reserve:
        raise ValueError(f"Final shard {last} has only {last_tok} tokens <= reserve_val_tokens={reserve}")
    if split == "train":
        segs = []
        for p in train_files[:-1]:
            sz = p.stat().st_size
            if sz % 4 != 0:
                raise ValueError(f"Expected int32 .bin file size divisible by 4: {p}")
            segs.append((p, 0, sz // 4))
        segs.append((last, 0, last_tok - reserve))
        return segs
    return [(last, last_tok - reserve, reserve)]


def load_mix_spec(path_or_preset: str | Path) -> dict[str, object]:
    if str(path_or_preset) == "qwen38-383b":
        return QWEN38_383B_SPEC
    p = Path(path_or_preset)
    if p.is_dir() and (p / "megatron-mix.json").is_file():
        p = p / "megatron-mix.json"
    return json.loads(p.read_text(encoding="utf-8"))


class MegatronMixWindows:
    """Multi-domain memmap token window reader over pre-tokenized `int32` Megatron `.bin` shards."""

    PERIOD = 1000

    def __init__(
        self,
        spec_or_path: str | Path | dict[str, object],
        split: str,
        sequence: int,
        seed: int = 42,
        max_rows: int = 0,
        *,
        stage2_start_window: int | None = None,
        block_windows: int = 256,
        stripe_blocks: int = 32,
        cache_blocks: int | None = None,
    ):
        if type(sequence) is not int or sequence < 1 or max_rows < 0:
            raise ValueError("invalid sequence or max_rows")
        spec = spec_or_path if isinstance(spec_or_path, dict) else load_mix_spec(spec_or_path)
        if spec.get("format") != "megatron-mix-v1":
            raise ValueError(f"Unsupported megatron mix spec format: {spec.get('format')!r}")
        self.spec = spec
        self.split = "validation" if split in ("validation", "valid", "val") else "train"
        self.sequence = int(sequence)
        self.seed = int(seed)
        self.eos_token_id = int(spec.get("eos_token_id", QWEN38_EOS_ID))
        self.stage2_start_window = stage2_start_window
        self.block_windows = int(block_windows)
        self.stripe_blocks = int(stripe_blocks)

        self.domains: list[_DomainReader] = []
        self.domain_index: dict[str, int] = {}
        s1_weights: list[float] = []
        s2_weights: list[float] = []
        shuffle_doms = self.split == "train" and self.seed != 0
        for idx, entry in enumerate(spec["domains"]):
            segs = _resolve_domain_segments(entry, self.split)
            dom = _DomainReader(
                str(entry["name"]),
                segs,
                self.sequence,
                self.seed + idx * 131,
                shuffle=shuffle_doms,
                block_windows=self.block_windows,
                stripe_blocks=self.stripe_blocks,
                cache_blocks=cache_blocks,
            )
            self.domain_index[dom.name] = len(self.domains)
            self.domains.append(dom)
            s1_weights.append(float(entry.get("stage1_weight", 1.0)))
            s2_weights.append(float(entry.get("stage2_weight", entry.get("stage1_weight", 1.0))))

        self.sched1, self.counts1, self.prefix1 = _build_macro_schedule(s1_weights, self.PERIOD, self.seed + 11)
        self.sched2, self.counts2, self.prefix2 = _build_macro_schedule(s2_weights, self.PERIOD, self.seed + 29)
        self.total_windows = sum(d.total_windows for d in self.domains)
        if max_rows and max_rows < self.total_windows:
            self.total_windows = int(max_rows)
        self.total_tokens = sum(d.total_tokens for d in self.domains)
        # Expose `len(windows)` cleanly while marking `shard_windows = None` so pretrain skips uint16 fixed shortcut.
        self.windows = range(self.total_windows)
        hash_payload: dict[str, object] = {
            "preset": spec.get("preset", "custom"),
            "split": self.split,
            "seq": self.sequence,
            "seed": self.seed,
            "domains": [(d.name, d.total_windows, d.total_tokens) for d in self.domains],
        }
        if any(d.use_striped for d in self.domains):
            hash_payload["block_windows"] = self.block_windows
            hash_payload["stripe_blocks"] = self.stripe_blocks
        self.order_sha256 = hashlib.sha256(json.dumps(hash_payload, sort_keys=True).encode()).hexdigest()

    def close(self) -> None:
        for dom in self.domains:
            dom.close()

    def assert_disjoint(self, other) -> None:
        if not isinstance(other, MegatronMixWindows):
            return
        self_segs: dict[Path, list[tuple[int, int]]] = {}
        for dom in self.domains:
            for seg in dom.segments:
                self_segs.setdefault(seg.resolved, []).append((seg.start_tok, seg.start_tok + seg.num_tok))
        for dom in other.domains:
            for seg in dom.segments:
                other_a, other_b = seg.start_tok, seg.start_tok + seg.num_tok
                for sa, sb in self_segs.get(seg.resolved, ()):
                    if max(sa, other_a) < min(sb, other_b):
                        raise ValueError(f"train/validation byte-range overlap in {seg.resolved}: [{sa},{sb}) vs [{other_a},{other_b})")

    def _consumed(self, prefix: list[list[int]], counts: list[int], n_win: int, dom_idx: int) -> int:
        if n_win <= 0:
            return 0
        tiles, pos = divmod(n_win, self.PERIOD)
        return tiles * counts[dom_idx] + prefix[dom_idx][pos]

    def _route_window(self, global_idx: int, *, stage: int | None = None) -> tuple[int, int]:
        g = int(global_idx)
        use_s2 = (
            stage == 2
            or (stage is None and self.stage2_start_window is not None and g >= int(self.stage2_start_window))
        )
        if not use_s2:
            tiles, pos = divmod(g, self.PERIOD)
            d = self.sched1[pos]
            draw = tiles * self.counts1[d] + self.prefix1[d][pos]
            return d, draw
        s2_origin = 0 if self.stage2_start_window is None else min(g, int(self.stage2_start_window))
        g_rel = g - s2_origin
        tiles, pos = divmod(g_rel, self.PERIOD)
        d = self.sched2[pos]
        offset = self._consumed(self.prefix1, self.counts1, s2_origin, d)
        draw = offset + tiles * self.counts2[d] + self.prefix2[d][pos]
        return d, draw

    def batch_numpy(self, indices, *, stage: int | None = None) -> np.ndarray:
        idx_list = [int(i) for i in indices]
        arr = np.empty((len(idx_list), self.sequence + 1), dtype=np.int32)
        eff_stage = 1 if self.split == "validation" else stage
        for row, g_idx in enumerate(idx_list):
            d, draw = self._route_window(g_idx, stage=eff_stage)
            self.domains[d].read_window(draw, arr[row])
        return arr

    def batch(
        self, indices, device, *, stage: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        arr = self.batch_numpy(indices, stage=stage)
        values = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        masks_t = torch.ones((arr.shape[0], self.sequence), device=device, dtype=torch.float32)
        return values[:, :-1].contiguous(), values[:, 1:].contiguous(), masks_t

    def domain_val_batch(
        self, domain_name: str, indices, device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.domain_index[domain_name]
        dom = self.domains[d]
        idx_list = [int(i) for i in indices]
        arr = np.empty((len(idx_list), self.sequence + 1), dtype=np.int32)
        for row, draw in enumerate(idx_list):
            dom.read_window(draw, arr[row])
        values = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        masks_t = torch.ones((len(idx_list), self.sequence), device=device, dtype=torch.float32)
        return values[:, :-1].contiguous(), values[:, 1:].contiguous(), masks_t

    def receipt(self) -> dict[str, object]:
        return {
            "format": "megatron-mix-v1",
            "preset": self.spec.get("preset", "custom"),
            "split": self.split,
            "eos_token_id": self.eos_token_id,
            "sequence": self.sequence,
            "windows": self.total_windows,
            "total_tokens": self.total_tokens,
            "order_sha256": self.order_sha256,
            "domains": {
                d.name: {"windows": d.total_windows, "tokens": d.total_tokens, "segments": len(d.segments)}
                for d in self.domains
            },
        }


_TEXT_ERR_SENTINEL = object()


class AsyncTextStepPrefetcher:
    """Overlaps parallel OSS text-window reads behind GPU compute without changing sample order."""

    def __init__(
        self,
        dataset: MegatronMixWindows,
        begin_step: int,
        end_step: int,
        accumulation: int,
        microbatch: int,
        world: int,
        rank: int,
        stage2_start_step: int,
        mm_indices_fn: Callable[[int, int], set[int]] | None = None,
        *,
        device: torch.device | None = None,
        prefetch_steps: int = 4,
        num_workers: int = 16,
    ):
        self.dataset = dataset
        self.begin_step = int(begin_step)
        self.end_step = int(end_step)
        self.accumulation = int(accumulation)
        self.microbatch = int(microbatch)
        self.world = int(world)
        self.rank = int(rank)
        self.stage2_start_step = int(stage2_start_step)
        self.mm_indices_fn = mm_indices_fn
        self._device = device
        self._pin = bool(torch.cuda.is_available() and device is not None and device.type == "cuda")
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch_steps)))
        self._stop = threading.Event()
        self._exc: BaseException | None = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(num_workers)), thread_name_prefix="text-io")
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _read_micro(self, step: int, micro: int, cur_stage: int) -> tuple[int, np.ndarray]:
        base = (step * self.accumulation + micro) * self.microbatch * self.world + self.rank * self.microbatch
        return micro, self.dataset.batch_numpy(range(base, base + self.microbatch), stage=cur_stage)

    def _worker(self) -> None:
        try:
            if self._device is not None and self._device.type == "cuda":
                torch.cuda.set_device(self._device)
            for step in range(self.begin_step, self.end_step):
                if self._stop.is_set():
                    return
                cur_stage = 2 if step >= self.stage2_start_step else 1
                mm_idx = self.mm_indices_fn(step, cur_stage) if self.mm_indices_fn is not None else set()
                micros = [m for m in range(self.accumulation) if m not in mm_idx]
                futs = [self._pool.submit(self._read_micro, step, m, cur_stage) for m in micros]
                bundle: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for fut in futs:
                    if self._stop.is_set():
                        return
                    micro, arr = fut.result()
                    vals = torch.from_numpy(arr).to(dtype=torch.long)
                    x_cpu = vals[:, :-1].contiguous()
                    y_cpu = vals[:, 1:].contiguous()
                    if self._pin:
                        x_cpu = x_cpu.pin_memory()
                        y_cpu = y_cpu.pin_memory()
                    bundle[micro] = (x_cpu, y_cpu)
                while not self._stop.is_set():
                    try:
                        self._queue.put((step, bundle), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover
            self._exc = exc
            while not self._stop.is_set():
                try:
                    self._queue.put((_TEXT_ERR_SENTINEL, None), timeout=0.1)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        continue

    def next_step(
        self, step: int, device: torch.device, *, doc_mask: bool
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]]:
        from archlab.data.windows import compute_doc_ids

        while True:
            if self._exc is not None:
                raise RuntimeError("Text prefetcher worker failed") from self._exc
            try:
                got_step, bundle = self._queue.get(timeout=1.0)
                break
            except queue.Empty:
                if self._stop.is_set() and self._exc is None:
                    raise RuntimeError("Text prefetcher stopped before delivering step") from None
        if got_step is _TEXT_ERR_SENTINEL or self._exc is not None:
            raise RuntimeError("Text prefetcher worker failed") from self._exc
        if int(got_step) != int(step):
            raise RuntimeError(f"Text prefetcher step mismatch: expected {step}, got {got_step}")
        nb = device.type == "cuda"
        out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]] = {}
        for micro, (x_cpu, y_cpu) in bundle.items():
            x_dev = x_cpu.to(device=device, non_blocking=nb)
            y_dev = y_cpu.to(device=device, non_blocking=nb)
            mask_dev = torch.ones_like(x_dev, dtype=torch.float32)
            extra = {"doc_id": compute_doc_ids(x_dev, eot_token_id=self.dataset.eos_token_id) if doc_mask else None}
            out[micro] = (x_dev, y_dev, mask_dev, extra)
        return out

    def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._pool.shutdown(wait=False, cancel_futures=True)


__all__ = ["AsyncTextStepPrefetcher", "MegatronMixWindows", "QWEN38_383B_SPEC", "QWEN38_EOS_ID", "load_mix_spec"]
