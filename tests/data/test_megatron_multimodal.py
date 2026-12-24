"""Unit tests for MegatronMixWindows (383B Qwen3.8 reader) and MultimodalPackedDataset."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from archlab.data.megatron_mix import (
    AsyncTextStepPrefetcher,
    MegatronMixWindows,
    _FeistelPermuter,
    _StripedBlockPermuter,
)
from archlab.data.multimodal import (
    EOS_ID,
    IMAGE_PAD_ID,
    VISION_END_ID,
    VISION_START_ID,
    AsyncMultimodalPrefetcher,
    MultimodalPackedDataset,
)
from archlab.data.windows import compute_doc_ids, open_windows


def _write_i32_shard(path: Path, values: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    values.astype("<i4").tofile(path)
    return path


def test_feistel_permuter_is_exact_bijection() -> None:
    for n in (1, 17, 100, 127, 1000):
        p = _FeistelPermuter(n, seed=12345)
        mapped = [p.map_index(i) for i in range(n)]
        assert len(set(mapped)) == n
        assert min(mapped) == 0 and max(mapped) == n - 1
        # Epoch 1 is also an exact bijection distinct from epoch 0 (for n > 1)
        mapped_e1 = [p.map_index(n + i) for i in range(n)]
        assert len(set(mapped_e1)) == n
        if n > 4:
            assert mapped_e1 != mapped


def test_megatron_mix_disjoint_stages_and_resume_determinism(tmp_path: Path) -> None:
    # Domain A: separate val shard, token range [0..50000)
    a_tr = _write_i32_shard(tmp_path / "a_train.bin", np.arange(0, 40_000, dtype=np.int32))
    a_va = _write_i32_shard(tmp_path / "a_val.bin", np.arange(100_000, 110_000, dtype=np.int32))
    # Domain B: shared shard with last 4,096 tokens strictly reserved for val
    b_all = np.arange(200_000, 224_096, dtype=np.int32)
    b_sh = _write_i32_shard(tmp_path / "b_part.bin", b_all)

    spec = {
        "format": "megatron-mix-v1",
        "preset": "test-mix",
        "eos_token_id": 248044,
        "domains": [
            {
                "name": "dom_a",
                "train_glob": str(a_tr),
                "val_glob": str(a_va),
                "reserve_val_tokens": 0,
                "stage1_weight": 0.8,
                "stage2_weight": 0.2,
            },
            {
                "name": "dom_b",
                "train_glob": str(b_sh),
                "val_glob": None,
                "reserve_val_tokens": 4096,
                "stage1_weight": 0.2,
                "stage2_weight": 0.8,
            },
        ],
    }
    mix_path = tmp_path / "megatron-mix.json"
    mix_path.write_text(json.dumps(spec))

    tr = open_windows(mix_path, "train", sequence=32, seed=99)
    va = open_windows(mix_path, "validation", sequence=32, seed=0)
    assert isinstance(tr, MegatronMixWindows)
    tr.assert_disjoint(va)

    # Validation tokens for dom_b must come strictly from [220_000..224_096)
    vx, vy, _ = va.domain_val_batch("dom_b", range(4), torch.device("cpu"))
    assert int(vx.min()) >= 220_000 and int(vy.max()) < 224_096

    # Training Stage 1 vs Stage 2 proportion check & zero window overlap on transition
    tr.stage2_start_window = 1000
    s1_a = s1_b = 0
    seen_b_vals: set[int] = set()
    for g in range(1000):
        d, _ = tr._route_window(g)
        if d == 0:
            s1_a += 1
        else:
            s1_b += 1
        x, _, _ = tr.batch([g], torch.device("cpu"))
        if d == 1:
            seen_b_vals.add(int(x[0, 0]))
    assert s1_a == 800 and s1_b == 200

    # Stage 2 shifts weights to 20/80 across the full 1,000-slot cycle and continues draws cleanly.
    s2_b = 0
    for g in range(1000, 2000):
        d, _ = tr._route_window(g)
        if d == 1:
            s2_b += 1
            if s2_b <= 400:
                x, _, _ = tr.batch([g], torch.device("cpu"))
                assert int(x[0, 0]) not in seen_b_vals
    assert s2_b == 800

    # Direct lookup at index 1050 from fresh reader matches continuous reader bit-for-bit
    tr_resumed = MegatronMixWindows(mix_path, "train", sequence=32, seed=99, stage2_start_window=1000)
    x1, y1, m1 = tr.batch([1050, 1051], torch.device("cpu"))
    x2, y2, m2 = tr_resumed.batch([1050, 1051], torch.device("cpu"))
    assert torch.equal(x1, x2) and torch.equal(y1, y2) and torch.equal(m1, m2)


def _webp_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="WEBP")
    return buf.getvalue()


def test_multimodal_packed_dataset_and_async_prefetcher(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            ("sample_id", pa.string()),
            ("source", pa.string()),
            ("input_ids", pa.list_(pa.int32())),
            ("loss_mask", pa.list_(pa.uint8())),
            ("image_bytes", pa.list_(pa.binary())),
            ("image_grid_hw", pa.list_(pa.list_(pa.int32()))),
            ("meta_json", pa.string()),
        ]
    )
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    rows = []
    for i in range(12):
        # Mix grid shapes: [2, 3] (6 toks) and [3, 2] (6 toks)
        gh, gw = (2, 3) if i % 2 == 0 else (3, 2)
        wb = _webp_bytes(gw * 40 - 3, gh * 40 - 5, (i * 17 % 255, 80, 160))
        vis = [VISION_START_ID] + [IMAGE_PAD_ID] * (gh * gw) + [VISION_END_ID]
        prompt = [100 + i, 101 + i]
        ans = [200 + i, 201 + i, EOS_ID]
        ids = vis + prompt + ans
        msk = [0] * (len(vis) + len(prompt)) + [1] * len(ans)
        rows.append(
            {
                "sample_id": f"s{i}",
                "source": "coco2017",
                "input_ids": ids,
                "loss_mask": msk,
                "image_bytes": [wb],
                "image_grid_hw": [[gh, gw]],
                "meta_json": "{}",
            }
        )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), train_dir / "shard-00000.parquet")

    ds = MultimodalPackedDataset(tmp_path, "train", sequence=64, seed=42, rank=0, world=2)
    pref = AsyncMultimodalPrefetcher(ds, microbatch=2, prefetch=2)
    try:
        x, y, mask, extra = pref.next_batch(torch.device("cpu"))
    finally:
        pref.close()

    assert x.shape == (2, 64) and y.shape == (2, 64) and mask.shape == (2, 64)
    pv, grid = extra["pixel_values"], extra["image_grid_thw"]
    doc_id = extra["doc_id"]
    assert int((x == IMAGE_PAD_ID).sum().item()) == int(pv.shape[0]) == int(grid.prod(-1).sum().item())
    assert pv.dtype == torch.bfloat16
    assert int(mask.sum().item()) > 0
    # Target predicting IMAGE_PAD / VISION_START must never be supervised
    assert float(mask[(y == IMAGE_PAD_ID) | (y == VISION_START_ID) | (y == VISION_END_ID)].sum()) == 0.0
    assert int(doc_id[:, -1].max().item()) >= 1


def test_multimodal_val_interleaving_and_resume_state(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            ("sample_id", pa.string()),
            ("source", pa.string()),
            ("input_ids", pa.list_(pa.int32())),
            ("loss_mask", pa.list_(pa.uint8())),
            ("image_bytes", pa.list_(pa.binary())),
            ("image_grid_hw", pa.list_(pa.list_(pa.int32()))),
            ("meta_json", pa.string()),
        ]
    )

    def _make_rows(prefix: str, count: int, tok_base: int) -> list[dict]:
        out = []
        for i in range(count):
            wb = _webp_bytes(80, 80, (i * 23 % 255, tok_base % 255, 120))
            vis = [VISION_START_ID] + [IMAGE_PAD_ID] * 4 + [VISION_END_ID]
            ids = vis + [tok_base + i, tok_base + 50 + i, EOS_ID]
            msk = [0] * (len(vis) + 1) + [1, 1]
            out.append(
                {
                    "sample_id": f"{prefix}_{i}",
                    "source": prefix,
                    "input_ids": ids,
                    "loss_mask": msk,
                    "image_bytes": [wb],
                    "image_grid_hw": [[2, 2]],
                    "meta_json": "{}",
                }
            )
        return out

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    for si in range(4):
        pq.write_table(
            pa.Table.from_pylist(_make_rows(f"tr{si}", 16, 1000 * (si + 1)), schema=schema),
            train_dir / f"shard-{si:05d}.parquet",
        )
    pq.write_table(pa.Table.from_pylist(_make_rows("coco", 8, 100), schema=schema), val_dir / "coco_val.parquet")
    pq.write_table(pa.Table.from_pylist(_make_rows("doc", 8, 200), schema=schema), val_dir / "docmatix_val.parquet")
    pq.write_table(pa.Table.from_pylist(_make_rows("inet", 8, 300), schema=schema), val_dir / "imagenet_val.parquet")

    # Validation split interleaves rows across all 3 shards even on rank 0 / world 8
    val_ds = MultimodalPackedDataset(tmp_path, "validation", sequence=24, seed=0, rank=0, world=2)
    sources_in_buf = [r["input_ids"][6] // 100 for r in val_ds._rows_buf[:6]]
    assert sources_in_buf == [1, 2, 3, 1, 2, 3]

    # Exact batch continuity across checkpoint save/load via AsyncMultimodalPrefetcher.last_state
    ds1 = MultimodalPackedDataset(tmp_path, "train", sequence=32, seed=77, rank=0, world=2)
    pref1 = AsyncMultimodalPrefetcher(ds1, microbatch=2, prefetch=2)
    try:
        pref1.next_batch(torch.device("cpu"))
        pref1.next_batch(torch.device("cpu"))
        snap = dict(pref1.last_state)
        exp_x, exp_y, exp_m, exp_ex = pref1.next_batch(torch.device("cpu"))
    finally:
        pref1.close()

    ds2 = MultimodalPackedDataset(tmp_path, "train", sequence=32, seed=77, rank=0, world=2)
    ds2.load_state_dict(snap)
    got_x, got_y, got_m, got_px, got_grid = ds2.next_cpu_batch(2)
    assert torch.equal(exp_x, got_x) and torch.equal(exp_y, got_y) and torch.equal(exp_m, got_m)
    assert torch.equal(exp_ex["pixel_values"], got_px) and torch.equal(exp_ex["image_grid_thw"], got_grid)


def test_async_multimodal_prefetcher_propagates_worker_error() -> None:
    import threading

    allow_second = threading.Event()

    class _FailingMMDataset:
        def __init__(self) -> None:
            self.calls = 0

        def state_dict(self) -> dict[str, object]:
            return {"step": self.calls}

        def next_cpu_batch(self, _microbatch: int):
            self.calls += 1
            if self.calls == 1:
                x = torch.zeros((2, 8), dtype=torch.int64)
                return x, x.clone(), torch.ones((2, 8), dtype=torch.float32), torch.empty((0,)), torch.empty((0, 3))
            allow_second.wait(timeout=5.0)
            raise OSError("simulated OSS transient failure")

    pref = AsyncMultimodalPrefetcher(_FailingMMDataset(), microbatch=2, prefetch=1)  # type: ignore[arg-type]
    try:
        pref.next_batch(torch.device("cpu"))
        allow_second.set()
        with pytest.raises(RuntimeError, match="Multimodal prefetcher worker failed"):
            pref.next_batch(torch.device("cpu"))
    finally:
        allow_second.set()
        pref.close()


def test_async_text_step_prefetcher_parity_and_error(tmp_path: Path) -> None:
    a_tr = _write_i32_shard(tmp_path / "a.bin", np.arange(0, 20_000, dtype=np.int32))
    b_tr = _write_i32_shard(tmp_path / "b.bin", np.arange(100_000, 120_000, dtype=np.int32))
    spec = {
        "format": "megatron-mix-v1",
        "preset": "test-text-pref",
        "eos_token_id": 5,
        "domains": [
            {"name": "dom_a", "train_glob": str(a_tr), "val_glob": None, "reserve_val_tokens": 1024, "stage1_weight": 0.7, "stage2_weight": 0.2},
            {"name": "dom_b", "train_glob": str(b_tr), "val_glob": None, "reserve_val_tokens": 1024, "stage1_weight": 0.3, "stage2_weight": 0.8},
        ],
    }
    ds = MegatronMixWindows(spec, "train", sequence=16, seed=17)
    acc, mbs, world, rank = 4, 2, 2, 1
    begin_step, end_step, stage2_step = 2, 6, 4
    def mm_fn(step, _st):
        return {1} if step % 2 == 0 else {0, 3}
    pref = AsyncTextStepPrefetcher(
        ds, begin_step, end_step, acc, mbs, world, rank, stage2_step, mm_fn,
        device=torch.device("cpu"), prefetch_steps=2, num_workers=2,
    )
    try:
        for step in range(begin_step, end_step):
            cur_stage = 2 if step >= stage2_step else 1
            got = pref.next_step(step, torch.device("cpu"), doc_mask=True)
            mm_idx = mm_fn(step, cur_stage)
            assert set(got.keys()) == set(range(acc)) - mm_idx
            for micro in sorted(got):
                base = (step * acc + micro) * mbs * world + rank * mbs
                exp_x, exp_y, exp_m = ds.batch(range(base, base + mbs), torch.device("cpu"), stage=cur_stage)
                exp_doc = compute_doc_ids(exp_x, eot_token_id=ds.eos_token_id)
                gx, gy, gm, gex = got[micro]
                assert torch.equal(gx, exp_x) and torch.equal(gy, exp_y) and torch.equal(gm, exp_m)
                assert torch.equal(gex["doc_id"], exp_doc)
    finally:
        pref.close()

    class _FailingTextDS:
        eos_token_id = 5

        def batch_numpy(self, _indices, *, stage: int | None = None):
            raise OSError("simulated text OSS failure")

    fail_pref = AsyncTextStepPrefetcher(
        _FailingTextDS(), 0, 2, 2, 2, 1, 0, 2, None, device=torch.device("cpu"), prefetch_steps=1, num_workers=1  # type: ignore[arg-type]
    )
    try:
        with pytest.raises(RuntimeError, match="Text prefetcher worker failed"):
            fail_pref.next_step(0, torch.device("cpu"), doc_mask=False)
    finally:
        fail_pref.close()


def test_striped_block_permuter_bijection_and_diversity() -> None:
    for n, bw, sb in ((1, 4, 2), (17, 4, 3), (64, 4, 4), (105, 4, 8), (1100, 8, 32)):
        p = _StripedBlockPermuter(n, seed=12345, block_windows=bw, stripe_blocks=sb)
        m0 = [p.map_index(i) for i in range(n)]
        assert len(set(m0)) == n
        assert min(m0) == 0 and max(m0) == n - 1
        m1 = [p.map_index(n + i) for i in range(n)]
        assert len(set(m1)) == n
        if n >= bw * 2:
            assert m1 != m0
    p32 = _StripedBlockPermuter(1024, seed=77, block_windows=8, stripe_blocks=32)
    first32_blocks = {p32.map_index(i) // 8 for i in range(32)}
    assert len(first32_blocks) == 32
    # Second wave of 32 draws revisits the exact same 32 blocks at inner_pos=1
    second32_blocks = {p32.map_index(32 + i) // 8 for i in range(32)}
    assert second32_blocks == first32_blocks
    assert {p32.map_index(32 + i) % 8 for i in range(32)} == {1}


def test_megatron_mix_striped_block_pread_and_resume(tmp_path: Path) -> None:
    seq = 16
    # 2 shards per domain, with partial final block & reserve_val_tokens so segment boundaries are exercised.
    a0 = _write_i32_shard(tmp_path / "a_0.bin", np.arange(0, 10_000, dtype=np.int32))
    a1 = _write_i32_shard(tmp_path / "a_1.bin", np.arange(10_000, 21_500, dtype=np.int32))
    a_val = _write_i32_shard(tmp_path / "a_val.bin", np.arange(90_000, 92_000, dtype=np.int32))
    b0 = _write_i32_shard(tmp_path / "b_0.bin", np.arange(100_000, 112_000, dtype=np.int32))
    spec = {
        "format": "megatron-mix-v1",
        "preset": "test-striped",
        "eos_token_id": 248044,
        "domains": [
            {
                "name": "dom_a",
                "train_glob": str(tmp_path / "a_[01].bin"),
                "val_glob": str(a_val),
                "reserve_val_tokens": 0,
                "stage1_weight": 0.6,
                "stage2_weight": 0.3,
            },
            {
                "name": "dom_b",
                "train_glob": str(b0),
                "val_glob": None,
                "reserve_val_tokens": 1024,
                "stage1_weight": 0.4,
                "stage2_weight": 0.7,
            },
        ],
    }
    tr = MegatronMixWindows(spec, "train", sequence=seq, seed=42, block_windows=16, stripe_blocks=8, cache_blocks=12)
    va = MegatronMixWindows(spec, "validation", sequence=seq, seed=0, block_windows=16, stripe_blocks=8)
    try:
        assert all(d.use_striped for d in tr.domains)
        assert not any(d.use_striped for d in va.domains)
        tr.assert_disjoint(va)

        # Verify every window read matches raw shard token slices (across both segments and partial tail blocks)
        raw_a = np.concatenate([np.fromfile(a0, dtype="<i4"), np.fromfile(a1, dtype="<i4")])
        raw_b = np.fromfile(b0, dtype="<i4")[:-1024]
        idxs = list(range(0, 1200, 3))
        arr = tr.batch_numpy(idxs, stage=1)
        for row, g_idx in enumerate(idxs):
            d_idx, draw = tr._route_window(g_idx, stage=1)
            dom = tr.domains[d_idx]
            w = dom.perm.map_index(draw)
            if d_idx == 0:
                # Recompute segment offset manually
                n0 = (10_000 - 1) // seq
                if w < n0:
                    off = w * seq
                    exp = raw_a[off : off + seq + 1]
                else:
                    off = 10_000 + (w - n0) * seq
                    exp = raw_a[off : off + seq + 1]
            else:
                off = w * seq
                exp = raw_b[off : off + seq + 1]
            assert np.array_equal(arr[row], exp)

        # Resume determinism with a fresh reader instance
        tr2 = MegatronMixWindows(spec, "train", sequence=seq, seed=42, block_windows=16, stripe_blocks=8, cache_blocks=12)
        try:
            assert tr.order_sha256 == tr2.order_sha256
            assert np.array_equal(arr[:16], tr2.batch_numpy(idxs[:16], stage=1))
        finally:
            tr2.close()
    finally:
        tr.close()
        va.close()
