"""Unit tests for streaming window readers (`ManifestStreamWindows`, `BinShardWindows`, `ParquetWindows`)."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from archlab.data import (
    BinShardWindows,
    ManifestStreamWindows,
    ParquetWindows,
    compute_doc_ids,
    open_windows,
)


def _write_uint16_shard(path: Path, tokens: np.ndarray) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack("<256i", 20240520, 1, int(tokens.size), *([0] * 253))
    raw = hdr + tokens.astype("<u2").tobytes()
    path.write_bytes(raw)
    return {
        "name": path.name,
        "bytes": len(raw),
        "tokens": int(tokens.size),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_compute_doc_ids_eot_boundaries() -> None:
    x = torch.tensor([[10, 50256, 20, 30, 50256, 40], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    doc = compute_doc_ids(x, eot_token_id=50256)
    assert doc.dtype == torch.int32
    assert torch.equal(doc, torch.tensor([[0, 0, 1, 1, 1, 2], [0, 0, 0, 0, 0, 0]], dtype=torch.int32))


def test_manifest_stream_windows_and_eot_mask(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    tr_tokens = np.arange(100, dtype=np.uint16) % 1000
    tr_tokens[5] = 50256
    val_tokens = (np.arange(60, dtype=np.uint16) + 200) % 1000
    val_tokens[12] = 50256

    tr_spec = _write_uint16_shard(shards_dir / "fineweb_train_000000.bin", tr_tokens)
    val_spec = _write_uint16_shard(shards_dir / "fineweb_val_000001.bin", val_tokens)
    manifest = {
        "format": "mcore-fineweb-gpt2-stream-v1",
        "dataset": "synthetic/dolma3-test",
        "eot_token_id": 50256,
        "splits": {
            "train": {"start_token": 0, "input_tokens": 91, "supervised_tokens": 90, "files": [tr_spec]},
            "valid": {"start_token": 0, "input_tokens": 48, "supervised_tokens": 47, "files": [val_spec]},
        },
    }
    mpath = tmp_path / "manifest-final.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    tr = open_windows(mpath, "train", sequence=16, seed=42)
    va = open_windows(tmp_path, "validation", sequence=16, seed=0, val_split="final")
    assert isinstance(tr, ManifestStreamWindows) and isinstance(va, ManifestStreamWindows)
    tr.assert_disjoint(va)

    x, y, mask = va.batch([0, 1], torch.device("cpu"))
    assert x.shape == (2, 16) and y.shape == (2, 16) and mask.shape == (2, 16)
    assert float(mask[0, 11].item()) == 0.0  # position 12 in lookahead is EOT
    assert tr.receipt()["dataset"] == "synthetic/dolma3-test"

    sequential = open_windows(mpath, "train", sequence=16, seed=0)
    x, y, mask, packed = sequential.packed_batch([0, 5, 6], torch.device("cpu"))
    assert packed["doc_id"][0].tolist() == [0] * 5 + [1] * 11
    assert packed["position_ids"][0].tolist() == [*range(5), *range(11)]
    assert y[0, 4].item() == 50256 and mask[0, 4].item() == 0
    assert x[0, 5].item() == 50256 and mask[0, 5].item() == 1
    assert packed["input_validity"].sum(dim=1).tolist() == [16, 11, 0]
    assert mask.sum(dim=1).tolist() == [15, 11, 0]
    assert y[1, 10].item() == 91  # Keep the final real lookahead token.
    assert x[1, 11:].tolist() == [50256] * 5  # The lookahead never becomes an input.
    assert packed["position_ids"][1, 11:].tolist() == list(range(5))
    assert packed["position_ids"][2].tolist() == list(range(16))
    assert not (x[2] != 50256).any()
    assert sequential.packed_batch([5], torch.device("cpu"))[1][0, 10].item() == 91
    assert sequential.packed_batch([0], torch.device("cpu"))[3]["input_validity"] is None
    assert torch.equal(sequential.batch([6], torch.device("cpu"))[0][0], x[0])  # Cyclic callers retain wrapping.

    # Reject shard overlap cleanly.
    with pytest.raises(ValueError):
        tr.assert_disjoint(tr)


def test_bin_shard_windows(tmp_path: Path) -> None:
    shards = tmp_path / "shards"
    _write_uint16_shard(shards / "dolma_train_000.bin", np.arange(130, dtype=np.uint16))
    _write_uint16_shard(shards / "dolma_val_000.bin", np.arange(80, dtype=np.uint16))
    tr = open_windows(tmp_path, "train", sequence=32, seed=7)
    va = open_windows(tmp_path, "validation", sequence=32, seed=0)
    assert isinstance(tr, BinShardWindows) and isinstance(va, BinShardWindows)
    tr.assert_disjoint(va)
    x, y, m = tr.batch([0, 1], torch.device("cpu"))
    assert x.shape == (2, 32) and y.shape == (2, 32)
    assert torch.equal(m, torch.ones((2, 32), dtype=torch.float32))


def test_parquet_windows(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    table_tr = pa.table(
        {
            "input_ids": [[1, 2, 3, 4, 5, 6, 7], [10, 11, 12]],  # second row skipped (<= seq=4)
            "loss_mask": [[0, 1, 1, 1, 1, 1, 1], [0, 1, 1]],
            "problem_sha256": ["tr_a", "tr_b"],
        }
    )
    table_va = pa.table(
        {
            "input_ids": [[20, 21, 22, 23, 24, 25]],
            "loss_mask": [[0, 1, 1, 1, 1, 1]],
            "problem_sha256": ["va_a"],
        }
    )
    p_tr = tmp_path / "train.parquet"
    p_va = tmp_path / "validation.parquet"
    pq.write_table(table_tr, p_tr)
    pq.write_table(table_va, p_va)
    manifest = {
        "files": {
            "train": {"name": "train.parquet", "sha256": hashlib.sha256(p_tr.read_bytes()).hexdigest()},
            "validation": {"name": "validation.parquet", "sha256": hashlib.sha256(p_va.read_bytes()).hexdigest()},
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    tr = open_windows(tmp_path, "train", sequence=4, seed=42)
    va = open_windows(tmp_path, "validation", sequence=4, seed=0)
    assert isinstance(tr, ParquetWindows) and isinstance(va, ParquetWindows)
    tr.assert_disjoint(va)
    assert tr.skipped_short_rows == 1
    assert tr.tail_windows == 1  # len 7 -> window [0..4] + overlapping tail [2..6]
    assert tr.overlap_masked_supervised_tokens > 0
