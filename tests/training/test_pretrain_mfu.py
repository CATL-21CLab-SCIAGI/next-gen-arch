import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from archlab.training import pretrain
from tests.data.test_stream_windows import _write_uint16_shard


def test_finite_stream_mfu_counts_real_inputs_and_times_entire_run(tmp_path, monkeypatch):
    # One full step and one partial step with three real input tokens.
    shard_dir = tmp_path / "shards"
    manifest = {"format": "mcore-fineweb-gpt2-stream-v1", "eot_token_id": 50256, "splits": {}}
    for split, size in (("train", 7), ("valid", 4)):
        shard = _write_uint16_shard(shard_dir / f"{split}.bin", np.arange(size + 1))
        manifest["splits"][split] = {"start_token": 0, "input_tokens": size, "files": [shard]}
    data = tmp_path / "manifest-final.json"
    data.write_text(json.dumps(manifest))
    monkeypatch.setenv("ARCHLAB_DATA_CACHE", str(tmp_path / "cache"))

    class Trunk(torch.nn.Embedding):
        def forward(self, x, **kwargs):
            return SimpleNamespace(last_hidden_state=super().forward(x % 8))

    model = torch.nn.Module()
    model.model = Trunk(8, 4)
    model.lm_head = torch.nn.Linear(4, 50257, bias=False)
    model.config = SimpleNamespace(ep_size=1)
    ticks = iter([0., 5., 10., 11., 12., 14., 20., 30.])
    monkeypatch.setattr(pretrain, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    monkeypatch.setattr(pretrain, "_setup_dist", lambda: (0, 1, 0, torch.device("cpu")))

    def build_model(*args):
        assert next(ticks) == 5.  # Model construction is inside the wall interval.
        return model, {}, {}, 1000.

    def checkpoint(*args):
        assert next(ticks) == 20.  # Final wall timer must follow this write.
        return tmp_path / "checkpoint"

    monkeypatch.setattr(pretrain, "_build_model_and_meta", build_model)
    monkeypatch.setattr(pretrain, "verify_oss_mount", lambda path: None)
    monkeypatch.setattr(pretrain, "_save_checkpoint", checkpoint)
    output = tmp_path / "run"
    pretrain.main(["--arch", "looped_moe", "--stream-contract", "trainnova",
                   "--data", str(data), "--precision", "bf16", "--sequence", "4",
                   "--microbatch", "1", "--steps", "2", "--warmup-measure-steps", "1",
                   "--output", str(output), "--checkpoint-dir", str(tmp_path / "checkpoint")])
    receipt = json.loads((output / "RESULT.json").read_text())
    assert receipt["input_tokens"] == 7 and receipt["allocated_input_tokens"] == 8
    assert receipt["measured_tokens"] == 3 and receipt["training_seconds"] == 2.
    assert receipt["wall_seconds"] == 30.
    peak = receipt["dense_bf16_peak"]
    assert receipt["training_mfu"] * peak == pytest.approx(1000. * 3 / 2)
    assert receipt["overall_mfu"] * peak == pytest.approx(1000. * 7 / 30)
    last = json.loads((output / "metrics-rank0.jsonl").read_text().splitlines()[-1])
    assert last["step_mfu"] == receipt["training_mfu"]
