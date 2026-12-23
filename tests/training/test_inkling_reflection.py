import json
from copy import deepcopy

import pytest

from archlab.artifacts import sha256_file
from archlab.evaluation.inkling_reflection import await_exit, reflect


@pytest.fixture
def run(tmp_path):
    checkpoint = tmp_path / "checkpoint-16"
    checkpoint.mkdir()
    identity = tmp_path / "identity.json"
    identity.write_text("{}")
    ident = sha256_file(identity)
    for step in (4, 16):
        stage = tmp_path / f"checkpoint-{step}"
        stage.mkdir(exist_ok=True)
        weights = stage / "model.safetensors"
        weights.write_bytes(b"fixture")
        (stage / "complete.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "files": {weights.name: sha256_file(weights)},
                    "identity_sha256": ident,
                }
            )
        )
    metrics = {
        "rows": 8,
        "mean_reward": 0.5,
        "parent_mean_reward": 0.4,
        "success_rate": 0.25,
        "parent_success_rate": 0.25,
    }
    wave = {
        "passed": True,
        "identity_sha256": ident,
        "step": 16,
        "checkpoint": str(checkpoint),
        "checkpoint_manifest_sha256": sha256_file(checkpoint / "complete.json"),
        "gradient_norm_max": 0.1,
        "rollout": {
            "completed": 8,
            "positive_rewards": 5,
            "successful_episodes": 1,
            "mixed_groups": 2,
            "by_source": {
                k: {
                    "completed": 4,
                    "positive_rewards": 2,
                    "successful_episodes": 1,
                    "mixed_groups": 1,
                }
                for k in ("inkling_navigation", "inkling_workplace")
            },
        },
        "heldout": {
            **metrics,
            "by_source": {"inkling_navigation": dict(metrics), "inkling_workplace": dict(metrics)},
        },
    }
    wave["rollout"]["by_view"] = {
        "full_action": {"by_source": deepcopy(wave["rollout"]["by_source"])}
    }
    pilot = tmp_path / "checkpoint-4"
    (tmp_path / "pilot.json").write_text(
        json.dumps(
            {
                "passed": True,
                "identity_sha256": ident,
                "step": 4,
                "checkpoint": str(pilot),
                "checkpoint_manifest_sha256": sha256_file(pilot / "complete.json"),
            }
        )
    )
    (tmp_path / "first-wave.exit").write_text("0\n")
    return tmp_path, wave


def test_completion_releases_only_a_rewarded_checkpoint(run):
    path, wave = run
    (path / "wave-16.json").write_text(json.dumps(wave))
    report = reflect(path, 16, path)
    assert report["decision"] == "continue"
    assert json.loads((path / "first-wave-reflection.json").read_text()) == report
    wave["rollout"]["by_view"]["full_action"]["by_source"]["inkling_workplace"][
        "successful_episodes"
    ] = 0
    (path / "wave-16.json").write_text(json.dumps(wave))
    assert reflect(path, 16, path)["decision"] == "hold"
    wave["rollout"]["mixed_groups"] = 0
    (path / "wave-16.json").write_text(json.dumps(wave))
    assert reflect(path, 16, path)["decision"] == "hold"


def test_average_cannot_hide_family_regression(run):
    path, wave = run
    wave["heldout"]["by_source"]["inkling_navigation"]["success_rate"] = 0
    (path / "wave-16.json").write_text(json.dumps(wave))
    assert reflect(path, 16, path)["decision"] == "hold"


def test_failed_process_and_missing_receipt_hold_the_next_wave(run):
    path, _ = run
    assert reflect(path, 16, path)["decision"] == "hold"
    (path / "first-wave.exit").write_text("3\n")
    assert reflect(path, 16, path)["decision"] == "hold"


@pytest.mark.parametrize("step", [4, 16])
def test_checkpoint_modified_after_receipt_holds_the_next_wave(run, step):
    path, wave = run
    (path / "wave-16.json").write_text(json.dumps(wave))
    (path / f"checkpoint-{step}" / "model.safetensors").write_bytes(b"changed")
    report = reflect(path, 16, path)
    assert report["decision"] == "hold"
    assert "file failed verification" in report["reasons"][0]


def test_wait_holds_after_allocation_deadline_without_exit_marker(tmp_path):
    (tmp_path / "allocation-deadline").write_text("1\n")
    assert await_exit(tmp_path)["decision"] == "hold"
    assert (tmp_path / "first-wave-reflection.json").exists()
    (tmp_path / "first-wave.exit").write_text("143\n")
    assert await_exit(tmp_path) is None


@pytest.mark.parametrize("first_rc,next_wave_count", [(0, 1), (7, 0)])
def test_on_node_entrypoint_waits_for_exit_then_dispatches(tmp_path, first_rc, next_wave_count):
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    stub = tmp_path / "test-python"
    stub.write_text(f"""#!{sys.executable}
import os, sys, json, hashlib
from pathlib import Path
argv = sys.argv[1:]
if argv[:2] != ['-m', 'torch.distributed.run']:
    os.execv(sys.executable, [sys.executable, *argv])
action = argv[argv.index('archlab.training.inkling_rl')+1]
run = Path(os.environ['ARCHLAB_OUTPUT'])
ident = hashlib.sha256(b'{{}}').hexdigest()
step = 4 if action == 'pilot' else int(argv[argv.index('--stop-after')+1])
with (run/'executions').open('a') as stream: print(step,file=stream)
if step == 128 and {first_rc}: sys.exit({first_rc})
ckpt=Path(os.environ['ARCHLAB_CHECKPOINT_DIR'])/f'checkpoint-{{step}}'
ckpt.mkdir(parents=True)
marker=ckpt/'complete.json'
(ckpt/'adapter').write_bytes(b'x')
marker.write_text(json.dumps(dict(step=step,files={{'adapter':hashlib.sha256(b'x').hexdigest()}},identity_sha256=ident)))
data=dict(passed=True,identity_sha256=ident,checkpoint=str(ckpt),step=step,
          checkpoint_manifest_sha256=hashlib.sha256(marker.read_bytes()).hexdigest())
if action == 'pilot':
    (run/'identity.json').write_text('{{}}')
    (run/'pilot.json').write_text(json.dumps(data))
else:
    metrics = dict(rows=1,mean_reward=.8,parent_mean_reward=.7,success_rate=1.,parent_success_rate=1.)
    data.update(gradient_norm_max=.1,heldout=dict(**metrics,by_source=dict(inkling_navigation=metrics,inkling_workplace=metrics)),
                rollout=dict(completed=4,positive_rewards=3,successful_episodes=1,mixed_groups=1,
                             by_source={{k:dict(completed=2,positive_rewards=1,successful_episodes=1,mixed_groups=1)
                                        for k in ("inkling_navigation","inkling_workplace")}}))
    data["rollout"]["by_view"] = {{"full_action":{{"by_source":data["rollout"]["by_source"]}}}}
    (run/f'wave-{{step}}.json').write_text(json.dumps(data))
""")
    stub.chmod(0o700)
    run_dir = tmp_path / "run"
    env = dict(
        os.environ,
        ARCHLAB_PYTHON=str(stub),
        ARCHLAB_OUTPUT=str(run_dir),
        ARCHLAB_CHECKPOINT_DIR=str(tmp_path / "checkpoints"),
        ARCHLAB_DATA="unused",
        ARCHLAB_PARENT="unused",
        ARCHLAB_STORAGE_LAYOUT="unused",
    )
    entry = repo / "scripts/run_inkling_visual_actions.sh"
    result = subprocess.run([entry], env=env, capture_output=True, text=True)
    assert (result.returncode == 0) == bool(next_wave_count), result.stderr
    assert (run_dir / "executions").read_text().splitlines().count("512") == next_wave_count
    assert (run_dir / "first-wave-reflection.json").is_file()
    assert subprocess.run([entry], env=env, capture_output=True).returncode != 0
    if next_wave_count:
        assert subprocess.run([entry, "--resume"], env=env, capture_output=True).returncode == 0
        assert (run_dir / "executions").read_text().splitlines() == ["4", "128", "512"]
