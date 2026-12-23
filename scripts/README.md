# Operational Scripts

- `stage_inkling2_mini_posttrain.py`: stage and verify `Inkling-2-Mini` SFT/RLVR datasets and evaluation panels.
- `stage_multimodal_q38.py`: stage multimodal pretraining shards and tokenizer metadata.
- `run_inkling_visual_actions.sh`: launch matched two-wave `Inkling-2-Mini` visual-action GRPO runs from an immutable snapshot.
- `evaluation/`: prepare pinned optional evaluation runtimes, including `prepare_lean_reward.sh` (pinned Lean `4.36.0` + `PaperLib.Meta.Megatheorem`).
- `patches/`: minimal upstream patches, pinned revisions, and reproducible checks (`verl`, `uni-agent`, `mimoagent`, `eval-pipeline`).
- `check_distribution.py`: manually inspect a built wheel and source archive.

Keep portable experiment settings in `recipes/` and reusable Python in `src/archlab`. Retired scripts and originals are checksum-preserved under ignored `.legacy/`.
