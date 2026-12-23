# Supervised Fine-Tuning (SFT) Recipes

## `Inkling-2-Mini` On-Policy Thinking-Prefixed Multimodal Polish

[`inkling2_mini_math_mm_tools_sft.yaml`](inkling2_mini_math_mm_tools_sft.yaml) pairs with [`../rl/inkling2_mini_math_mm_tools_cispo.yaml`](../rl/inkling2_mini_math_mm_tools_cispo.yaml) via [`src/archlab/training/inkling_posttrain.py`](../../src/archlab/training/inkling_posttrain.py).

- **Why on-policy thinking prefixes are required**: Static off-policy SFT either induced repetition loops (`6.96%`), dropped held-out retention (`-0.04` to `-0.14` macro), or — when bare `<|content_text|>` answers lacked `<|content_thinking|>` — fought the checkpoint's `>99%` thinking-turn initiation prior (`docmatix_eval: 0.01`).
- **Build & train**: `--mode build_onpolicy_mm_sft` collects greedy `docmatix_qa` rollouts from the Stage-2B `CISPO` checkpoint, keeps each rollout's exact closed `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>` prefix (`loss_mask = 0`), supervises only declarative answer tails + self-replay anchors (`44.75%` doc supervised token share), and screens saved checkpoints with a 2-panel Multimodal Micro-Gate before full evaluation. `step_0012` cleared the micro-gate (`docmatix_eval: 0.42`, `chart_visual_math_eval: 0.9875`, `docmatix rep_loop: 0.03`) while `step_0024`/`step_0036` were vetoed (`rep_loop: 0.34`/`0.37`).

```bash
torchrun --nproc_per_node=4 -m archlab.training.inkling_posttrain \
  --mode build_onpolicy_mm_sft \
  --checkpoint "$PARENT_CISPO_CKPT" \
  --rlvr-dir "$RLVR_V1_DIR" \
  --sft-dir "$SFT_V2_DIR" \
  --out-dir "$MM_POLISH_DATA_DIR" \
  --rollout-batch-size 256 --max-new-tokens 1024 --seed 20261217

torchrun --nproc_per_node=4 -m archlab.training.inkling_posttrain \
  --mode sft \
  --checkpoint "$PARENT_CISPO_CKPT" \
  --sft-dir "$MM_POLISH_DATA_DIR" \
  --out-dir "$MM_POLISH_OUT_DIR" \
  --total-steps 36 --global-batch-sequences 16 --eval-every 12 --save-every 12 \
  --lr 3.0e-6 --vit-lr-mult 0.0 --weight-decay 0.0 --warmup-steps 3 \
  --freeze-vision-tower --freeze-structural-loops --skip-optimizer-save
```

## Limite Agentic Bootstrap & Higher-Order Prelude Transplants

- **`limite_agentic_bootstrap.yaml`**: full-weight assistant-only CE SFT via pinned `verl`'s `sft_trainer_engine` (Megatron, `pad_mode=no_padding`, `max_seq_len=16384`). Verify manifests, tokenizer/template identity, and source hashes with `python -m archlab.training.bootstrap resolve ...` before `torchrun --standalone --nnodes=1 --nproc_per_node=8 -m archlab.training.bootstrap train ...`. See [agentic SFT data](../../docs/agentic-sft-data.md).
- **`limite_teacher_preludes.yaml`**: trains zero-output preludes (`trainable_mode=adapter` or `full` via `recipes/sft/limite/variant_scaling_ladders.yaml` / `higher_order_preludes_math.yaml`). Export trained adapters via `archlab.training.limite.export_trained_insertion`.
- **`qwen35_9b_teacher_sft.yaml`**: unqualified one-pass FSDP2 SFT contract consuming verified native-27B trajectories from `archlab.data.teacher_trajectories` (`max_length=262144`).
