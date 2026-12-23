# TrainNova baseline reproduction

The December 3, 2026 TrainNova digest records issue #519 arm B as the current baseline. It recommends the same change in two separately validated layouts. #575 adds shared residual gains to the 1:1:1 LoopWeave arm and #614 adds them to the 2:2:2 prelude-MoE LoopWeave arm. Each row below uses the final validation cross-entropy in nats per supervised token. Lower is better. The two token budgets have separate rankings. [TrainNova baseline ledger](https://github.com/luxinyayaya/TrainNova/issues/545) · [December 3 digest](https://github.com/luxinyayaya/TrainNova/issues/545#issuecomment-7158207377)

| Cohort | TrainNova arm | Seed 1234 | Seed 2345 | Seed 3456 | Mean CE | Mean change vs #519 B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1:1:1, 2.00B | #575 LoopWeave + shared residual gains | 3.636334 | 3.663301 | 3.652306 | **3.650647** | **−0.106220** |
| 1:1:1, 2.00B | #543 LoopWeave | 3.646152 | 3.679391 | 3.663652 | 3.663065 | −0.093802 |
| 1:1:1, 2.00B | #535 Shared residual gains | 3.722132 | 3.743253 | 3.735603 | 3.733663 | −0.023204 |
| 1:1:1, 2.00B | #519 B | 3.742099 | 3.777034 | 3.751469 | 3.756867 | — |
| 2:2:2 prelude MoE, 3.18B | #614 LoopWeave + shared residual gains | 3.317884 | 3.338637 | 3.321357 | **3.325959** | **−0.053163** |
| 2:2:2 prelude MoE, 3.18B | #543 LoopWeave | 3.331711 | 3.349181 | 3.337506 | 3.339466 | −0.039656 |
| 2:2:2 prelude MoE, 3.18B | #519 B | 3.376442 | 3.378663 | 3.382262 | 3.379122 | — |

#575 beat its best component, #543, by 0.012418 mean CE. #614 beat its #543 component by 0.013507 at roughly 20% higher seconds per step. All three seeds improved in both comparisons. The #519 values above are the same-token final endpoints in the native receipts. The #519 issue also reports an interpolated equal-FLOP comparison. [#575 paired results](https://github.com/luxinyayaya/TrainNova/issues/575) · [#614 paired results](https://github.com/luxinyayaya/TrainNova/issues/614#issuecomment-7250758931) · [#519 endpoint and FLOP definitions](https://github.com/luxinyayaya/TrainNova/issues/519#issuecomment-7076960858)

## Checkpoint results in arch

On December 3, 2026, `arch` evaluated all 21 archived TrainNova checkpoints on NVIDIA B300 with PyTorch `2.12.0a0+0291f960b6.nv26.04.48445190`, CUDA `13.2`, and TileLang `0.1.15`. Each replay scored all 8,383,873 supervised validation tokens. The largest absolute CE difference from TrainNova was **0.0000385**. Every seed preserved its original ranking.

| Cohort | Arm | Seed 1234 | Seed 2345 | Seed 3456 | Mean CE | Mean change vs #519 B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1:1:1, 2.00B | #575 LoopWeave + shared residual gains | 3.636360 | 3.663323 | 3.652298 | **3.650660** | **−0.106209** |
| 1:1:1, 2.00B | #543 LoopWeave | 3.646169 | 3.679423 | 3.663679 | 3.663090 | −0.093779 |
| 1:1:1, 2.00B | #535 Shared residual gains | 3.722155 | 3.743249 | 3.735614 | 3.733673 | −0.023196 |
| 1:1:1, 2.00B | #519 B | 3.742098 | 3.777043 | 3.751467 | 3.756869 | — |
| 2:2:2 prelude MoE, 3.18B | #614 LoopWeave + shared residual gains | 3.317874 | 3.338675 | 3.321341 | **3.325964** | **−0.053169** |
| 2:2:2 prelude MoE, 3.18B | #543 LoopWeave | 3.331719 | 3.349174 | 3.337537 | 3.339477 | −0.039656 |
| 2:2:2 prelude MoE, 3.18B | #519 B | 3.376473 | 3.378662 | 3.382262 | 3.379132 | — |

The per-seed receipts and `LEADERBOARD.json` are in `results/trainnova-baselines-20261203/`. The evaluated code and contract are preserved there as `source-replay.tar.gz` with SHA-256 `047856c706a0134376ba63cf9e7ade085abfb653920d66a94726552d314d08b4`.

Fresh seed-1234 admission covered three optimizer updates per winning arm. Full-split CE moved from 10.940789 to 10.724286 for #575 and from 10.930909 to 10.735866 for #614. Both used the original batch geometry and the beginning of the frozen cosine schedules. The leaderboard above measures archived endpoints. Full fresh schedules and steady-state training throughput remain unmeasured in `arch`.

## Frozen training contract

All rows start from random initialization with seed 1234, 2345, or 3456 on one NVIDIA B300 per seed. They use BF16 with FP32 optimizer state, Megatron Adam (`β₁=0.9`, `β₂=0.95`, `ε=1e-8`, weight decay 0.1, gradient clip 1.0), cosine decay from `3e-4` to `3e-5`, sequence length 4096, and global batch 256. Validation covers 8,388,608 input tokens and 8,383,873 supervised tokens. The Dolma3 streams use GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and tokenizer snapshot `canonical-tokenizers-0.22.2-gpt2-roles-v1`. The native recipes record sequential ordering, append EOS, clip long documents and use the deterministic Megatron stack with FlashAttention 4 configured. [#519 frozen configuration and data](https://github.com/luxinyayaya/TrainNova/issues/519#issuecomment-7076960858) · [#575 frozen recipe](https://github.com/luxinyayaya/TrainNova/blob/66f4da5a65c6b05273436db920faf04024f09108/experiments/loopweave/train-b-i575-combination.yml) · [#614 frozen-source receipt](https://github.com/luxinyayaya/TrainNova/issues/614#issuecomment-7250758931)

| Cohort | Input / supervised training tokens | Updates | Microbatch | LR warmup | Validation interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1:1:1 | 2,000,000,000 / 1,998,843,743 | 1908 | 64 | 39 | 191 |
| 2:2:2 prelude MoE | 3,180,000,000 / 3,178,166,634 | 3033 | 32 | 61 | 304 |

The manifest paths are relative to the TrainNova read-only OSS evidence directory `weixiao/data`. The mount appears as `/mnt/data_oss` in the native launches and `/mnt/oss` on this host.

| Cohort | Manifest | SHA-256 |
| --- | --- | --- |
| 1:1:1 | `ssm-dolma3-gpt2-20261107-v1/encoded-a3/manifest-final.json` | `f065e927aab674dcc3d77e3f7604d5dd2a4adc5a811a00a033b23d277388e187` |
| 2:2:2 prelude MoE | `ssm-dolma3-gpt2-3180m-20261108-v1/encoded-a1/manifest-final.json` | `bcc0c181de4b37b4539b83135aa8423bf0df1034f14760a6d28542399ef1dc55` |

Both layouts use width 768, 12 query heads, 4 KV heads, head dimension 64, RoPE base 1,000,000, tied embeddings, vocabulary 50,257 padded to 50,304, and a dense SwiGLU width of 2048. Middle blocks route top-2 of 67 experts of width 624, with a shared expert of width 1280. Other MoE blocks route top-2 of 14 experts of width 640 and use the same shared-expert width. Each middle group shares one physical block across four consecutive visits. The first visit uses full causal GQA and the last three read up to 128 current-visit KV positions. The 2:2:2 arm also has a MoE in its second prelude block and explicit GQA expansion in both coda blocks. [#519 frozen topology and resolved-config hashes](https://github.com/luxinyayaya/TrainNova/issues/519)

The #543 component adds dedicated per-group LoopWeave projections, learned entry retrieval, delta history, and contrast readout. #535 adds two pairs of scalars to the native 1:1:1 B, one for attention and one for MoE. A pair is shared across all four visits and starts at `(0, 1)`, preserving the forward at initialization. #575 and #614 combine these components, with a separate set of scalar pairs per middle group. #575 has 171,031,369 parameters and #614 has 322,313,618. [#535 component](https://github.com/luxinyayaya/TrainNova/issues/535#issuecomment-7182776279) · [#543 component](https://github.com/luxinyayaya/TrainNova/issues/543) · [#575 experiment](https://github.com/luxinyayaya/TrainNova/issues/575) · [#614 experiment](https://github.com/luxinyayaya/TrainNova/issues/614)

## Source and executable comparison

| Cohort | #519 B source | #543 source | Recommended source |
| --- | --- | --- | --- |
| 1:1:1 | `26e33d265099a66ec493724e9e84d1f94b8e8c70` | `373ed01d1f716098b678385aa4b80802587d03f7` | #575 `66f4da5a65c6b05273436db920faf04024f09108` |
| 2:2:2 prelude MoE | `e8e2324329dc9612fac97bc3699663fa69e152da` | `4dd4814a2afaccf4b236fd58eb8ed082539718e8` | #614 `2cde45ecfbd29ce2e7498334e0eea3b340212142` |

The TrainNova native training entry points for the candidates are `experiments/loopweave/run_b_i575.py` and `experiments/loopweave-222/run_i614.py`. The native B receipts are under `/mnt/oss/weixiao/ckpt/ssm-formal-b-seed<seed>-v1` and `/mnt/oss/weixiao/ckpt/ssm-222-prelude-moe-3180m-nextarch-formal-b-seed<seed>-v1`. Each includes `resolved/node-0.json` and `quality-evidence.json`. The #575 native logs and first-update/resume checks are under `/mnt/oss/weixiao/exp/TrainNova/i575-execution/formal-66f4da5a/results`. The #614 native paired curves and final values are under `/mnt/oss/weixiao/exp/TrainNova/i614-execution/run-2cde45ec-recovery1/comparison`. The #614 frozen recipe `experiments/loopweave-222/b-i614-gains.yml` is in the source archive under `/mnt/oss/weixiao/exp/TrainNova/i614-execution/source-2cde45ec`. [#519 archive map](https://github.com/luxinyayaya/TrainNova/issues/519#issuecomment-7076960858) · [#575 archive and formal plan](https://github.com/luxinyayaya/TrainNova/issues/575) · [#614 archive and formal plan](https://github.com/luxinyayaya/TrainNova/issues/614#issuecomment-7250758931)

The final DCP directories and their `.metadata` files are readable on this host for all three seeds of each row.

| Row | Read-only checkpoint path pattern |
| --- | --- |
| #519 B, 1:1:1 | `/mnt/oss/weixiao/ckpt/ssm-formal-b-seed<seed>-v1/checkpoints/iter_0001908` |
| #519 B, 2:2:2 | `/mnt/oss/weixiao/ckpt/ssm-222-prelude-moe-3180m-nextarch-formal-b-seed<seed>-v1/checkpoints/iter_0003033` |
| #535, 1:1:1 | `/mnt/data/trainnova-walter/ssm/ckpt/ssm-i535-b-shared-seed<seed>-a1/checkpoints/iter_0001908` |
| #543, 1:1:1 and 2:2:2 | `/mnt/nas/dengshikuang/trainnova-runs/tmp-dsk-dengshikuang-loopweave-111-222-private-edc-v01/ckpt/dsk-loopweave-<layout>-private-edc-gate-v01-s<seed>/checkpoints/iter_<step>` |
| #575, 1:1:1 | `/mnt/oss/weixiao/ckpt/trainnova-i575-formal-66f4da5a-formal-s<seed>/checkpoints/iter_0001908` |
| #614, 2:2:2 | `/mnt/oss/weixiao/ckpt/trainnova-i614-2cde45ec-s<seed>-formal/checkpoint-final/iter_0003033` |

For #543, substitute `111` and `0001908` or `222` and `0003033` for `<layout>` and `<step>`.

TrainNova provides the frozen Megatron/Transformer Engine runtime, native checkpoints and per-seed source, compute, platform and deployment receipts. `arch` provides the 1:1:1 and 2:2:2 local-read layouts, dedicated LoopWeave and an explicit shared-gain mode in the PyTorch/TileLang implementation. Its configurable attention and optimizer paths allow controlled research comparisons with the same logical layout. Equality of layout, token budget and nominal optimizer settings leaves attention kernels, initialization and dtype order, packing and masking, optimizer grouping and checkpoint interchange to be checked. [arch model](../../src/archlab/architectures/looped_moe.py) · [arch LoopWeave and gains](../../src/archlab/architectures/components.py) · [arch pretraining entry point](../../src/archlab/training/pretrain.py)

The existing #628 native-stack reproduction provides a full-schedule backend comparison for #614 seed 1234. It retained the #614 training recipe and used FlashAttention 2 on B300, reaching 3.317660 CE versus 3.317884 for the original FlashAttention 4 run. #626 and #628 also report separate three-seed results at learning rate `1e-3` and gain initialization `(0.75, 0.25)`, and #636 reports a single-seed MatrixStream extension. Those changed recipes give context for the next experiments. The December 3 digest still lists #575 and #614 as the two baseline update recommendations. [#626](https://github.com/luxinyayaya/TrainNova/issues/626) · [#628 control and variants](https://github.com/luxinyayaya/TrainNova/issues/628) · [#636 result](https://github.com/luxinyayaya/TrainNova/issues/636#issuecomment-7350068155) · [December 3 digest](https://github.com/luxinyayaya/TrainNova/issues/545#issuecomment-7158207377)

## Run in arch

Bind `TRAINNOVA_DATA` to the verified Dolma3 manifest tree. Bind `TRAINNOVA_CHECKPOINTS`, `TRAINNOVA_WALTER_CHECKPOINTS`, and `TRAINNOVA_LOOPWEAVE_CHECKPOINTS` to the read-only checkpoint parents referenced in the [recipe](../../recipes/pretrain/trainnova_looped_moe.yaml). Use an environment with PyTorch, CUDA and TileLang 0.1.15, and select one idle B300 per invocation. Each replay verifies the data manifest, checks the complete checkpoint tensor inventory and scores the final split with packed documents and reset RoPE positions. Its `COMPARISON.json` records the seed, TrainNova CE, measured CE and their difference.

```bash
export NVIDIA_TF32_OVERRIDE=0
PYTHONPATH=src:"${TILELANG_OVERLAY:?}" CUDA_VISIBLE_DEVICES=0 \
  /opt/venv/bin/python -m archlab.evaluation.trainnova replay \
  --recipe recipes/pretrain/trainnova_looped_moe.yaml \
  --cohort 111 --arm combined --seed 1234 \
  --output results/trainnova-repeat/111-combined-1234
```

Run `b`, `gains`, `loopweave` and `combined` for cohort `111`. Run `b`, `loopweave` and `combined` for cohort `222`. Use all three recipe seeds and a distinct output directory for each run. The `train` mode starts from the `arch` initialization and uses FP32 gradient accumulation across microbatches. `--stop-after 3` runs the first three updates of the specified full schedule, and `--checkpoint-dir` saves to the verified OSS mount. Full training uses 1,908 or 3,033 updates when the bound is omitted. Training uses TileLang attention and expert kernels, PyTorch AdamW, and the `arch` within-microbatch gradient reductions. The frozen TrainNova training uses native Megatron/Transformer Engine initialization and gradient accumulation.
