# Higher-order reads with #540 KDA-RC

The experiment uses the #626 `111-b` layout with four visits to one shared middle block. The middle attention uses four width-128 KDA heads, Current read calibration, and document-local S96 successor History. History reads up to 4096 predecessors on the first visit and 64 on each later visit. The prelude and coda keep GQA. The middle MoE, LoopWeave, and shared residual gains stay common across the four arms. [TrainNova #626](https://github.com/luxinyayaya/TrainNova/issues/626) · [#540 source method](https://github.com/CATL-21CLab-SCIAGI/read-calibrated-deltanet/blob/65f19122bca6f84660ec81a1987dfe3a5ad78515/experiments/trainnova-loop-kda-history/METHOD.md)

The two companions use the same auxiliary GQA projections. The 2-simplicial read uses a short window of 4 and a causal long window of 128. Triadic GDN uses two learned features and document-local recurrent state. Each read has an independent zero-initialized scalar gate. Their sum is projected to model width and added to KDA-RC in each visit. The TrainNova #667 experiment instead applies Triadic structure inside a KDA-RC state update. [Model integration](../../src/archlab/architectures/looped_moe.py) · [TrainNova #667](https://github.com/luxinyayaya/TrainNova/issues/667)

The KDA-RC reimplementation uses a single TileLang KDA scan. It folds Current and History into a corrected query using linearity of the post-write state read. The CPU oracle evaluates the prewrite equation directly. With BF16 keys, the TileLang path guards the norm correction near saturation. The native #540 implementation uses FLA and its own initialization and training stack. [KDA-RC implementation](../../src/archlab/architectures/read_calibrated.py) · [Numerical tests](../../tests/architectures/test_read_calibrated.py)

## December 11 B300 results

All four arms completed 40 updates and 41,943,040 training input tokens per arm. The full validation split returned an identical step-zero CE of 10.862186 for all four arms. Step time is the median of full updates 5–40, including data loading and optimizer work.

| Arm | Parameters | Step-40 validation CE | Δ CE vs KDA-RC | Seconds/update | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| KDA-RC | 171,446,233 | 6.832949 | 0.000000 | 4.930 | 25.29 |
| + 2-simplicial | 173,412,314 | 6.838306 | +0.005357 | 5.688 | 27.12 |
| + Triadic GDN | 173,052,906 | **6.820255** | **−0.012693** | 5.378 | 27.96 |
| + Both | 173,446,123 | 6.858249 | +0.025300 | 6.082 | 29.47 |

Triadic alone had the lowest CE and took 9.1% longer per update than the control. The combined arm took 23.4% longer per update than the control, with higher CE than either single-read arm. The factorial interaction `CE(both) − CE(simplicial) − CE(triadic) + CE(RC)` was +0.032637 nat/token. These values describe one seed and the first 40 updates of the training schedule. [TrainNova #673 results](https://github.com/luxinyayaya/TrainNova/issues/673#issuecomment-7612502405)

The five B300 checks passed, including document isolation, exact equality at zero companion gates, and gradient flow through both gates. The related CPU suite passed 75 tests, with 10 CUDA-dependent skips. Logs, per-update metrics, validation receipts, and the source package are under `results/trainnova-540-higher-order-20261211/`. The source package SHA-256 is `e1c6cd8e2df2cd4f532dedeaa679bb983def6df2199f758bf6efe584c1571ec7`. The first launcher attempt hit the pod's inherited distributed rendezvous. It exited before training, and the retry used an independent single-GPU process for each arm.

## Run contract

The four arms use the same Dolma3/GPT-2 manifests, packed 4096-token rows, seed 2345, BF16, and a global batch of 256. Each runs on one B300. The microbatch is 16 and accumulation is 16. Training runs the first 40 updates of the 1908-update cosine schedule, including the 39-update warmup. Both evaluation points use the complete final split of 8,383,873 supervised tokens. [Frozen recipe](../../recipes/pretrain/trainnova_540_higher_order.yaml) · [Run issue](https://github.com/luxinyayaya/TrainNova/issues/673)

From an environment with the pinned TileLang runtime and the verified data manifest, the combined arm uses the standard pretraining entry point. The recipe also specifies the control and both single-read ablations.

```bash
archlab-pretrain --arch looped_moe --preset 111-b --variant kda-rc-simplicial-triadic \
  --precision bf16 --no-ep --reference-numerics --loop-weave edc \
  --visit-gains --visit-gain-mode shared --branch-gate 0.25 --feature-dim 2 \
  --stream-contract trainnova --data "$ARCHLAB_DOLMA3_MANIFEST" --val-split final --data-seed 0 \
  --sequence 4096 --microbatch 16 --accumulation 16 --seed 2345 \
  --optimizer adamw --fp32-grad-accumulation --schedule cosine --lr 0.001 \
  --min-lr-ratio 0.1 --lr-warmup-steps 39 --steps 1908 --stop-after 40 \
  --eval-every 0 --eval-batches 0 --head-chunk 8192 --warmup-measure-steps 4 \
  --output results/trainnova-540-higher-order-repeat/rc_both
```
