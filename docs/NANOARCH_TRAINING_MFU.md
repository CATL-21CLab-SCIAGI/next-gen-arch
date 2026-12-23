# Training MFU against Nanoarch, December 2026

The maintained Inkling-2-Mini trainer sustained **7.260% text-training MFU** and **42,662 input tokens/s** for 124 measured updates on eight B300s, with calibrated expert placement at microbatch 4 × accumulation 4. The run processed 33,554,432 inputs in 128 updates. Full-wall MFU including setup and five validations was **6.573%**, peak allocation was 239.34 GiB and validation CE fell from 6.087695 to 3.311594. [Sustained production measurement](../results/inkling-mini-mfu-repair-20261208/production-sustained/result.json)

The matched 16-update comparison at 4 × 4 measured **6.968%** for the maintained trainer and **6.524%** for the earlier canonical control on the same node. Throughput rose **6.81%**, from 38,336 to 40,945 input tokens/s. Full wall time fell from 150.55 to 145.49 s and peak allocated memory from 255.16 to 244.43 GiB. Both runs timed the last 12 updates with identical sample order and useful-FLOP accounting. [Production run and canonical control](../results/inkling-mini-mfu-repair-20261208/placement-production/result.json)

At the original 2 × 8 geometry, the maintained trainer reached **6.512%**. Changing the relative-attention backward pass raised throughput **12.00%**, from 34,165 to 38,265 input tokens/s, against a matched **5.814%** control with identical routing, workspace and vocabulary-head changes. The historical four-update arch/Nanoarch comparison at 2 × 8 measured **5.27% / 5.30%**. [Matched attention comparison](../results/inkling-mini-mfu-repair-20261208/attention-trial/result.json)

## Eight B300s

Each timing uses seed 42, context 2,048, and the larger of the two warmup periods. For each row, sum the input tokens and slowest-rank step seconds over the indicated inclusive update range. Training MFU is `100 × FLOPs/input token × input tokens / (step seconds × 8 × 2.25e15)`. The denominator uses the dense BF16 B300 peak in every row, including NVFP4 runs. Both runtimes include input fetch, forward, backward, communication and optimizer work. Each row has one run per implementation. Differences are arch minus Nanoarch in percentage points, calculated before rounding.

| Architecture | Updates | Microbatch × accumulation per rank | Arch MFU | Nanoarch MFU | Δ pp | Input tokens/s, arch / Nanoarch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrainNova 2:2:2 B | 3–20 | 64 × 2 | 20.125% | 20.500% | −0.375 | 4,403,719 / 4,485,687 |
| TrainNova 2:2:2 EDC + MatrixStream | 3–20 | 64 × 2 | 9.367% | 9.477% | −0.109 | 2,049,729 / 2,073,685 |
| Inkling R1 variable-loop, cross-pass | 5–120 | 16 × 2 | 5.121% | 5.021% | +0.100 | 466,212 / 457,140 |
| Inkling R1 higher-order hybrid | 5–120 | 16 × 2 | 5.721% | 5.096% | +0.626 | 435,130 / 387,531 |
| Inkling-2-Mini, released checkpoint, EP8 | 3–6 | 2 × 8 | 5.272% | 5.299% | −0.026 | 30,983 / 31,136 |
| Untied Nova MoE R2 | 3–115 | 60 × 8 | 31.270% | 31.294% | −0.024 | 1,204,065 / 1,204,990 |
| Limite-1B, native attention | 3–20 | 32 × 4 | 32.948% | 32.273% | +0.675 | 899,512 / 881,078 |

All seven pairs match the useful FLOPs/input token, parameter count, precision, batch geometry, source-data checksum and measured update indices. The first six use the NVFP4 expert recipe and the last uses BF16. Arch ran below Nanoarch in four pairs and above it in three. The largest deficit was 0.375 percentage points for TrainNova 2:2:2 B. The Mini gap was 0.026 percentage points, or 0.49% of Nanoarch's MFU.

Every pair used a different training order between repositories. The R1 runs used head chunks of 32,768 in arch and 1,024 in Nanoarch and used different learning rates. The other five Nanoarch configurations enabled head compilation and arch disabled it. Untied Nova, 2:2:2 and native Limite also used different schedules and weight decay. For native Limite the matching geometry comes from the first 20 updates of Nanoarch's 180-update flagship run. These measurements establish point estimates only. Repeated, order-matched runs would be needed to attribute a difference to an implementation or test throughput equivalence. [Arch overnight receipts](../results/overnight-20261203/runs) · [Arch Mini microbatch probe](../results/mfu-probes-20261203/p3a_fix_inkling2_mini_26b_ep8_mbs2) · [Nanoarch December 1 runs](../../nanoarch/results/ultimate-merge-20261201/runs) · [Nanoarch December 2 R1 runs](../../nanoarch/results/nova-inkling-nextgen-20261202/runs)

### Mini EP8 follow-up on December 8

The follow-up uses the released checkpoint, seed 42 and the same 262,144 input
tokens per optimizer update. Each timing pair runs on one eight-B300 node from
two frozen source snapshots with checksum-matched data. The candidate reduces
host synchronization and padding in expert dispatch and removes a redundant FP32
weight-gradient buffer in the vocabulary head. The expert test compared real
stochastic-rounding forward outputs and gradients element by element. An ABBA
head test compared CE, KL, hidden gradients and the entire weight gradient at
the deployed vocabulary size, including a second case with multiple chunks and
a fractional normalizer. All five tensors matched in both cases. At 4,096 input
positions the median head time fell from 12.55 to 11.82 ms and peak allocation
from 6.78 to 5.91 GiB. These timings cover the vocabulary head alone.
[Expert qualification](../results/inkling-mini-mfu-repair-20261208/qualification/results.xml) ·
[Head measurements](../results/inkling-mini-mfu-repair-20261208/head/qualification.json)


At microbatch 2 with eight accumulation steps per rank, the first candidate
reduced peak allocated memory by **13.48 GiB**. It took longer to complete the
six-update run. The paired runs used identical training order, checkpoint,
quantization policy, loss normalization and 30,631,173,120 useful FLOPs per
input token. Initial validation CE was 5.921033 in both. Final validation CE
was 5.046586 for the reference and 5.046201 for the candidate. The maximum
absolute difference in training loss was 0.000905.

| EP8, microbatch 2 × 8 | Reference | First compact candidate |
| --- | ---: | ---: |
| Updates 3–6, training MFU | 3.722% | 1.923% |
| Updates 4–6, compile-free training MFU | 5.534% | 5.361% |
| Updates 4–6, global input tokens/s | 32,522 | 31,504 |
| Peak memory, GiB | 185.71 | 172.23 |
| Wall seconds through final validation | 307.83 | 479.79 |

Both runs compiled additional TileLang shapes in update 3. The candidate
generated 14 distinct expert workspace shapes from 8,192 to 114,688 rows as routing
changed. Warm throughput fell 3.13% over the last three updates, even though
the isolated kernels ran faster. The historical Nanoarch point used a
different data order. [Matched eight-rank timings and numerical deltas](../results/inkling-mini-mfu-repair-20261208/matched-2x8.json) ·
[Compiled workspace shapes](../results/inkling-mini-mfu-repair-20261208/workspace-cache.json)


The 4 × 4 pair reversed run order and used the historical 16,384-position head
chunk. The reference used 254.59 GiB and the first candidate
used 237.38 GiB. Updates 3–6 reached
4.047% and
1.478% MFU respectively. The candidate
continued compiling through update 5. On update 6, the sole common
compile-free update in that window, reference and candidate reached
6.499% and 6.085%.
Final validation CE was 5.131384 and 5.132484,
respectively. The first compact allocation policy failed the throughput gate in
both batch geometries. [Matched 4 × 4 timings](../results/inkling-mini-mfu-repair-20261208/matched-4x4.json)


A second 2 × 8 candidate uses one common 40,960-row workspace for typical and
lightly loaded ranks. Heavily loaded ranks use the reference capacity. This
adds at most one activation shape per batch geometry. Its B300 test confirmed
identical forward outputs and gradients at a fixed stochastic seed. Over updates
4–6, throughput rose from 32,522 to 32,899 input tokens/s, or **5.534% to
5.598% MFU (+1.16% throughput)**. Peak allocation fell from 185.71 to
178.31 GiB. Final validation CE was 5.046586 for the reference and 5.047525
for the bounded candidate. Updates 3–6 measured 3.722% and 5.429% MFU.
The candidate finished in 82.69 s with a warm kernel cache. This short result qualified the bounded
candidate for the 20-update comparison. [Bounded candidate qualification](../results/inkling-mini-mfu-repair-20261208/bounded-qualification/results.xml) ·
[Bounded candidate and reference timing](../results/inkling-mini-mfu-repair-20261208/matched-bounded.json)


The 24-update confirmatory runs used four warmup updates and the same training
order on eight B300s. Over the remaining 20 updates, the bounded implementation
increased **training MFU from 5.747% to 5.912%** and throughput from **33,770
to 34,739 input tokens/s (+2.87%)**. The 5,242,880 measured inputs took
155.25 s and 150.92 s, respectively. Peak allocation fell from 185.64 to
178.67 GiB. Final validation CE was 4.416919 and 4.416934. Both runs completed
all 24 optimizer updates. Including initialization and validation, the reference
took 222.50 s and the candidate took 226.60 s. This pair qualified the bounded
workspace, routing and head changes for the sustained training path.
[20-update comparison across all eight ranks](../results/inkling-mini-mfu-repair-20261208/matched-steady-bounded.json) ·
[Qualified source hashes](../results/inkling-mini-mfu-repair-20261208/bounded-promotion.json)

A separate rank-0 profile of one 2 × 8 training microbatch recorded 240 NCCL
send/receive kernels across 48 layer visits. Their cumulative instrumented
duration was 1,236 ms, including time waiting for peers. In the most imbalanced
layer of each of three updates, the busiest rank received 3.01×, 2.90× and
3.16× the mean number of expert assignments. Relative attention
took 205 ms for the query-gradient kernel, 98 ms for the key/value-gradient
kernel and 74 ms for the forward kernel. Grouped MXFP8 expert weight and input
gradient GEMMs took 18 ms and 15 ms respectively. The instrumented microbatch
took 2,221 ms. CUDA annotation ranges overlap the underlying kernel events.
The timing comparison above uses separate uninstrumented runs.
[Profile and kernel ownership](../results/inkling-mini-mfu-repair-20261208/profile-report.json) ·
[Global per-layer expert counts over three updates](../results/inkling-mini-mfu-repair-20261208/placement-histograms.json)

The placement trial used the first update's routing histogram to assign 128
logical experts per layer to eight ranks and checked the layout on two later
updates. Both arms used the original training implementation, without the
separately qualified routing, workspace and head changes. The 4 × 4 pair ran
16 updates from the released checkpoint and timed the last 12. Placement raised
training MFU from 6.524% to 6.889%, reduced peak allocation from 255.16 to
250.09 GiB and changed final validation CE from 4.711266 to 4.711172.
Full wall time increased from 150.55 to 156.20 seconds, including setup and the
trial's round-trip checks of every expert weight. Initial CEs were 6.090429
and 6.087695. The logical router, bias update, objective and useful FLOP
accounting were identical. [Matched trial and acceptance checks](../results/inkling-mini-mfu-repair-20261208/placement/result.json) · [EP8 numerical comparison](../results/inkling-mini-mfu-repair-20261208/placement/gpu-check.json)

To opt in on a fresh native EP8 Mini run, pass
`--expert-placement recipes/pretrain/inkling2_mini_ep8_placement_v1.json`.
The trainer exchanges complete expert weights before constructing the optimizer.
Each rank checkpoint records the complete physical-to-logical expert order and
its checksum alongside the weights and optimizer state. On resume,
`--ckpt-load <step-directory>` restores the recorded order automatically.
An explicit layout or `--expert-placement canonical` must match the saved
order. The loader requires the original rank and world size, and checks layout
and step agreement across shards. Fresh runs without a layout and checkpoints
created before placement support use canonical order.
[Versioned Mini EP8 layout](../recipes/pretrain/inkling2_mini_ep8_placement_v1.json)

The production checkpoint path passed a two-B300 test with native NVFP4 expert
execution and fixed rounding. Canonical and placed models had exactly equal
parameters after one AdamW update when compared in logical order. Reloading
the placed checkpoint reproduced the model, FP32 masters, Adam moments and
the next optimizer update bit for bit. The test also restored a legacy
canonical checkpoint and rejected incompatible or incomplete shard metadata.
[Production checkpoint and optimizer qualification](../results/inkling-mini-mfu-repair-20261208/placement-resume-v2/qualification.json)

A production run through `archlab-pretrain --expert-placement` used the same
16 updates, released checkpoint, data order and 4 × 4 configuration as the
two original arms. The normal entry point reached **6.968%** with the full
maintained source and opt-in placement. The new attention backward path
applies at microbatch 2. All three timings used the same node at different
times. [Production run, controls and numerical comparisons](../results/inkling-mini-mfu-repair-20261208/placement-production/result.json)

| Native Mini EP8, 4 × 4 | MFU, updates 5–16 | Input tokens/s | Warm training time | Full wall time | Peak allocation | Initial CE | Final CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original canonical | 6.524% | 38,336 | 82.06 s | 150.55 s | 255.16 GiB | 6.090429 | 4.711266 |
| Original with placement only | 6.889% | 40,482 | 77.71 s | 156.20 s | 250.09 GiB | 6.087695 | 4.711172 |
| Maintained trainer with placement | **6.968%** | **40,945** | **76.83 s** | **145.49 s** | **244.43 GiB** | 6.087695 | 4.711334 |

Against the original canonical arm, throughput increased **6.81%** and final
CE increased by 0.000068. Against the original arm with the same placement,
the largest step-loss difference was 0.00166 and the largest relative
gradient-norm difference was 1.716%. Each control was reused from its completed
16-update run. [Immutable execution manifest](../results/inkling-mini-mfu-repair-20261208/placement-production/SOURCE-v2.sha256)

The sustained run used the same maintained source, expert layout, released
weights, data order and 4 × 4 geometry. It extended the cosine schedule to
128 updates and evaluated the fixed validation batch every 32 updates. The
first four updates warmed the trainer. The next 124 took 761.94 seconds for
32,505,856 input tokens. Maximum allocation across ranks was 239.34 GiB.
Total elapsed time was 868.76 seconds including setup and all five validations.

| Measured updates | Training MFU | Input tokens/s | Validation CE at interval end |
| --- | ---: | ---: | ---: |
| 5–32 | 6.975% | 40,989 | 4.164430 |
| 33–64 | 7.295% | 42,868 | 3.598759 |
| 65–96 | 7.358% | 43,237 | 3.368261 |
| 97–128 | 7.390% | 43,427 | 3.311594 |

These intervals describe one run with a 128-update learning-rate schedule.
The 16-update pair above supplies the controlled estimate of the implementation
gain. The sustained run used `--no-checkpoint`.
[All-rank sustained audit](../results/inkling-mini-mfu-repair-20261208/production-sustained/result.json)

A four-rank diagnostic compared NCCL with the installed DeepEP transport using
the actual 2,304-wide, 16-local-expert layer. The outputs and four gradients
were bit-identical. Median complete layer forward/backward times were
5.05 and 4.42 ms in the two NCCL rounds, versus 5.69 and 5.65 ms for DeepEP.
The EP8 experiments kept NCCL. [Four-rank transport measurements](../results/inkling-mini-mfu-repair-20261208/deep-ep-probe-4.json)

The attention pilot moved the two relative-position gradient contractions to
matrix multiplication. At the deployed 2 × 2,048 input shape, median attention
backward fell from 6.26 to 4.24 ms for sliding attention and from 7.24 to
4.67 ms for global attention. Transient allocation rose by 194.88 MiB.
Query, key, value and sink gradients were bit-identical in both cases.
The other two gradients had relative L2 error below 0.00007. These are
single-layer measurements. [Attention experiment at both windows](../results/inkling-mini-mfu-repair-20261208/attention-probe/probe.json)

The full EP8 run then compared the new attention backward pass against the
qualified bounded-workspace trainer. Both used canonical placement, 2 × 8
geometry and the released checkpoint. Across updates 5–16, throughput increased
from **34,165 to 38,265 input tokens/s** and training MFU rose from **5.814% to
6.512%**. Warm training time fell from 92.08 to 82.21 s. The first four updates
took 38.66 and 39.74 s respectively. Full wall time, including initialization
and both validations, fell from 163.21 to 155.93 s. Maximum allocation across
ranks was 179.418 and 179.429 GiB. Initial validation CE matched at
5.921033 and final CE changed from 4.638072 to 4.637001. The largest per-step
training loss difference was 0.00728 and the largest relative gradient-norm
difference was 3.535%. The maintained kernel uses GEMMs for the tested
2 × 2,048 shape with 24 query heads, eight KV heads and relative extent 1,024.
[Matched training, memory and gradient measurements](../results/inkling-mini-mfu-repair-20261208/attention-trial/result.json) · [Public autograd qualification](../results/inkling-mini-mfu-repair-20261208/attention-public-qualification/test.xml)

### Other overnight variants

The remaining overnight variants have the following post-warmup results. Two superficially similar Triadic pairs execute different workloads.

| Arch arm | Arch training MFU | Closest Nanoarch evidence |
| --- | ---: | --- |
| 2:2:2 B, HeadwiseMuon | 19.03% | December B reference used AdamW |
| 2:2:2 EDC + MatrixStream + Triadic, AdamW / HeadwiseMuon | 8.25% / 8.03% | 6.13% with all-attention scope vs global-only in arch, and a different FLOP estimate |
| Inkling-2-Mini, EP8, microbatch 4 × 4 | 6.42% | Six-step Mini reference used 2 × 8 |
| GLM5 R1 loop, AdamW / HeadwiseMuon | 5.46% / 5.21% | No corresponding December Nanoarch run |
| Limite-1B W4 simplicial | 17.47% | 16.88% at 24 × 2 per rank vs 32 × 4 in arch |
| Limite-1B Triadic | 15.67% | 14.71% at 24 × 2 with feature dimension 4 vs 16 in arch. Useful FLOPs/input token are 6.265G vs 7.119G |
| Limite-1B MLA rank 128 | 20.23% | November runs use context 512 and include a teacher forward |
| Limite-1B scalar GDN | 26.11% | November runs also include a teacher forward. Arch validation CE worsened from 8.14 to 11.93 |

Earlier arch overall MFU excludes initialization and checkpoint writing, even for the 115-step run that saved a checkpoint. New pretraining receipts record both scopes and include setup, validation and checkpoint writes in overall elapsed time. Finite TrainNova streams now count only real final-batch inputs toward useful FLOPs.

## Single-B300 TrainNova reproduction

The full-schedule Nanoarch campaign used BF16, context 4,096 and a global batch of 256. Three seeds completed for each of nine arms. Mean post-warmup training MFU ranged from **16.29% to 22.12%** in 1:1:1 and **13.57% to 19.00%** in 2:2:2. Arch has two three-update fresh admissions. Seed, training-order hash, head chunk, batch geometry and FLOP estimate match the corresponding Nanoarch runs. The table compares the third update on both sides. Full-schedule Nanoarch MFU excludes updates 1–10.

| Cohort, LoopWeave + shared gains, seed 1234 | Arch update 3 | Nanoarch update 3 | Δ pp | Arch / Nanoarch seconds | Nanoarch three-seed mean after warmup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1:1:1, 2.00B training tokens | 16.609% | 16.704% | −0.096 | 1.549 / 1.540 | 16.44% |
| 2:2:2, 3.18B training tokens | 13.702% | 13.654% | +0.048 | 2.991 / 3.001 | 13.57% |

The longer arch measurements and an async RL MFU for the released multimodal policy are still open. The two admissions each measured one update after arch warmup. [Arch fresh admissions](../results/trainnova-baselines-20261203/training-admission) · [Nanoarch fresh leaderboard](../../nanoarch/results/trainnova-baselines-20261203/LEADERBOARD.json) · [Nanoarch full-run timings](../../nanoarch/reports/trainnova-baselines/fresh-results.md)

## Mini checkpoint selection

Nanoarch's rank-8 head fit reduced development cross-entropy on the broad pool from 0.76082 to 0.70745. The released parent solved 21/32 independent MBPP tasks. The adapted model solved 19/32 and scored 18/32 in two serial repeats. On the subsequent 88-task selection panel, a retention-heavy candidate recovered the parent's 17/24 code score and improved document reading from 7/8 to 8/8. It added a generation-limit hit against the previous candidate. The saved supervisor state recorded 600 completed evaluations across both models and no confirmed Mini candidate. The released Mini is the comparison point for a subsequent RL wave. [Retention report](../../nanoarch/results/retention-retries-20261205/issue-body.md) · [Supervisor receipt](../../nanoarch/results/retention-retries-20261205/program/state.json)

The local audit validates each training summary against the unrounded step log, records SHA-256 hashes and uses the common step window for every comparison above. Rebuild it from the two checkouts with `python results/nanoarch-mfu-20261206/audit.py`. [Audit and derived receipt](../results/nanoarch-mfu-20261206)
