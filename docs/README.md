# Documentation

This directory holds active architecture, training, evaluation, and result references alongside the checked-in Wiki guides under [`wiki/`](wiki/Home.md).

## Primary Guides

| Topic | Document |
| --- | --- |
| Architectures, pure-TileLang kernels, optimizers, streams | [ARCHITECTURES.md](ARCHITECTURES.md) |
| Pretraining, `Inkling-2-Mini` SFT/`CISPO`, `verl` RL & admission | [TRAINING.md](TRAINING.md) |
| Current results index (`Inkling-2-Mini` Waves 1–6, B300 MFU, scaling) | [RESULTS.md](RESULTS.md) |
| 8× B300 MFU comparison vs Nanoarch & EP8 follow-up | [NANOARCH_TRAINING_MFU.md](NANOARCH_TRAINING_MFU.md) |
| Lean `4.36.0` kernel-verified reward contract | [reference/lean-reward.md](reference/lean-reward.md) |
| `Inkling-2-Mini` navigation adapter reference | [reference/inkling-navigation-tool.md](reference/inkling-navigation-tool.md) |
| Artifact & OSS storage policy | [STORAGE_AND_CHECKPOINTS.md](STORAGE_AND_CHECKPOINTS.md) |
| Git publication & audit policy | [PUBLICATION.md](PUBLICATION.md) |
| Operations, tracking & runtime provenance | [OPERATIONS.md](OPERATIONS.md), [MLFLOW_TRACKING.md](MLFLOW_TRACKING.md), [RUNTIMES.md](RUNTIMES.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [PROVENANCE.md](PROVENANCE.md) |

## Checked-In Wiki Guides

| Goal | Page |
| --- | --- |
| Overview | [Home](wiki/Home.md) |
| Research scope | [Research Program](wiki/Research-Program.md) |
| Code ownership & retirement log | [Code Map](wiki/Code-Map.md) |
| Experiment design | [Experiment Design](wiki/Experiment-Design.md) |
| Runtime & backends | [Runtime and Backends](wiki/Runtime-and-Backends.md) |
| Operations & runbook | [Runbook](wiki/Runbook.md) |
| Datasets & provenance | [Data and Provenance](wiki/Data-and-Provenance.md) |
| Evaluation protocols | [Evaluation](wiki/Evaluation.md) |
| Results summary | [Results](wiki/Results.md) |
| Tracking & storage | [Tracking and Storage](wiki/Tracking-and-Storage.md) |
| Contributing & docs workflow | [Contributing](wiki/Contributing.md), [Documentation Maintenance](wiki/Documentation-Maintenance.md) |

Historical model-line Wiki snapshots remain available under [`wiki/`](wiki/Home.md): [Limite SFT comparison](wiki/Limite-SFT-Comparison.md), [Limite RL lessons](wiki/Limite-RL-Health-and-Performance.md), [Qwen Experiments](wiki/Qwen-Experiments.md), [DeepSeek Experiments](wiki/DeepSeek-Experiments.md), and [Math RL](wiki/Math-RL.md).

## Versioned Records & Retired Docs

- **Compact source evidence**: [`recorded-results/README.md`](recorded-results/README.md) (including [TrainNova baselines](recorded-results/trainnova-baselines.md) and [TrainNova 540M higher-order](recorded-results/trainnova-540-higher-order.md)).
- **Audits & frozen contracts**: [2026-09-22 conclusions audit](TRAINING_CONCLUSIONS_20260922.md), [Experiment contracts](EXPERIMENT_CONTRACTS.md), [Limite conversion contract](LIMITE_AGENTIC_CONVERSION.md), [Agentic SFT data](agentic-sft-data.md), [Limite native adapter study](limite-native-adapter-study.md), [Upstream pins](upstreams.json), and [Attribution](NOTICE.md).
- **Research page & paper**: [Research page](RESEARCH_PAGE.md) and [paper manuscript](paper/README.md).
- **Optimization ledgers**: [Marin ledger](reference/MARIN_OPTIMIZATION_LEDGER.md) and [Modded-NanoGPT ledger](reference/MODDED_OPTIMIZATION_LEDGER.md).
- **Retired documentation (`2026-12-23`)**: 38 tracked obsolete August–October 2026 top-level reports (`DEEPSEEK_V41_*`, `QWEN38_*`, and superseded backend/RL notes) plus 8 local stragglers were retired into ignored `.legacy/20261223-docs-retirement/` with SHA-256 verification in `MANIFEST.json`.

Local `results/` paths denote ignored team-storage artifacts, not downloadable GitHub files.

## Publishing the Wiki

Page sources in `docs/wiki/` can be synced to a separate GitHub Wiki checkout (`next-gen-arch.wiki.git`). Render sibling Markdown links as absolute Wiki page URLs and repository links as absolute GitHub URLs while keeping prose identical to `docs/wiki/`. See [Documentation Maintenance](wiki/Documentation-Maintenance.md).
