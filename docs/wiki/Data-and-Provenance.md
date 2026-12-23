# Data and Provenance

## Identities to preserve

| Item | Record |
| --- | --- |
| Data | Immutable revision, relative file inventory, sizes and content hashes |
| Tokenizer | Native assets, vocabulary identity and rendering implementation |
| Run | Architecture, objective, budget, data order, runtime and parent checkpoint |
| Attempt | Separate identity for each launch or operational retry |
| Initialization | Shared-parameter identity and variant-specific initialization |
| Checkpoint | Complete model/optimizer/RNG state and reconstructable cursor |

Metadata verification checks inventory and sizes against a trusted prior ledger. Full verification rehashes content. Record the chosen mode.

## Inkling Mini visual-action RL

The `inkling-mini-visual-actions-v1` directory under the configured OSS dataset root contains
`train.parquet`, `validation.parquet` and `manifest.json`. Each example has one PNG, a user
prompt, private verifier state and source and group IDs. The immutable manifest has SHA256
`96e9128a617a83407adcf24b84efd64ed4cc5c4ee37279209ad4864c7c4c102e`.

| Task | Train | Validation | Success criterion |
| --- | ---: | ---: | --- |
| Visual navigation | 2,534 | 369 | A legal shortest route from the green circle to the orange square |
| Workplace actions | 255 | 44 | Correct mock function and every argument, using the pictured staff directory |

The navigation curator takes reachable maze and shortest-path layouts from NVIDIA's
Nemotron-RL-ReasoningGym-v1 train split. It checks the source shortest distance, keeps
the original endpoints and samples additional start–goal pairs at varying distances.
Rotations and reflections of each wall layout belong to one split. Legal routes that
reach the goal with extra moves score 0.75. Incomplete legal routes earn up to 0.25
times the fraction of the original distance closed. Invalid moves and moves after the
goal score zero.

The workplace curator selects email creation, project-task creation and CRM lead creation
from NVIDIA's Nemotron-RL-agent-workplace_assistant. It supplies a per-request synthetic
directory with distractors and substitutes the pictured mailbox into the reference
arguments. Three training renderings per request vary the mailboxes. The official
validation split reserves its prompts and actions first. A correct function with the
exact argument keys earns partial credit for matching values. All calls are scored
offline. Both tasks score explicit length truncation as zero.

Both sources use CC BY 4.0. The manifest credits the publisher, links the sources and
records revisions, input/output hashes, modifications, split sizes and seed 639. The
curator checks exact prompt, PNG and function-name overlap against Nanoarch's frozen
88-item selection and 144-item confirmation panels. All 3,202 references passed the
verifier. The native Inkling processor in Transformers 5.25.1 encoded every published
row with matching image slots and pixels. Navigation prompts used 90–138 tokens and
workplace prompts used 225–251 at reasoning effort `none`. Held-out rollout success
measures model performance.

The training-only `archlab.data.inkling_decisions.decision_view` reads these rows in
memory and returns a public prompt with the original PNG, four action labels and a
separate binary reward for each label. On navigation boards, U, D, L and R commit
one move. Every legal first move that reduces shortest-path distance earns 1. On
workplace requests, A through D select a person from the pictured directory in
top-to-bottom order. The verifier renders the reference mailbox in the v1 font and
requires exactly one pixel-identical mailbox crop. The policy sees the original
request, directory and row-selection instructions. Training uses the train split.
Selection and confirmation measure full routes and complete workplace calls with
the original prompts and verifier.

Rebuild into a fresh node-local directory using Python 3.12, Pillow 12.2.0 and PyArrow
25.0.0. Set `POOL_HTML` to the SCIAGI catalog HTML and `NANOARCH_PANELS` to the
`evaluation` directory in Nanoarch's `retention-retries-20261205` results. The catalog
updated with this dataset reproduces both Parquet hashes. The manifest records the
hash of the catalog HTML used on each build.

```bash
PYTHONPATH=src python -m archlab.data.inkling_visual_actions \
  --catalog "$POOL_HTML" --nanoarch-evaluation "$NANOARCH_PANELS" \
  --scratch-output "$NODE_LOCAL_SCRATCH/inkling-mini-visual-actions-v1"
```

## Inkling Mini visual and formal actions v2

The private data-pool catalog lists `inkling-mini-visual-formal-actions-v2` as
record `462b73c228ed`. Its immutable manifest SHA-256 is
`7a79f744f310b281df2533cc65f764de8f14cdea070bd7cc2ab98bc8c433e33e`.

The long-route supplement `inkling-mini-navigation-long-routes-v1` is catalog
record `b709bde70b21` with manifest SHA-256
`fd97bf8ad59b1f17743d2b0eb1d4f3304428005eeeb49f36a8c1b8183cfbd2ef`.
Its three Parquet splits contain 263 training, 24 pilot and 36 final-test
boards. All have shortest paths of four to eight moves. Wall layouts are
disjoint across the three splits and from the published parent pool, including
rotations and reflections. The two 256-board training plans add 249 references
to existing parent training rows. Every public prompt asks for directions.
Each generated row passed the original simulator's full-route and invalid
termination checks. Two independent builds produced identical files.
[Builder](../../src/archlab/data/inkling_navigation_supplement.py) ·
publication and split counts (`results/inkling-mini-navigation-masked-grpo-20261208/dataset-publication.json`) ·
private catalog verification (`results/inkling-mini-navigation-masked-grpo-20261208/catalog-http-receipt.json`)

The native-route GRPO curriculum `inkling-mini-native-route-grpo-curriculum-v1`
is catalog record `6b83b006a75c`, with manifest SHA-256
`c9368cde2ef8e492268237d22b1e74b588b9034a4114880ca244eccba3c7c4de`.
The frozen single-response head scored 384 training layouts. Its probability
of generating a complete shortest route determined the two pilot schedules.
`train.parquet` contains 32 pilot layouts and `continuation.parquet` contains
188 layouts reserved for the conditional extension. Validation and test each
contain 36 separate layouts, balanced across distances of two to four moves.
All 292 layouts are distinct under rotation and reflection and exclude 1,699
previously reserved layouts. The training plan also references workplace and
formal retention tasks. The native sampler supplies the termination reason to
`shortest_route_reward`. A complete shortest route earns one, and a truncated
answer earns zero. Prefix progress is recorded separately for diagnosis.
[Builder and reward](../../src/archlab/data/inkling_route_curriculum.py) ·
[Training contract](../../recipes/rl/inkling_navigation_open_curriculum.json) ·
verified catalog entry (`results/inkling-mini-navigation-open-curriculum-20261208/catalog-http-receipt.json`)

The private catalog lists `inkling-mini-workplace-email-diagnostics-v1` as
record `e6e2208a6477`. It contains 24 training groups with a natural email
request, a synthetic four-contact directory image and a complete tool-action
verifier. Eight requests give straightforward instructions, eight put the
message first and eight include a distractor. The split commitments cover
42 reserved situations. The source draft-review study observed the same
binary task outcome for submission and neutral review on all 72 episodes.
The manifest SHA-256 is
`053a51af4d82b3d86983548ca116f40fe09fc5bea764f1fcdfba916bd0de6ec4`.
private catalog verification (`results/inkling-mini-workplace-email-diagnostics-20261209/catalog-http-receipt.json`) ·
split audit and verifier checks (`results/inkling-mini-workplace-email-diagnostics-20261209/source-audit.json`)

The visual and formal v2 release retains all v1 rows, including a byte-identical copy of the v1
validation split. New visual navigation boards and workplace directory states
are disjoint from both v1 splits. The 768 training menus contain four
equal-length routes each. The four-choice training projection executes the
selected route. Fresh navigation evaluation requires the model to generate
a complete route from the image. Release and overlap receipts: `results/inkling-mini-math-tools-20261208/pool-integrity.json`.

| Split | Navigation | Workplace | Formal | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 4,070 | 2,271 | 33 | 6,374 |
| Validation | 549 | 184 | 19 | 752 |

The formal track covers selecting an encoded statement, selecting premises,
repairing proofs, producing counterexample witnesses and sequencing tactics.
Four training families cover Abel, Euclid, Galois and Laisant. Three held-out
families cover Four Color, Wilson and Auric. Each row identifies its upstream
commit, source file, license, declaration, and mathematical specialization.
The release includes the licensed source passages in their original Lean files
and the licenses. The historical works are attributed separately.
[Seed manifest](../../recipes/rl/inkling_formal_sources.json)

Every formal reference closes a Lean 4.36.0 goal. All four decision choices were
checked for each of the 52 tasks. Nine trajectory references include native
intermediate goal states. The longest two have nine and twelve actions. Each
formalization has an independent target proof and uses definitional equality
to score the selected statement. Source fidelity is a separate review of the
encoded assumptions, conclusion and scope. The Four Color compactness exercise
takes the finite theorem as a hypothesis and records the source generalization's
dependency on a private megatheorem axiom. The Abel composition source uses
standard axioms. The scope of each reported upstream axiom list is recorded
separately from the dependencies the kernel found in the submitted proof.
[Kernel reward contract](../reference/lean-reward.md)

For a rebuild, resolve `DATASET_ROOT` from the storage layout and use the
Nanoarch retention panels described above. Set `LEAN` to the verified 4.36.0
binary and `SCRATCH` to node-local storage. The two output directories must be
new. The released source cache contains all the pinned source and license files.

```bash
PYTHONPATH=src python -m archlab.data.inkling_visual_expansion \
  --prior-pool "$DATASET_ROOT/inkling-mini-visual-actions-v1" \
  --nanoarch-panels "$NANOARCH_PANELS" --scratch-output "$SCRATCH/visual-v2"

PYTHONPATH=src python -m archlab.data.inkling_visual_formal_pool \
  --parent "$DATASET_ROOT/inkling-mini-visual-actions-v1" --visual "$SCRATCH/visual-v2" \
  --source-cache "$DATASET_ROOT/inkling-mini-visual-formal-actions-v2/source-cache" \
  --sources recipes/rl/inkling_formal_sources.json --lean "$LEAN" \
  --output "$SCRATCH/inkling-mini-visual-formal-actions-v2"
```

## Preprocessing rules

Use the model's native encoding. For DeepSeek V4.1, the official Python encoder defines message and supervision boundaries.

Preserve unfinished source conversations and their quality flags. Do not fabricate tool results, final answers, or EOS. Conversion and training decide different things: the training recipe selects supervision, packing, and target masks.

Only completed parts with verified payloads enter a training manifest. Group related examples across reasoning modes before splitting; exact-hash checks do not exclude paraphrases.

## Artifact locations

| Location | Intended contents |
| --- | --- |
| `docs/recorded-results/` | Versioned compact historical evidence |
| `src/archlab/data/` | Packaged frozen campaign data |
| Local `results/` | Detailed runs, checkpoints, receipts and logs |
| Local `.runtime/` | Private runtime and service state |
| OSS datasets root | Raw corpora, prompt-only RL datasets and shared source caches |
| OSS datasets root / `tokenized/` | Token-ID corpora, indexed shards, prepared SFT/RL token arrays and their staging archives |

Local run paths are artifact identifiers, not downloadable GitHub links. Teammates need the correct mounted storage or a verified mirror.

## Dataset naming and relocation

Repo-owned derivatives use lowercase kebab-case names that identify the source,
tokenizer or task, and existing revision/version. Token-count labels use `100b`.
Preserve established revisions; renaming storage does not create a new scientific
dataset version. Name staging archives after their dataset with a `-staging`
suffix. Put tokenized derivatives under `${DATASET_ROOT}/tokenized/`, preserving
their tokenizer/revision-specific leaf names. This layout covers user-owned data
across projects, not just this repository. Keep tokenizer assets with their
dataset when they are part of its verified contract.

Only reorganize folders with explicit ownership evidence. Shared upstream caches
and folders belonging to other teams retain their names. Never infer ownership
merely because a recipe reads a dataset.

The 2026-10-12 relocation established these leaf names. They now live under
`tokenized/` following the 2026-10-16 storage consolidation:

| Previous path | Leaf name under `tokenized/` |
| --- | --- |
| `base_data` | `nemotron-math-v2-qwen38-0997f410c57a-chat-v1-staging` |
| `evergreen/qwen38-27b-agentic-peft-20260829` | `qwen38-27b-agentic-peft-20260829` |
| `fineweb100B-qwen2p5-2f37459` | `fineweb-100b-qwen2p5-2f37459` |
| `fineweb100B-qwen2p5-f078881` | `fineweb-100b-qwen2p5-f078881` |
| `fineweb100B-qwen2p5-f5d8d57` | `fineweb-100b-qwen2p5-f5d8d57` |
| `fineweb-edu-100BT-qwen2p5-c0382117-v1` | `fineweb-edu-100b-qwen2p5-c0382117-v1` |
| `fineweb-edu-100BT-qwen38-de4b8e4d43b9` | `fineweb-edu-100b-qwen38-de4b8e4d43b9` |

The staging archive is `staging-20261012.tar.gz`; its manifest identifies the
original member paths for restoration. Dataset rows and binary payloads were
not transformed. Operational JSON indexes and maintained launch defaults follow
the canonical paths. Historical run receipts and frozen source remain unchanged;
replays must explicitly supply the relocated dataset paths. The two incomplete
FineWeb attempts (`2f37459`, `f078881`) remain incomplete and are not training-ready.

The local receipt `results/dataset-layout-20261012/MIGRATION.json` records
ownership evidence, complete file inventories, full SHA256 for files up to
16 MiB, and size plus first/middle/last chunk hashes for larger payloads. Original
metadata is preserved under ignored `.legacy/20261012/dataset-layout/`.

## Tokenized storage consolidation (2026-10-16)

All 22 identified user-owned tokenized dataset folders are grouped under
`${DATASET_ROOT}/tokenized/`: FineWeb GPT-2 and Qwen derivatives, indexed Nemotron
pretraining data, Nemotron Math variants, Limite agentic bootstrap data, the
GSM8K tokenization cache, and Qwen agentic PEFT segments. Existing dataset versions
and completion status are preserved. A folder's presence here does not make an
incomplete preparation training-ready.

Four older leaf names were normalized:

| Previous leaf | Canonical leaf |
| --- | --- |
| `fineweb100B` | `fineweb-100b-gpt2` |
| `fineweb10B` | `fineweb-10b-gpt2` |
| `Nemotron-Pretraining-Specialized-v1-indexed` | `nemotron-pretraining-specialized-v1-indexed` |
| `Nemotron-Pretraining-Specialized-v1-smoke-indexed` | `nemotron-pretraining-specialized-v1-smoke-indexed` |

The FineWeb download receipt and checksum lists now live inside their dataset
folders as `DOWNLOAD_COMPLETE.json`, `SHA256SUMS`, and `SHA256SUMS.partial-19`.
Checksum-list filenames are relative to the containing dataset directory.
The 10B partial checksum list remains partial.

Prompt-only MiMo RL Parquet files have no stored token IDs and remain outside
`tokenized/`. Raw corpora, retrieval indexes and model/tokenizer caches are also
separate. No dataset was re-tokenized or deleted.

The receipt `results/dataset-tokenized-layout-20261016/MIGRATION.json` records
the explicit move list and verification: every file's coverage and size, full
SHA256 for files up to 2 MiB and all JSON metadata, and first/middle/last 64 KiB
SHA256 samples for larger payloads. This is not a full rehash of the large
payloads. Operational shard indexes follow the new paths; immutable manifests
and historical provenance retain their original hashes. `PATH-MAP.json` maps
their old locations to canonical storage. Edited originals are backed up under
ignored `.legacy/20261016/dataset-tokenized-layout/`.

`tokenized/INDEX.json` lists the datasets and format/readiness notes, and
`tokenized/RELOCATIONS.json` publishes the old-to-new root map alongside the data.
The audit also updated 40 executable launch/preparation handles across Arch and
Engram under `/mnt/nas/evergreen`; `HANDLE-CHANGES.json` records the external and
local operational edits. Historical receipts and pinned snapshots remain intact.
The staging archive's restore location was updated separately; its archive bytes
and historical member paths remain unchanged.

**Reference:** `src/archlab/preprocessing/README.md`.
