# Verification

Tests follow the maintained code domains: `architectures`, `optimizers`, `training`, `megatron`, `evaluation`, `data`, `storage`, `tracking`, `reporting`, and shared `contracts`. `integration` contains GPU/deployment admission probes; `site` covers the research site.

Run focused tests for a change, then the relevant regression suite. The full CPU suite is:

```bash
pytest -m 'not slow'
```

Notable suites for recent work:

- `tests/training/test_inkling_posttrain_sft_cispo.py` — `CISPO` advantage shaping, `--no-deep-efficiency-bonus`, thinking-prefixed SFT splices
- `tests/architectures/test_inkling2_mini_posttrain_arch.py` — `Inkling-2-Mini` construction, vision/decode invariants
- `tests/evaluation/test_lean_reward.py` & `tests/evaluation/test_formal_papers_wave3.py` — Lean `4.36.0` kernel audit and unseen family disjointness
- `tests/evaluation/test_inkling_ladder_v2.py` — Repaired Capability Ladder v2 verifiers and `WorkplaceEnv`
- `tests/evaluation/test_publication_audit.py` — Git publication boundary and submodule audit
- `tests/training/test_dlc_sandbox.py -m slow` — rootless namespace sandbox isolation checks

CPU passes and skipped GPU tests never qualify production. Admission rejects missing, skipped, or failed deployment probes and binds receipts to the exact source, configuration, upstream runtime, model, and data identities.
