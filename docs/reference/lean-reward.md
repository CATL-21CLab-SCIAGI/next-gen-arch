# Lean reward contract

The Lean reward checker accepts an immutable, reviewed task specification and a model response containing action IDs. The caller owns and pins all imports, declarations, statements and menu fragments. The model can submit a bare ID, a JSON string, an array of IDs, or an object containing only `actions`. Each request admits up to 24 actions and 1,024 characters. Only trusted menu fragments are compiled.

`archlab.evaluation.lean_reward.verify_action(spec, response, *, lean, lean_path=None, timeout_seconds=12)` returns binary reward, status, Lean diagnostics, the generated program hash and audited dependencies. `observe_prefix` also accepts an empty list and returns the kernel elaborator's remaining goals with zero reward. A prefix that closes the theorem receives the same dependency audit as a terminal solution. Submitting further actions after closing the goal fails.

| Trusted field | Meaning |
| --- | --- |
| `kind` | `proof`, `repair`, `trajectory`, `premise`, `formalize`, or `counterexample` |
| `statement` | Fixed target proposition with all quantifiers, types and hypotheses. |
| `actions` | Map from short IDs to reviewed tactics. In a formalization task each ID names a candidate proposition, and exactly one selection must match the fixed proposition by definitional equality. |
| `imports`, `preamble` | Optional pinned modules and trusted declarations for the reviewed slice. Defaults to core Lean. |
| `reference_theorem`, `reference_proof` | Supply at most one. A named reference must have the fixed target type and is prohibited in the candidate's transitive dependencies. A trusted reference proof term is elaborated after the candidate. |
| `required_constants`, `forbidden_constants` | Tracked qualified names in the candidate declaration's type and proof dependency closure. |
| `allowed_private_axioms` | Exact private names of permitted PaperLib megatheorem backing axioms. Each must also pass the upstream PaperLib validator in the imported environment. |
| `source_axioms`, `source_fidelity` | Independently reviewed source metadata. The checker returns these fields separately from the actual candidate, statement and reference dependency lists. |

For example, a trajectory for `∀ n : Nat, n + 0 = n` may map `A` to `intro n` and `B` to `exact Nat.add_zero n`. The prefix `["A"]` exposes the local natural-number hypothesis and the remaining equality. The sequence `["A","B"]` proves it. A counterexample row instead fixes an existential or negated proposition and asks for a kernel-checked witness.

The checker pins Lean 4.36.0 and uses one compiler thread, an 8,192 MiB Lean memory ceiling, a 300,000-heartbeat elaboration budget and a wall-clock timeout. Successful candidates allow the standard Lean axioms `propext`, `Classical.choice`, `Quot.sound` and any individually authorized PaperLib megatheorems. `sorryAx` fails the audit. Missing imports and broken checker configuration raise infrastructure errors. Each provenance claim about a paper needs its own source comparison.

Prepare the runtime in a new node-local directory with `bash scripts/evaluation/prepare_lean_reward.sh /tmp/archlab-lean-reward`. The script verifies the official Lean release and the PaperLib audit-module source before building. Set the printed `ARCHLAB_LEAN_BIN` and `ARCHLAB_LEAN_PAPERLIB` environment variables when running `python -m pytest -q tests/evaluation/test_lean_reward.py`. Additional theorem-library imports require their own pinned builds.
