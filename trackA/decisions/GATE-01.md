# GATE-01 — Can the research be reproduced from Git?

- **Decision:** `CONTINUE`
- **Decision commit:** recorded by the `gate/G01-continue` tag applied to the commit that
  sets the decision line above
- **Protocol commit:** `EXP-001-v1` (`vi smoke`), committed with the CLI
- **Evidence run IDs:** `results/manifests/EXP-001/run.json`
- **Model revisions:** `hf-internal-testing/tiny-random-GPTNeoXForCausalLM`
  @ `f417fcb49b46298ae7c01308ff33bfeadc104bd3`; `EleutherAI/pythia-70m`
  @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42`; `EleutherAI/pythia-160m`
  @ `50f5173d932e8e61f858120bcb800b97af589f46`
- **Dataset hashes:** n/a — no stimulus corpus is involved in the smoke experiment

Gate definition: Section 8, Milestone 1 of [RESEARCH_PLAN.md](../RESEARCH_PLAN.md).

---

## Criteria

- [x] **C1 — A clean clone plus `uv sync --locked` can run the smoke experiment.**
- [x] **C2 — Repeated CPU runs from the same commit produce identical tokenization and metric
      outputs within the registered tolerance.**
- [x] **C3 — The run manifest contains every required provenance field.**
- [x] **C4 — A failed or interrupted run cannot masquerade as complete.**
- [x] **C5 — The Pythia-160M selective-activation smoke run completes within available memory.**
- [x] **C6 — The generated report can be rebuilt from committed summaries and manifests.**

---

## Evidence summary

### C1 — Clean clone

`git clone` into an empty directory, then `uv sync --locked --extra lens`, then
`uv run vi smoke`. The smoke run produced `logprob_sum=-48.2427`, byte-identical to the
value produced in the development worktree, and `vi data generate` reproduced
`stimuli.jsonl` at sha256 `32d93cb2…`, identical to the committed corpus. 42 tests
passed in the clone. `--locked` is used rather than a bare `sync`, so a lockfile that
had drifted from `pyproject.toml` would fail the job rather than silently re-resolve.

The interpreter is a uv-managed CPython 3.12. The pyenv 3.11.1 on the development
machine was built without `_lzma`, which `transformer_lens` needs through `datasets`;
pinning the interpreter removes that from the reproduction path entirely.

### C2 — Determinism

`test_repeated_cpu_runs_are_bit_identical` asserts `torch.equal` on logits across two
runs; `test_tokenization_is_stable` asserts identical token ids. `seed_everything`
seeds Python, NumPy and torch and records which deterministic algorithms were
unavailable rather than tolerating them silently — the recorded list is empty on this
platform.

Numerical tolerances are registered in
[configs/gates/tolerances.yaml](../configs/gates/tolerances.yaml) rather than written
into assertions, so loosening one is a reviewable commit. Two paths are pinned against
the CPU float32 reference:

| Comparison | Result |
|---|---|
| Hugging Face vs TransformerLens, Pythia-70M | relative logit gap 7.5e-6, argmax agreement 1.000 across 3 probe texts |
| MPS vs CPU, tiny fixture | within registered tolerance; argmax agreement exact |

The adapter comparison initially failed a guessed absolute bound of 1e-3 at a gap of
0.008. Measuring rather than loosening showed Pythia's logits have a scale near 1080,
making that a 7.5e-6 relative error — float32 accumulation order, not a different
model. The bound is now expressed relative to logit scale, with exact argmax agreement
required, because a single ranking disagreement would mean a Milestone 3 mechanistic
result did not describe the computation Milestone 2 measured.

### C3 — Manifest completeness

`REQUIRED_FIELDS` in `manifests.py` enumerates the Section 4.3 contract plus
`protocol_commit` and `status`. `missing_fields()` is asserted empty at the end of every
run, and `vi smoke` exits non-zero if it is not. A completed manifest was inspected
directly: run id, git commit, dirty flag, protocol id and commit, config and dataset
hashes, model and tokenizer revisions, device, dtype, seed, determinism report, library
versions, timestamps, and output paths with content hashes.

### C4 — Failed runs cannot masquerade as complete

The manifest is written as `RUNNING` on entry and only rewritten as `COMPLETE` after
outputs are hashed, via atomic replace so a reader never sees a partial file.
`test_interrupted_run_cannot_masquerade_as_complete` raises inside the context manager
and asserts the persisted status is `FAILED` with the exception recorded. `is_complete()`
requires an explicit `COMPLETE` status and a `completed_at`, so a truncated or crashed
run is not merely suspicious but formally ineligible.

The clean-worktree gate is enforced in the same spirit and was exercised twice in
anger: a gate-eligible smoke run from a dirty tree was refused, and EXP-003 refused to
start until EXP-002's own outputs had been committed.

### C5 — Pythia-160M memory

12 layers, `d_model` 768. Peak RSS 1.24 GB with the model loaded and all 12 layers
captured at the final token position. Selective capture retained 36 KiB against 1836 KiB
for the all-position capture that Section 5.1 forbids — a 98.0% reduction. Comfortably
inside the plan's 16 GB target; the development machine has 64 GB.

### C6 — Report rebuild

`vi report --gate G02` reads only committed summaries and manifests and runs no model.
It marks each run's evidence as gate-eligible only when the manifest is `COMPLETE` and
the worktree was clean, so a report cannot quietly present an exploratory run as
evidence.

---

## Failed criteria

None.

---

## Known confounds

Risks to this gate's conclusion, not to the research hypothesis.

1. **Single platform.** Every determinism result is from macOS arm64. The CI workflow
   runs the same checks on `ubuntu-latest`, but no cross-platform numerical parity
   result is registered. A future gate that compares numbers across machines needs one.
2. **MPS parity is measured on the tiny fixture only.** No parity result exists for
   Pythia-70M or 160M, so MPS remains disabled for every gate-eligible run at those
   sizes — which is the safe default, but it means the MPS path is not actually
   available yet.
3. **`transformer_lens` exposes no `__version__`.** The manifest records `"installed"`
   rather than a version string. The exact build is pinned by `uv.lock`, so
   reproduction is unaffected, but the manifest is less self-describing than intended.
4. **Determinism is verified for inference only.** No training or sampling path exists
   yet; `torch.use_deterministic_algorithms` is set with `warn_only=True`, so a future
   nondeterministic operation would warn rather than fail.
5. **The smoke experiment is narrow.** It exercises one prompt, one layer and one
   continuation. It proves the contract holds, not that every code path is correct.

---

## Sensitivity analyses

The adapter-parity conclusion was checked on three probe texts spanning different
lengths and content. Relative logit gap ranged 4.0e-6 to 7.5e-6 and argmax agreement
was 1.000 in every case, so the verdict does not depend on the choice of probe text.

---

## Authorized next work

Milestone 2 only, which is now complete and gated separately at
[GATE-02.md](GATE-02.md).

---

## Claim tier now permitted

**Tier 0.** This gate concerns tooling. No claim about any model is licensed by it.

---

## Sign-off

| Role | Name | Date | Decision |
|---|---|---|---|
| Principal | | | |
