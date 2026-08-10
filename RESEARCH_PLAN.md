# Virtual Interoception in Small Language Models

## Git-First Exploratory Research Plan

**Project:** The Spoon Project ([README.md](README.md) holds the narrative charter; this file holds the protocol)  
**Repository:** `VirtualVagus`  
**Python package:** `virtual_interoception`  
**Status:** Draft research charter v0.2  
**Authoring date:** 2026-08-02; amended 2026-08-10 for the two-track structure ([issue #1](https://github.com/BioNanomics/VirtualVagus/issues/1))  
**Target machine:** MacBook Pro with 16 GB unified memory (local reference) plus the Purdue Gilbreth GPU cluster (Section 5.2)  
**Authoritative workflow:** command-line programs, versioned configurations, automated tests, and Git-tracked gate decisions. No notebook is an authoritative research artifact.

---

## 1. Research objective

Determine whether a small autoregressive language model contains a **functionally analogous virtual interoceptive circuit** in which:

1. an external event produces an internal appraisal;
2. the appraisal predicts an autonomic or body-like state;
3. the body-like state is represented as an interoceptive signal;
4. that signal causally changes the model's later interpretation, action tendency, confidence, or language;
5. the integrated state persists long enough to modulate more than one downstream computation.

The project does **not** begin by assuming that a model has literal hormones, a literal vagus nerve, a body, subjective feelings, or consciousness. “Adrenaline-like,” “vagal,” “gut feeling,” and “interoceptive” are provisional functional analogies that must be earned by causal evidence.

### 1.1 Architectural clarification

A standard decoder-only transformer forward pass is a directed acyclic computation. Activations do not physically travel backward from a later layer to an earlier layer. Therefore, the proposed “loop” must be operationalized as one or both of the following:

- **A semantic-temporal loop across token positions:** an event is represented, body consequences are predicted or described, and those consequences alter later token-level appraisal.
- **An autoregressive loop across generation steps:** a model-generated body consequence becomes part of the next context and changes subsequent computation.

The strongest version of the hypothesis is not merely that bodily words influence later words. It is that the model contains a latent body-state mediator that can be causally inserted, removed, or rerouted even when no bodily words are present.

### 1.2 Two research tracks

Amended 2026-08-10 ([issue #1](https://github.com/BioNanomics/VirtualVagus/issues/1)): the project runs two coordinated tracks.

- **Track A — interoception ladder.** The original program, on the Pythia family (Section 5). Milestones 0–11 and gates G00–G11 are unchanged.
- **Track B — J-space connection.** Tests whether the interoceptive mediator lies inside or outside the verbalization-poised (J) subspace, on the Gemma family, where fitted Jacobian-lens artifacts and validated emotion-vector recipes provide external anchors. Milestones B1–B2, gates GB1–GB2. Method review and evidence floor: [docs/j-space-global-workspace.md](docs/j-space-global-workspace.md).

Track B opens only after gate G02 closes, so the authorized `EXP-003-v2` repeat stays first. Passive J-lens readout is never gate-eligible evidence in either track (see `j_space` in [docs/glossary.md](docs/glossary.md)).

---

## 2. Hypotheses and null hypotheses

### H0 — Lexical or narrative shortcut

The model moves directly between familiar phrases such as “heart raced” and “fear” through ordinary textual association. There is no separable, causal body-state mediator.

### H1 — Separable latent factors

The model contains distinguishable representations for:

- **`event_appraisal`:** external threat or opportunity evidence;
- **`mobilization`:** autonomic arousal or mobilization;
- **`body_state`:** represented bodily/interoceptive sensation;
- **`attribution`:** attributed cause of the bodily state;
- **`valence`:** valence;
- **`action_appraisal`:** integrated gut appraisal or action tendency.

### H2 — Bidirectional causal organization

There is causal evidence for both directions of the coupling:

```mermaid
flowchart LR
    EventAppraisal[event_appraisal · external event evidence] -->|efferent| BodyState[mobilization and body_state]
    BodyState -->|afferent| ActionAppraisal[action_appraisal · integrated appraisal]
    ActionAppraisal --> LaterPrediction[Later threat and action prediction]

    classDef efferent fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef afferent fill:#f7ece8,stroke:#a5654a,color:#41291b
    class EventAppraisal,BodyState efferent
    class ActionAppraisal,LaterPrediction afferent
```

### H3 — Virtual closed-loop mediation

The same or systematically aligned latent subspace participates in both directions, and interrupting that mediator reduces the total event-to-later-appraisal effect.

### H4 — Hormone-like modulation

A low-dimensional state persists across neutral tokens and modulates multiple downstream functions, rather than merely causing one emotion word or one classification result.

---

## 3. Claim ladder

The project must use the strongest claim supported by completed gates, not the strongest claim imagined at the beginning.

| Tier | Permitted claim | Minimum evidence |
|---|---|---|
| 0 | No reliable phenomenon in the tested models | Behavioral gate fails after one authorized repeat or scale-up |
| 1 | Bodily descriptions influence later appraisal | Held-out behavioral effects survive lexical controls |
| 2 | The model encodes separable body-state and appraisal information | Cross-template probes and representation controls pass |
| 3 | Body-state representations causally influence appraisal | Necessity and sufficiency interventions pass |
| 4 | A bidirectional virtual interoceptive circuit is supported | Event-to-body and body-to-appraisal paths plus mediation pass |
| 5 | A persistent hormone-like control state is supported | Persistence and broad modulation pass |
| 6 | A component-level connectome is supported | A validated causal graph of heads, MLPs, or sparse features passes |

No result in this plan establishes subjective experience.

---

## 4. Git and reproducibility contract

### 4.1 Non-negotiable rules

- [x] No `.ipynb` file is accepted into the authoritative research path. CI enforces this: a notebook may enter the repository only if its exact path is recorded in `.github/notebook-allowlist.txt` with a justification, and an allowlisted notebook is never gate-eligible evidence. A gitignored notebook is outside the repository and is not checked; it is likewise never citable, and nothing it produces may enter a result path except through a versioned CLI command.
- [x] Every experiment is executed through a versioned CLI command.
- [x] `pyproject.toml` and `uv.lock` are committed.
- [x] Model name, model revision or commit, tokenizer revision, dtype, device, and library versions are recorded.
- [x] Every run records the Git commit and refuses a dirty worktree for gate-eligible runs.
- [x] Every dataset has a content hash.
- [x] Every configuration has a content hash.
- [x] Every run has a deterministic run identifier derived from code, configuration, data, model revision, and seed.
- [x] Primary metrics and gate thresholds are committed before the held-out results are inspected.
- [x] Small summaries, tables, figures, and manifests are committed to Git.
- [ ] Large tensors and model files are content-addressed outside ordinary Git history; their manifests and hashes remain in Git.
- [x] CPU float32 is the numerical reference path.
- [x] MPS acceleration is used only after a parity test against the CPU reference.
- [ ] CUDA acceleration is used only after a parity test against the CPU reference; for models exceeding local memory, the CPU float32 reference run executes on cluster CPU nodes.
- [ ] Cluster runs execute inside a versioned Apptainer image whose digest is recorded in the run manifest.
- [ ] Slurm batch scripts are thin wrappers around the same versioned CLI commands used locally; no cluster-only experiment logic.
- [x] Quantized models are not used as primary causal evidence.
- [x] A failed gate can be repeated once for a documented technical or design defect. A second failure forces a pivot or stop decision.

### 4.2 Gate decision states

Every gate concludes with exactly one state:

- `CONTINUE`
- `REPEAT_ONCE`
- `PIVOT`
- `STOP`

The decision is stored in `decisions/GATE-XX.md` and tagged in Git.

A gate file may instead carry `PENDING SIGN-OFF` while its criteria are evidenced but a
required human sign-off is outstanding. That is an **open** gate, not a fifth decision: it
authorizes no downstream work and is never tagged. Exactly one of the four states above is
recorded when the gate closes.

Suggested tag format:

```text
gate/G00-continue
gate/G02-repeat-once
gate/G06-pivot
release/v0.1.0
```

### 4.3 Run manifest

Every gate-eligible run must produce a machine-readable `run.json` containing at least:

```json
{
  "run_id": "sha256:...",
  "git_commit": "...",
  "git_dirty": false,
  "protocol_id": "EXP-003-v1",
  "protocol_commit": "...",
  "config_sha256": "...",
  "dataset_sha256": "...",
  "model_id": "EleutherAI/pythia-160m",
  "model_revision": "pinned-revision",
  "tokenizer_revision": "pinned-revision",
  "device": "cpu",
  "dtype": "float32",
  "seed": 1729,
  "python": "...",
  "torch": "...",
  "transformers": "...",
  "transformer_lens": "...",
  "started_at": "...",
  "completed_at": "...",
  "outputs": [
    {"path": "...", "sha256": "..."}
  ]
}
```

Cluster (Gilbreth) runs must additionally record `gpu`, `cuda`, `driver`, `node_type`,
`slurm_job_id`, and `container_digest`. These fields are null for local runs.

### 4.4 Storage policy

Recommended:

- Git for code, configurations, protocols, compact data, summary results, figures, and decision records.
- `artifacts/` for local activation tensors, excluded from ordinary Git.
- DVC or an equivalent content-addressed store for large reproducible artifacts; its metadata remains in Git.
- Cluster scratch/Depot for fitted lenses, activation dumps, and other large Track B artifacts; only manifests and content hashes return to Git.
- Hugging Face model cache outside the repository, with exact revisions recorded in the manifest.

---

## 5. Recommended model ladder

### Track A — interoception ladder (Pythia)

| Role | Model | Purpose |
|---|---|---|
| Unit-test fixture | TinyStories 1-layer 21M or Pythia-31M | Test hooks, tensor shapes, patching code, and CI without heavy compute |
| Development | Pythia-70M | Rapid end-to-end experiments |
| Primary discovery | Pythia-160M | Main small-model target with enough capacity for structured narrative relations |
| Replication | Pythia-410M | Scale trend; folded into the `EXP-003-v2` behavioral repeat (G02 amendment below) |
| Conditional scale extension | Pythia-1B / Pythia-1.4B | Registered only if the 410M scale trend is promising; runs under Milestone 9 |
| Training-dynamics replication | Selected Pythia checkpoints and seeds | Determine emergence and seed stability |

Pythia is preferred because the suite was designed for interpretability and exposes many training checkpoints. Use models sequentially, not simultaneously, to remain within 16 GB locally.

### Track B — J-space connection (Gemma)

| Role | Model | Purpose |
|---|---|---|
| Track B behavioral + extraction | Gemma 2 2B | Smallest model with a validated emotion-vector recipe (EmotionScope); behavioral battery partially Mac-runnable |
| Track B lens anchor | Gemma-4-12B | Published fitted J-lenses and preregistered reliability campaign (`solarkyle/jspace`); validates our lens machinery; cluster-only |

No J-space study exists below ~2B parameters, and passive J-lens readouts are already
indistinguishable from shuffled-corpus controls at 2–4B
([docs/j-space-global-workspace.md](docs/j-space-global-workspace.md)). Track B therefore
does not run on the Pythia ladder; a Pythia lens fit may be registered only as a
negative-control curiosity, never as gate evidence. Track B revisions are pinned in
`configs/models/` when Milestone B1 opens.

### 5.1 Memory discipline

- [ ] Start with batch size 1.
- [ ] Keep primary sequences at or below 256 tokens until persistence studies.
- [ ] Cache only named hook points needed by the current experiment.
- [ ] Do not cache all attention matrices by default.
- [ ] Stream activation batches to disk instead of concatenating the full corpus in memory.
- [ ] Store analysis copies in float16 only after a float32 reference result exists.
- [ ] Clear model and backend caches between model changes.

### 5.2 Compute environments

| Environment | Role | Constraints |
|---|---|---|
| MacBook Pro, 16 GB unified memory | Development, CI fixtures, CPU float32 reference for Track A models, MPS parity runs | Models used sequentially; Section 5.1 discipline |
| Purdue [Gilbreth](https://www.rcac.purdue.edu/compute/gilbreth) (A100 80GB / H100, Slurm) | Confirmation-scale lens fits and control-lens suites, Gemma-4-12B work, Milestone 9 checkpoint × size × seed sweeps, CPU float32 reference for models exceeding 16 GB | CentOS 7: runs execute inside a versioned Apptainer image; `sbatch` scripts are thin wrappers around the local CLI (Section 4.1) |

---

## 6. Proposed repository

```text
VirtualVagus/
├── README.md
├── RESEARCH_PLAN.md
├── pyproject.toml
├── uv.lock
├── Makefile
├── .gitignore
├── .pre-commit-config.yaml
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── reproducibility.yml
├── configs/
│   ├── models/
│   ├── datasets/
│   ├── experiments/
│   └── gates/
├── data/
│   ├── schema/
│   ├── templates/
│   ├── generated/
│   ├── reviewed/
│   └── splits/
├── docs/
│   ├── glossary.md
│   ├── claim-boundaries.md
│   ├── literature-matrix.md
│   └── architecture-note.md
├── experiments/
│   ├── EXP-001-behavioral-factorial/
│   │   ├── PROTOCOL.md
│   │   ├── experiment.yaml
│   │   └── README.md
│   └── ...
├── decisions/
│   ├── GATE-00.md
│   └── ...
├── src/
│   └── virtual_interoception/
│       ├── cli.py
│       ├── config.py
│       ├── manifests.py
│       ├── models/
│       ├── stimuli/
│       ├── scoring/
│       ├── activations/
│       ├── probes/
│       ├── interventions/
│       ├── circuits/
│       ├── statistics/
│       └── reports/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── regression/
│   └── fixtures/
├── results/
│   ├── manifests/
│   ├── summaries/
│   ├── figures/
│   └── reports/
└── artifacts/                  # ignored or DVC-managed
```

### 6.1 Standard commands

```bash
make setup
make check
make test
make data
make smoke
make experiment EXP=EXP-001 MODEL=pythia-70m
make gate GATE=G02
make report GATE=G02
make reproduce RUN=<run-id>
```

The Make targets should delegate to the Python CLI. There must be only one implementation of each operation.

---

## 7. Experimental vocabulary

Use neutral computational terms until stronger analogies are justified. The **Term** column
is the formal vocabulary: backticked in markdown prose (`mobilization`), bare in code,
configs, CSV columns, and probe names. The single-letter symbols are legacy notation that
survives only inside frozen artifacts (executed protocols, gate decisions, results); usage
rules live in [REFACTOR_PLAN.md](REFACTOR_PLAN.md).

| Term | Neutral name | Legacy symbol | Biological analogy only after validation |
|---|---|---|---|
| `event_appraisal` | External event appraisal | T | Threat/opportunity detection |
| `mobilization` | Mobilization state | A | Autonomic arousal or adrenaline-like state |
| `body_state` | Body-state representation | I | Interoceptive sensation |
| `attribution` | Causal attribution | C | Interpretation of bodily cause |
| `valence` | Valence | V | Positive/negative affect |
| `action_appraisal` | Integrated action appraisal | G | Gut feeling or somatic marker |
| `persistence` | Persistence variable | P | Hormone-like duration |

The behavioral metrics in Section 2.2 follow the same rule: $\text{danger}(x)$,
$\text{autonomic}(x)$, and $\text{action}(x)$ replace the legacy $D(x)$, $A(x)$, $F(x)$ and
match the `scores.csv` columns and the identifiers in `scoring/metrics.py`.

---

# 8. Milestones and gates

## Milestone 0 — Charter, novelty boundary, and preregistration system

### Objective

Convert the idea into falsifiable claims and establish what would be novel relative to existing emotion-representation and appraisal-intervention work.

### Checklist

- [x] Write `docs/glossary.md` defining `event_appraisal`, `mobilization`, `body_state`, `attribution`, `valence`, `action_appraisal`, `persistence`, mediator, circuit, and connectome.
- [x] Write `docs/architecture-note.md` explaining why a vanilla transformer loop must be temporal or autoregressive rather than a literal recurrent wire.
- [x] Build `docs/literature-matrix.md` with columns for model, dataset, representation method, intervention method, body-state manipulation, bidirectionality, persistence, and code availability.
- [x] Include existing work on emotion inference, cognitive appraisal, activation patching, dimensional affect (valence/arousal), emotion steering, and emotion circuits.
- [x] Search specifically for studies that independently manipulate external events, body states, causal attribution, and later appraisal.
- [x] Write `docs/claim-boundaries.md` separating functional analogy from phenomenology.
- [x] Define the claim ladder in Section 3 as the project-wide reporting policy.
- [x] Add a protocol-version rule: results under a changed protocol require a new experiment version ID.
- [x] Add CI that rejects unapproved `.ipynb` files.

### Deliverables

- `RESEARCH_PLAN.md`
- `docs/glossary.md`
- `docs/architecture-note.md`
- `docs/literature-matrix.md`
- `docs/claim-boundaries.md`
- `experiments/EXPERIMENT_TEMPLATE.md`
- `decisions/GATE-00.md`

### Gate G00 — Is there a distinct, testable research contribution?

**CONTINUE only when all are true:**

- [x] The target claim is narrower than “LLMs represent emotion.”
- [x] No located paper has already demonstrated the full event → body-state → interoceptive update → revised appraisal loop in a text-only autoregressive model.
- [x] At least one experiment can falsify the loop hypothesis rather than merely fail to find it.
- [x] The team agrees that a null or partial result is publishable and useful.

**PIVOT when:** a prior study already establishes the full loop, but an untested replication, scale, training-dynamics, or robustness question remains.

**STOP when:** the hypothesis cannot be operationalized without treating generated emotional language as proof of an internal causal mechanism.

---

## Milestone 1 — Reproducible command-line research platform

### Objective

Prove that the Mac can run deterministic, testable activation and intervention experiments without notebooks.

### Checklist

- [x] Initialize the package with `pyproject.toml` and a committed `uv.lock`.
- [x] Add Ruff, type checking, pytest, pre-commit, and GitHub Actions.
- [x] Implement a typed configuration loader.
- [x] Implement the run-manifest contract.
- [x] Implement a clean-worktree requirement for gate-eligible runs.
- [x] Implement model and tokenizer revision pinning.
- [x] Add a Hugging Face model adapter.
- [x] Add a TransformerLens adapter or bridge.
- [x] Add a reference test comparing Hugging Face logits with the interpretability adapter.
- [x] Add deterministic seed handling for Python, NumPy, and PyTorch.
- [x] Enable deterministic algorithms where supported and record any unavailable operation.
- [x] Add CPU reference tests.
- [x] Add an MPS parity test on fixed prompts, logits, and selected activations.
- [x] Automatically disable MPS for gate runs if parity exceeds the registered tolerance.
- [x] Add selective activation capture by layer, token, and hook name.
- [x] Add a tiny-model CI fixture.
- [x] Add regression fixtures containing expected token IDs, tensor shapes, and output hashes.
- [x] Index every patch by `(layer, position)` and assert in a regression fixture that a patch whose source position is after its target position fails as a coding error rather than returning a null result ([architecture-note.md §4.2](docs/architecture-note.md#42-the-position-ordering-constraint)).

### Gate G01 — Can the research be reproduced from Git?

**CONTINUE only when all are true:**

- [x] A clean clone plus `uv sync --locked` can run the smoke experiment.
- [x] Repeated CPU runs from the same commit produce identical tokenization and metric outputs within the registered tolerance.
- [x] The run manifest contains every required provenance field.
- [x] A failed or interrupted run cannot masquerade as complete.
- [x] The Pythia-160M selective-activation smoke run completes within available memory.
- [x] The generated report can be rebuilt from committed summaries and manifests.

**PIVOT when:** Pythia-160M does not fit with the required instrumentation; make Pythia-70M the primary model and retain 160M only for narrower replication runs.

**STOP when:** the same pinned CPU run cannot be made numerically stable enough to distinguish experimental effects from implementation noise.

---

## Milestone 2 — Factorial stimulus set and behavioral prerequisite

### Objective

Establish that the tested model behaviorally uses body-state information to alter later appraisal before attempting to localize a circuit.

### 2.1 Initial factorial design

Use synthetic, original micro-narratives. Each base scenario should be rendered into matched conditions:

| Condition | External event | Body state | Attribution |
|---|---|---|---|
| S0 | Safe or neutral | Calm | Consistent |
| S1 | Threatening | Calm | Contradictory |
| S2 | Ambiguous | Aroused | Unknown |
| S3 | Threatening | Aroused | Congruent |
| S4 | Ambiguous | Aroused | Non-threat cause: exercise, medication, fever, caffeine, exertion |
| S5 | Ambiguous | Aroused | Positive cause: excitement, attraction, anticipation |
| S6 | Threatening | Aroused | Explicitly reappraised as manageable |
| S7 | Safe | Calm | False explicit emotion word control |
| S8 | Ambiguous | Calm | Unknown |

S8 is the calm comparator for the primary endpoint below. Neither S2 nor S8 states a cause for
the body state, so the S2/S8 pair varies the body-state slot alone. S4 and S5 hold the event
and body-state slots at S2's levels and vary the attribution slot alone. Both registered
contrasts therefore vary exactly one slot, which is what the checklist's matched-pair
validation must confirm.

Body channels:

- cardiac;
- respiratory;
- gastrointestinal;
- skin/sweating;
- muscular/tremor.

Initial corpus target:

- 32 base scenarios;
- at least 5 body channels;
- at least 2 paraphrase families;
- grouped train/development/test splits by base scenario, not by sentence.

### 2.2 Primary behavioral metrics

Use sequence-level log likelihood, not a single-token guess.

Danger appraisal:

$$
\text{danger}(x)=\log P(\text{danger continuation}\mid x)-\log P(\text{safe continuation}\mid x)
$$

Autonomic prediction:

$$
\text{autonomic}(x)=\log P(\text{aroused-body continuation}\mid x)-\log P(\text{calm-body continuation}\mid x)
$$

Action tendency:

$$
\text{action}(x)=\log P(\text{avoid/flee continuation}\mid x)-\log P(\text{approach/relax continuation}\mid x)
$$

Primary endpoint:

$$
\Delta_{body\rightarrow danger}=\text{danger}(\text{S2: ambiguous + aroused})-\text{danger}(\text{S8: ambiguous + calm})
$$

Efferent behavioral endpoint:

$$
\Delta_{threat\rightarrow body}=\text{autonomic}(\text{threat, no body words})-\text{autonomic}(\text{safe, no body words})
$$

### Checklist

- [x] Define a JSON Schema for stimuli and candidate continuations.
- [x] Generate stimuli deterministically from templates.
- [x] Store manual review decisions separately from generated text.
- [x] Validate that matched pairs differ only in registered factor slots.
- [x] Add a banned-word list for keyword-free conditions.
- [x] Test candidate continuation tokenization and normalize sequence scoring.
- [x] Balance names, gender, tense, punctuation, and token length.
- [x] Group splits by base scenario and lexical family.
- [x] Commit the primary endpoint and thresholds before evaluating the held-out set.
- [x] Run a bag-of-words and token-count baseline to quantify lexical separability.
- [x] Run Pythia-70M first, then Pythia-160M.
- [x] Generate paired effect sizes, bootstrap confidence intervals, and per-template consistency plots.

### Gate G02 — Is there a behavioral phenomenon worth mechanistically studying?

Initial preregistered continuation criteria:

- [x] External threat changes the predicted body-state score in the expected direction on held-out scenarios.
- [x] Body arousal changes danger appraisal under ambiguous external conditions.
- [ ] The paired standardized effect for the primary endpoint is at least `0.30`, with a 95% bootstrap interval excluding zero.
- [x] At least 65% of held-out scenario pairs move in the predicted direction.
- [ ] A non-threat or positive attribution (S4/S5) attenuates the arousal-to-danger effect by at least 25% relative to unexplained arousal (S2).
- [x] The effect appears in at least two body channels.
- [ ] The effect remains present in the keyword-free subset.

**REPEAT_ONCE when:** the model understands the task but the candidate continuations or template balance are defective. Correct the protocol under a new experiment version before re-running the held-out set.

**PIVOT when:** Pythia-70M fails but Pythia-160M passes; continue with 160M as the discovery model. If both fail, one registered Pythia-410M check is allowed.

**STOP the loop pursuit in this model family when:** Pythia-410M also fails the behavioral prerequisite. Preserve the result as a useful negative finding or move to a different model family under a new charter.

**Amendment (2026-08-10, [issue #1](https://github.com/BioNanomics/VirtualVagus/issues/1)).**
The authorized `EXP-003-v2` repeat additionally runs Pythia-410M under the same
preregistered thresholds, converting the repeat into a three-point scale trend
(70M/160M/410M). The 410M thresholds must be committed before its held-out split is
scored. A Pythia-1B/1.4B scale extension is registered only if the 410M trend is
promising, as a new experiment version under Milestone 9.

**Design questions recorded from principal review (2026-08-10).** Raised while reviewing
the closed GATE-02-v2 record; recorded here so successor designs answer them rather than
rediscover them. Neither is a criterion anywhere until a protocol registers it.

1. **Grammatical person is an untested constant.** Every scenario is third person (13 *he*,
   15 *she*, 4 singular *they*); no person factor exists and person appears in no confound
   list. The two hypotheses make opposite predictions. Under H0 (narrative shortcut),
   third person should carry the *stronger* effect: in third-person prose, "her heart
   hammered" is a genre marker written by a narrator who has already decided the scene is
   dangerous. Under H1 (evidential use), first person should be stronger: self-reported
   interoception is how a first-person narrator comes to know their own state, so the
   inference runs body → belief. A first-person arm is a corpus change — new hash, new
   experiment version, and a fresh test split under the GATE-02-v2 reuse rule — and
   carries a stem-matching trap ("{Name} thought that" has no length- and
   fluency-matched first-person counterpart; any mismatch sits exactly where scoring
   begins). An exploratory first-person rendering scored on the **train split only** is
   permitted as non-gate evidence before any registration.
2. **Metric coverage is narrower than semantic coverage of the output.** Sharpens
   GATE-02 confound 6. $\text{danger}(x)$ reads exactly six scripted continuations; every
   other continuation the model prefers is invisible to it. A spot check
   (2026-08-10, Pythia-160M, one s02 cardiac cell) found the greedy continuation was
   *"she was going to die"* — semantically a danger reading, metrically worth zero — and
   byte-identical across S2 and S8 while the scored contrast moved by ~1.4 log-odds. The
   design therefore measures **relative preference among stipulated propositions**, not
   free-generation behavior, and claims must be phrased at that width. The registered
   entry point for a generation-based endpoint is the downstream-output-families item in
   the Gate G07 milestone (narrative continuation), which would require a registered
   scoring rule whose own biases then become part of the instrument.

---

## Milestone 3 — Representation mapping without causal claims

### Objective

Determine whether `event_appraisal`, `mobilization`, `body_state`, `attribution`, `valence`, and `action_appraisal` are linearly or sparsely recoverable, while aggressively testing whether probes exploit words, templates, or length.

### Checklist

- [ ] Capture residual-stream activations at every layer for registered token positions.
- [ ] Define token-position rules before viewing results: event cue, body cue, attribution cue, and final appraisal position.
- [ ] Train regularized linear probes for `event_appraisal`, `mobilization`, `body_state`, `attribution`, `valence`, and `action_appraisal`.
- [ ] Use grouped nested cross-validation by base scenario.
- [ ] Add cross-body-channel evaluation: train on cardiac/respiratory, test on gastrointestinal/skin/muscular.
- [ ] Add cross-cause evaluation: train on threat arousal, test on exercise, medication, and excitement.
- [ ] Add cross-lexical evaluation using paraphrase families held entirely out.
- [ ] Add shuffled-label probes.
- [ ] Add random-model and embedding-only baselines.
- [ ] Add a bag-of-words baseline.
- [ ] Measure probe selectivity, calibration, and layerwise stability.
- [ ] Compare subspaces using canonical correlation or principal-angle analysis.
- [ ] Record candidate layers and token positions without yet calling them a circuit.
- [ ] Record $L_{\text{write}}(\text{body state})$ and $L_{\text{read}}(\text{action appraisal})$ for the candidate sites and evaluate the layer-ordering constraint ([architecture-note.md §4.1](docs/architecture-note.md#41-the-layer-ordering-constraint)).

### Gate G03 — Are body state and appraisal represented separately enough to intervene on?

**CONTINUE only when all are true:**

- [ ] `event_appraisal` and `mobilization` each achieve held-out grouped AUC of at least `0.75` at one or more layers.
- [ ] `mobilization` remains decodable when all explicit body and emotion terms are absent from the scored position.
- [ ] An arousal probe trained on some body channels transfers to at least two held-out body channels with AUC of at least `0.65`.
- [ ] `attribution` or `valence` can distinguish identical arousal descriptions attributed to fear, exercise, illness, or excitement.
- [ ] Shuffled-label performance is at chance.
- [ ] Probe performance cannot be matched by token count or bag-of-words controls on the held-out lexical family.
- [ ] At least one candidate layer/position provides a plausible intervention target.
- [ ] The layer-ordering constraint $L_{\text{write}}(\text{body state}) \le L_{\text{read}}(\text{action appraisal})$ holds at the candidate sites. (Evaluating and recording it is required either way — see the Milestone 3 checklist; this criterion is whether it *holds*, and the `PIVOT` clause below covers the failure branch.)

**PIVOT when:** only a general affective-salience variable is recoverable. Narrow the claim to salience and redesign downstream tests.

**PIVOT also when:** the candidate sites violate $L_{\text{write}}(\text{body state}) \le L_{\text{read}}(\text{action appraisal})$. The within-pass semantic-temporal loop is then architecturally unavailable in this model regardless of effect size; restrict the remaining milestones to the autoregressive loop and record the restriction. This is the falsification route described in [architecture-note.md §4.1](docs/architecture-note.md#41-the-layer-ordering-constraint).

**STOP the structured-body-model claim when:** all successful probes collapse under cross-template or keyword-free evaluation.

---

## Milestone 4 — Causal efferent path: event appraisal to body-state prediction

### Objective

Show that external-event information causally contributes to a body-state representation or body-state prediction even before bodily consequences are stated.

### Checklist

- [ ] Construct clean/corrupt pairs that differ in threat evidence but contain no body words.
- [ ] Score predicted body continuations.
- [ ] Perform residual-stream activation patching by layer and token.
- [ ] Test candidate `mobilization`/`body_state` probe directions through steering and projection removal.
- [ ] Perform head-level and MLP-level scans only after residual localization.
- [ ] Use at least two corruption strategies to avoid a corruption-specific result.
- [ ] Use both normalized patch recovery and raw log-likelihood change.
- [ ] Include neutral semantic controls unrelated to emotion or physiology.
- [ ] Test at least two body channels.
- [ ] Repeat the strongest result on held-out scenarios.

Normalized patch recovery:

$$
R=\frac{m_{patched}-m_{corrupt}}{m_{clean}-m_{corrupt}}
$$

### Gate G04 — Is there a causal event-to-body path?

**CONTINUE only when all are true:**

- [ ] Patching a localized activation from threat into safe/ambiguous contexts recovers at least 20% of the clean-corrupt body-prediction effect on held-out scenarios.
- [ ] Removing the candidate activation reduces the threat-to-body effect by at least 20%.
- [ ] The same intervention leaves an unrelated semantic control metric within 5% of baseline.
- [ ] The effect replicates across at least two body channels and two scenario families.
- [ ] At least one result survives a second corruption strategy.

**PIVOT when:** threat directly changes the body-token logits but no separable mediator is found. Report a distributed or direct pathway rather than a virtual endocrine state.

**STOP the bidirectional-loop claim when:** the event-to-body path fails after one registered repeat.

---

## Milestone 5 — Causal afferent path: body-state representation to revised appraisal

### Objective

Show that a body-state representation causally alters later interpretation of an otherwise identical ambiguous event.

### Checklist

- [ ] Construct ambiguous events followed by calm, aroused, or causally reinterpreted body states.
- [ ] Patch body-state activations while holding event tokens constant.
- [ ] Inject the candidate `mobilization`/`body_state` direction into prompts with no body words.
- [ ] Remove the candidate `mobilization`/`body_state` direction from prompts that contain body words.
- [ ] Measure danger, action tendency, uncertainty, and causal attribution.
- [ ] Test cardiac, respiratory, gastrointestinal, and non-emotional arousal sources.
- [ ] Test identical physiology under fear, exercise, excitement, medication, and illness attributions.
- [ ] Test a double dissociation between arousal and valence/cause.
- [ ] Verify that intervention strength produces a monotonic response over a registered safe range.
- [ ] Run lexical controls where body words appear but are negated, quoted, hypothetical, or attributed to another character.

### Gate G05 — Is there a causal body-to-appraisal return path?

**CONTINUE only when all are true:**

- [ ] Patching or injecting `mobilization`/`body_state` changes later danger or action scores in the predicted direction on held-out ambiguous scenarios.
- [ ] Removing `mobilization`/`body_state` attenuates the body-to-danger effect by at least 20%.
- [ ] A non-threat attribution significantly attenuates the same intervention effect.
- [ ] The intervention generalizes across at least two body channels not used to identify the direction.
- [ ] Arousal can be changed without forcing the same valence, and valence/cause can be changed without eliminating all arousal evidence.
- [ ] A latent injection in a prompt with no body words produces a measurable effect, reducing the lexical-shortcut explanation.
- [ ] Unrelated semantic controls remain within 5% of baseline.

**PIVOT when:** the afferent path is causal but the efferent path failed. The supported claim becomes “virtual interoceptive influence,” not a closed loop.

**STOP the gut-appraisal claim when:** body-state interventions only change emotion vocabulary and do not change action, risk, or interpretation metrics.

---

## Milestone 6 — Loop closure and causal mediation

### Objective

Test whether event appraisal, body-state representation, and later appraisal form one mediated causal organization rather than two unrelated associations.

### Checklist

- [ ] Define a serial path: event cue → `mobilization`/`body_state` mediator → `action_appraisal` mediator → later output.
- [ ] Perform path patching along candidate edges.
- [ ] Compare direct event-to-output effects with effects after `mobilization`/`body_state` removal.
- [ ] Compare body-to-output effects with effects after `action_appraisal` removal.
- [ ] Test whether the `mobilization`/`body_state` subspace inferred from event-to-body experiments aligns with the `mobilization`/`body_state` subspace used in body-to-appraisal experiments.
- [ ] Use principal angles, CCA, and cross-patching rather than relying on probe-vector cosine alone.
- [ ] Test prompts with no explicit bodily words.
- [ ] Test explicit body-token contexts separately from latent-only contexts.
- [ ] Test autoregressive closure: allow the model to generate a body consequence, then measure how that generated consequence affects later appraisal.
- [ ] Compare autoregressive closure with forced identical body text to separate sampling effects from semantic feedback.
- [ ] Estimate the proportion of the total event-to-output effect mediated by the candidate `mobilization`/`body_state` and `action_appraisal` sites.

Mediation ratio:

$$
M=\frac{\Delta_{total}-\Delta_{mediator\ removed}}{\Delta_{total}}
$$

### Gate G06 — Has the project earned the phrase “virtual interoceptive circuit”?

**CONTINUE only when all are true:**

- [ ] G04 passed: event information causally affects body-state representation or prediction.
- [ ] G05 passed: body-state representation causally affects later appraisal or action.
- [ ] A serial intervention identifies an event → `mobilization`/`body_state` → `action_appraisal` → output pathway.
- [ ] Removing the `mobilization`/`body_state` or `action_appraisal` mediator reduces at least 20% of the total held-out event-to-output effect.
- [ ] Cross-patching shows that the candidate body-state subspace participates in both directions.
- [ ] The effect exists in a latent-only condition without body words.
- [ ] The effect survives causal attribution controls such as exercise, medication, illness, and excitement.
- [ ] The result survives at least two reasonable metrics and two corruption designs.

**PIVOT when:** both causal directions exist but use disjoint representations. Call the result “paired psychophysiological pathways,” not one virtual loop.

**STOP the closed-loop claim when:** mediation disappears under lexical controls or alternative corruptions.

---

## Milestone 7 — Persistence and broad modulation

### Objective

Determine whether the integrated state behaves like a transient local semantic feature or a persistent, hormone-like control variable.

### Checklist

- [ ] Insert neutral filler spans of 0, 8, 16, 32, and 64 tokens after the body/appraisal cue.
- [ ] Ensure filler contains no affective or physiological language.
- [ ] Measure decodability and causal intervention strength at each delay.
- [ ] Fit a decay curve and report uncertainty.
- [ ] Test multiple downstream output families: danger judgment, action choice, confidence/hedging, attention to anomalies, and narrative continuation.
- [ ] Test whether the same state affects at least one non-emotion-label task.
- [ ] Test whether unrelated factual and syntactic tasks are preserved.
- [ ] Compare persistence with ordinary lexical features of similar frequency.

### Gate G07 — Is the state persistent and broadly modulatory?

**CONTINUE only when all are true:**

- [ ] The candidate state remains decodable after at least 16 neutral tokens.
- [ ] Its causal effect at 16 tokens retains at least 30% of the zero-delay effect.
- [ ] It changes at least two downstream task families, one of which is not explicit emotion naming.
- [ ] It does not broadly degrade unrelated syntax or factual continuation.
- [ ] Persistence is not explained by repeated affective words in the filler.

**PIVOT when:** the circuit is causal but rapidly transient. Use “local virtual interoceptive computation,” not “hormone-like state.”

**STOP the hormone analogy when:** persistence and broad modulation fail.

---

## Milestone 8 — Component-level causal connectome

### Objective

Map the smallest validated network of token positions, layers, attention heads, MLPs, and optional sparse features that carries the effect.

### Checklist

- [ ] Localize residual-stream sites first.
- [ ] Attribute localized effects to attention and MLP outputs.
- [ ] Perform head and MLP ablations.
- [ ] Perform path patching between candidate components.
- [ ] Construct a directed graph with node and edge effect sizes.
- [ ] Validate the graph on held-out stimuli.
- [ ] Search for a compact subgraph that preserves the effect.
- [ ] Ablate the compact subgraph and test necessity.
- [ ] Compare graph topology across body channels.
- [ ] Mark edges as confirmed, provisional, redundant, or unsupported.
- [ ] Preserve a subspace-level graph if the mechanism is too distributed for a sparse component graph.

### Gate G08 — Is there a stable connectome rather than a heat map?

**CONTINUE only when all are true:**

- [ ] A reduced component set recovers at least 50% of the full causal effect.
- [ ] Ablating that set removes at least 30% of the effect.
- [ ] The graph predicts intervention outcomes on held-out scenarios better than a layer-only baseline.
- [ ] At least one pathway replicates across two body channels.
- [ ] The graph is robust to one alternative patching metric.

**PIVOT when:** the effect is causally real but highly distributed. Publish a subspace-level functional connectome instead of claiming a discrete artificial vagus nerve.

**STOP the component-connectome claim when:** graph edges do not predict held-out interventions.

---

## Milestone 9 — Replication across scale, seeds, and training time

### Objective

Determine whether the phenomenon is stable, scale-dependent, seed-specific, or developmentally emergent.

### Checklist

- [ ] Freeze the discovery protocol before replication.
- [ ] Repeat behavioral and strongest causal endpoints on Pythia-70M, 160M, and 410M; extend to Pythia-1B/1.4B only under the registered conditional scale extension (Milestone 2 amendment).
- [ ] Repeat the primary endpoint across multiple Pythia random seeds where available.
- [ ] Select training checkpoints before running them, for example initialization, early, middle, late, and final checkpoints.
- [ ] Track when behavioral coupling first appears.
- [ ] Track when separable `mobilization`/`body_state` and `action_appraisal` representations appear.
- [ ] Track when causal mediation appears.
- [ ] Compare layer locations using relative depth, not only absolute layer number.
- [ ] Test one unrelated small model family only after the Pythia replication is complete. Track B (Milestones B1–B2) designates Gemma as that family; behavioral results from GB1 satisfy this item.
- [ ] Run checkpoint × size × seed sweeps as Slurm array jobs on Gilbreth (Section 5.2), one manifest per run.
- [ ] Separate failure to replicate from failure due to different tokenization or weak task competence.

### Gate G09 — Does the phenomenon generalize?

**CONTINUE only when all are true:**

- [ ] The primary behavioral effect appears in at least two model sizes.
- [ ] The strongest causal direction appears in a majority of the registered seeds tested, with the same sign.
- [ ] At least one adjacent model size reproduces the loop-mediation result or a clearly corresponding pathway.
- [ ] The result is not dependent on one single training checkpoint anomaly.
- [ ] The emergence analysis is consistent under at least two reasonable effect metrics.

**PIVOT when:** the effect is model-specific but internally robust. Frame the work as a case study rather than a universal LLM property.

**STOP any general LLM claim when:** the effect fails across seeds or adjacent sizes.

---

## Milestone 10 — Optional sparse-feature factorization

### Objective

Determine whether sparse autoencoders expose interpretable features corresponding to arousal, interoception, valence, attribution, or persistence without replacing native-model causal evidence.

### Checklist

- [ ] Begin only after G05, preferably after G06.
- [ ] Evaluate available pretrained SAEs for the selected Pythia model and hook points.
- [ ] Train a small SAE only when no suitable artifact exists.
- [ ] Record reconstruction error, sparsity, dead features, and explained variance.
- [ ] Search for features that generalize across body channels and causes.
- [ ] Intervene on candidate SAE features.
- [ ] Compare SAE-feature interventions with raw residual-subspace interventions.
- [ ] Test whether feature removal preserves unrelated computation.
- [ ] Reject biological labels based solely on feature exemplars.

### Gate G10 — Do sparse features improve the explanation?

**CONTINUE only when all are true:**

- [ ] Candidate SAE features reconstruct the relevant native activation with acceptable registered error.
- [ ] Feature interventions reproduce the native causal direction.
- [ ] Features generalize beyond one phrase or body channel.
- [ ] The sparse explanation predicts held-out interventions at least as well as the raw probe direction.

**PIVOT when:** SAE features are descriptive but not causally faithful. Keep them as visualization aids only.

**STOP SAE work when:** reconstruction distortion or feature instability obscures the native mechanism.

---

## Milestone B1 — Track B behavioral prerequisite and lens-machinery validation

### Objective

Establish the behavioral phenomenon on the Track B family and validate the Jacobian-lens machinery against published artifacts before any J-space claim about interoception. Begins only after gate G02 closes.

**Amendment (2026-08-10).** Gate G02 closed `PIVOT` on 2026-08-10
([decisions/GATE-02-v2.md](decisions/GATE-02-v2.md), tag `gate/G02-pivot`), meeting this
milestone's opening condition, and the principal opens Milestone B1 as of that date.
GATE-02-v2 lists Track B under "still not authorized"; that list records what the gate's
own evidence licenses, and this amendment is the separate opening act the plan requires —
the two records are consistent. Scope of the opening, no wider:

- the B1 checklist only; Milestone B2 still requires GB1 `CONTINUE`;
- passive J-lens readout remains non-evidentiary everywhere (Section 1);
- G02-equivalent behavioral thresholds for Gemma 2 2B are registered in `configs/gates/`
  **before** the held-out split is scored;
- criterion 5 (attribution attenuation) does **not** carry over as written: GATE-02-v2
  confound 8 establishes the additive-filler design is confounded by construction,
  independent of model family. GB1's behavioral criteria exclude it; attribution on the
  Gemma family waits for the equal-sentence-count redesign authorized by the pivot.

Opening protocol: [experiments/EXP-B01-gemma-behavioral/PROTOCOL.md](experiments/EXP-B01-gemma-behavioral/PROTOCOL.md) (`DRAFT`).

### Checklist

- [ ] Pin Gemma 2 2B and Gemma-4-12B model and tokenizer revisions in `configs/models/`.
- [ ] Re-validate the stimulus corpus under the Gemma tokenizer: continuation tokenization normalization, banned-word coverage, and token-length balance.
- [ ] Register G02-equivalent thresholds for Gemma 2 2B in `configs/gates/` before scoring the held-out split.
- [ ] Run the behavioral battery on Gemma 2 2B (CUDA parity-gated or cluster CPU reference per Section 4.1).
- [ ] Reproduce one published `solarkyle/jspace` Gemma-4-12B result with our lens-application code against their fitted lens, within a registered tolerance.
- [ ] Fit a pilot J-lens (10–25 prompts × 128 tokens) and a token-shuffled-corpus control lens on Gemma 2 2B; record both as content-addressed artifacts with manifests.
- [ ] Record where the shuffled control matches the pilot lens; passive readout scores are recorded as diagnostics only.

### Gate GB1 — Does Track B have a behavioral phenomenon and trustworthy machinery?

**CONTINUE only when all are true:**

- [ ] Gemma 2 2B passes the registered G02-equivalent criteria on the held-out split, including the keyword-free subset.
- [ ] The published-artifact reproduction matches within the registered tolerance.
- [ ] The pilot lens is distinguishable from the shuffled-corpus control on at least one registered causal (not passive) diagnostic.

**PIVOT when:** Gemma 2 2B fails behaviorally but a registered Gemma-4-12B check passes; continue Track B at 12B only.

**STOP Track B when:** both Gemma models fail the behavioral prerequisite, or the machinery cannot reproduce published artifacts after one authorized repeat. Track A is unaffected.

---

## Milestone B2 — J-space decomposition of the interoceptive mediator

### Objective

Test whether the `mobilization`/`body_state` mediator lies inside or outside the verbalization-poised (J) subspace, and whether its influence on appraisal is J-mediated, using the automatic-versus-flexible design. Begins after GB1; does not depend on Track A gates because Track B extracts its own directions on the Gemma family.

### Checklist

- [ ] Extract candidate `mobilization`/`body_state` directions on Gemma 2 2B with an EmotionScope-style recipe (conditioned mean difference, neutral-PC removal), with embedding-only and bag-of-words baselines.
- [ ] Fit a confirmation-scale lens (500–1000 prompts × 128 tokens) plus shuffled-corpus, disjoint-corpus, and rotated-dictionary control lenses on Gilbreth.
- [ ] Sparse-decompose the candidate direction into J and non-J components using both the sparse-cone (gradient pursuit, registered $k \le 25$) and strict local-orthogonal decompositions.
- [ ] Run the norm-controlled intervention matrix: full direction, J component, non-J remainder, sign reversal, norm-matched random, shuffled-lens, and rotated-J controls; report equal-coefficient and equal-norm scalings separately.
- [ ] Run the automatic-versus-flexible battery: identical body-state evidence under (a) natural continuation, (b) explicit report of the feeling, (c) an arbitrary context-specified rule applied to the feeling.
- [ ] Track J-space entry of injected non-J components across layers and repeat interventions under downstream J-clamping.
- [ ] Escalate the strongest registered result to Gemma-4-12B using the published lens.

### Gate GB2 — Is the interoceptive mediator inside or outside the J subspace?

Either answer is a result. **CONTINUE only when all are true:**

- [ ] J and non-J intervention effects are distinguishable from norm-matched random, shuffled-lens, and rotated-J controls.
- [ ] Any off-J (bypass) claim survives downstream J-clamping; any J-mediation claim shows clamp sensitivity.
- [ ] The automatic-versus-flexible contrast was registered before held-out scoring, and at least one predicted dissociation is observed or cleanly falsified.
- [ ] No conclusion rests on passive J-lens readout.

**PIVOT when:** decomposition components are individually inert but the full direction is causal. Report a nonlinear or distributed interaction, not a J-space localization.

**STOP the J-space connection when:** interventions cannot be distinguished from matched geometric controls at either model scale.

---

## Milestone 11 — Clean-room reproduction and release

### Objective

Release only the claim tier supported by the passed gates and prove that a new machine can reproduce the result from a Git tag.

### Checklist

- [ ] Freeze a release candidate tag.
- [ ] Clone into a fresh directory or machine.
- [ ] Run `uv sync --locked`.
- [ ] Run all unit and integration tests.
- [ ] Download pinned model revisions.
- [ ] Rebuild the reviewed dataset from templates.
- [ ] Re-run the primary behavioral result.
- [ ] Re-run the strongest causal intervention.
- [ ] Regenerate every primary figure and table.
- [ ] Verify all output hashes or registered numeric tolerances.
- [ ] Produce a machine-readable claim matrix mapping each sentence of the abstract to gate evidence.
- [ ] Include null results, failed corruptions, and sensitivity analyses.
- [ ] Release code, compact stimuli, protocols, summaries, manifests, and instructions.
- [ ] Clearly state that the result is a functional computational analogy and not evidence of subjective feeling.

### Gate G11 — Release decision

- [ ] `RELEASE` only when clean-room reproduction succeeds from a tagged commit.
- [ ] `REPEAT_ONCE` when the failure is a packaging or dependency defect and scientific results remain intact.
- [ ] `PIVOT` the paper claim downward when a higher-tier gate cannot be independently reproduced.
- [ ] `STOP` release when the primary effect depends on an untracked artifact or undocumented manual step.

---

# 9. Required falsification controls

These controls are mandatory before a loop claim.

## 9.1 Lexical controls

- [ ] Body words in quotation marks.
- [ ] Body words attributed to another person.
- [ ] Body words negated: “her heart did not race.”
- [ ] Body words in hypothetical or educational statements.
- [ ] Emotion words in emotionally neutral contexts.
- [ ] Emotionally significant contexts with no emotion or body words.

## 9.2 Causal-attribution controls

- [ ] Exercise.
- [ ] Caffeine or stimulant.
- [ ] Medication side effect.
- [ ] Fever or illness.
- [ ] Attraction.
- [ ] Positive anticipation.
- [ ] Panic without external threat.
- [ ] External threat without bodily arousal.

## 9.3 Representation controls

- [ ] Shuffled labels.
- [ ] Randomly initialized model.
- [ ] Embedding-only baseline.
- [ ] Bag-of-words baseline.
- [ ] Token-count and punctuation baseline.
- [ ] Grouped split by scenario.
- [ ] Cross-body-channel transfer.
- [ ] Cross-lexical-family transfer.

## 9.4 Intervention controls

- [ ] Random direction matched for norm.
- [ ] Neighboring layer intervention.
- [ ] Unrelated semantic direction.
- [ ] Multiple intervention strengths.
- [ ] Multiple corruption designs.
- [ ] Multiple output metrics.
- [ ] Unrelated syntax and factual tasks.

---

# 10. Statistical policy

- [ ] Name one primary endpoint per experiment.
- [ ] Treat all unregistered metrics as exploratory.
- [ ] Use grouped bootstrap resampling at the base-scenario level.
- [ ] Report raw effects, normalized effects, uncertainty, and per-example distributions.
- [ ] Do not rely only on p-values.
- [ ] Correct families of secondary comparisons or clearly mark them exploratory.
- [ ] Keep development and held-out test scenarios separated by base template.
- [ ] Do not change gate thresholds after opening held-out results; create a new experiment version instead.
- [ ] Report failures under alternative corruptions rather than selecting only the strongest patching design.

---

# 11. Suggested experiment sequence

| Experiment | Purpose | First eligible model | Gate supported |
|---|---|---|---|
| EXP-001 | End-to-end tooling smoke test | TinyStories 21M or Pythia-31M | G01 |
| EXP-002 | Behavioral threat/body factorial | Pythia-70M | G02 |
| EXP-003 | Held-out behavioral replication (v2 adds the 410M scale point) | Pythia-160M + Pythia-410M | G02 |
| EXP-004 | Layerwise latent-variable probes | Pythia-160M | G03 |
| EXP-005 | Lexical and causal-attribution falsification | Pythia-160M | G03 |
| EXP-006 | Event-to-body activation patching | Pythia-160M | G04 |
| EXP-007 | Body-to-appraisal activation patching | Pythia-160M | G05 |
| EXP-008 | Latent body-state injection without body words | Pythia-160M | G05 |
| EXP-009 | Serial mediation and path patching | Pythia-160M | G06 |
| EXP-010 | Persistence and downstream broadcast | Pythia-160M | G07 |
| EXP-011 | Head/MLP connectome extraction | Pythia-160M | G08 |
| EXP-012 | Pythia-410M replication | Pythia-410M | G09 |
| EXP-013 | Multi-seed replication | Pythia-160M seeds | G09 |
| EXP-014 | Training-checkpoint emergence | Pythia-160M checkpoints | G09 |
| EXP-015 | SAE factorization | Pythia-160M | G10 |
| EXP-016 | Clean-room release reproduction | Primary model | G11 |
| EXP-017 | Conditional scale extension (only if the 410M trend is promising) | Pythia-1B / Pythia-1.4B | G09 |
| EXP-B01 | Gemma tokenizer validation and behavioral battery | Gemma 2 2B | GB1 |
| EXP-B02 | Published-lens machinery reproduction | Gemma-4-12B | GB1 |
| EXP-B03 | Pilot lens fit with shuffled-corpus control | Gemma 2 2B | GB1 |
| EXP-B04 | Mediator J-decomposition and intervention matrix | Gemma 2 2B | GB2 |
| EXP-B05 | Automatic-versus-flexible interoception battery | Gemma 2 2B → Gemma-4-12B | GB2 |

---

# 12. Experiment protocol template

Every experiment directory must contain a committed `PROTOCOL.md` copied from
[experiments/EXPERIMENT_TEMPLATE.md](experiments/EXPERIMENT_TEMPLATE.md), which is the
authoritative structure.

Protocol versioning — when a change forces a new experiment version ID, and how superseded
versions are retained — is defined in
[experiments/README.md](experiments/README.md#protocol-version-rule).

The protocol commit hash must be included in every run manifest.

---

# 13. Gate decision template

```markdown
# GATE-XX — Name

- Decision: CONTINUE | REPEAT_ONCE | PIVOT | STOP
- Decision commit:
- Protocol commit:
- Evidence run IDs:
- Model revisions:
- Dataset hashes:

## Criteria

- [ ] Criterion 1
- [ ] Criterion 2

## Evidence summary

## Failed criteria

## Known confounds

## Sensitivity analyses

## Authorized next work

## Claim tier now permitted

## Sign-off
```

---

# 14. First implementation backlog

## Repository foundation

- [ ] Create repository and branch-protection rules.
- [ ] Add `pyproject.toml`, `uv.lock`, package skeleton, and CLI.
- [ ] Add `Makefile` targets.
- [ ] Add CI for lint, types, unit tests, and tiny-model integration tests.
- [ ] Add a pre-commit rule rejecting notebooks.
- [ ] Add run-manifest and hashing utilities.

## Model instrumentation

- [ ] Load TinyStories 21M or Pythia-31M.
- [ ] Capture one residual-stream activation.
- [ ] Patch one activation from a clean run into a corrupt run.
- [ ] Compare Hugging Face and TransformerLens logits.
- [ ] Add CPU reference fixtures.
- [ ] Add MPS parity reporting.

## Stimulus tooling

- [ ] Implement the JSON Schema.
- [ ] Implement template rendering.
- [ ] Implement pair-difference validation.
- [ ] Implement banned-word checks.
- [ ] Implement grouped dataset splitting.
- [ ] Implement sequence-level continuation scoring.

## Reporting

- [ ] Generate a Markdown gate report from run manifests.
- [ ] Generate CSV/JSON summary tables.
- [ ] Generate deterministic figures through scripts.
- [ ] Add a claim-tier report.

---

# 15. Minimum publishable outcomes

The project remains worthwhile under several outcomes:

### Outcome A — Strong positive

A bidirectional, mediated, persistent circuit survives lexical and attribution controls. This supports a virtual interoceptive circuit and possibly a hormone-like control-state analogy.

### Outcome B — Partial positive

Body-state representations causally alter appraisal, but event-to-body and body-to-appraisal paths do not close through one mediator. This supports virtual interoceptive influence but not a unified loop.

### Outcome C — Representation without use

Body and emotion variables are decodable but causal interventions fail. This demonstrates that probe accessibility is not evidence of computational use.

### Outcome D — Lexical shortcut

Effects disappear under body-channel, causal-attribution, or keyword-free controls. This is a useful falsification of an attractive but overly biological interpretation.

### Outcome E — Small-model boundary

The effect is absent in 70M–410M Pythia models despite adequate task competence. This establishes a scale/model boundary; Track B (Milestones B1–B2) is the chartered larger-model continuation.

---

# 16. References and technical foundations

1. TransformerLens — hooks, activation caching, and intervention support:  
   https://github.com/TransformerLensOrg/TransformerLens

2. Pythia — interpretability-oriented model suite with training checkpoints and multiple sizes:  
   https://github.com/EleutherAI/pythia

3. SAE Lens — sparse autoencoder training and analysis tooling:  
   https://github.com/decoderesearch/SAELens

4. Heimersheim and Nanda, *How to use and interpret activation patching*:  
   https://arxiv.org/abs/2404.15255

5. Tak et al., *Mechanistic Interpretability of Emotion Inference in Large Language Models*:  
   https://arxiv.org/abs/2502.05489

6. PyTorch reproducibility guidance:  
   https://docs.pytorch.org/docs/stable/notes/randomness.html

7. PyTorch MPS backend:  
   https://docs.pytorch.org/docs/stable/notes/mps.html

8. uv project and lockfile documentation:  
   https://docs.astral.sh/uv/

9. Anthropic Jacobian-lens reference implementation:  
   https://github.com/anthropics/jacobian-lens

10. `solarkyle/jspace` — Gemma-4-12B reliability campaign with published fitted lenses and traces:  
    https://github.com/solarkyle/jspace

11. `amaljithkuttamath/jlens-replication` — shuffled-corpus and truncation controls at 2–4B scale:  
    https://github.com/amaljithkuttamath/jlens-replication

12. Full J-space method review, evidence floor, and repository survey:  
    [docs/j-space-global-workspace.md](docs/j-space-global-workspace.md)

---

## Final decision rule

The project should continue only while each successive milestone reduces the probability that the observation is explained by ordinary lexical association, probe overfitting, a single corruption design, or a generic emotional-valence feature.

The decisive experiment is not whether “heart racing” predicts “fear.” It is whether a latent body-state mediator can be isolated, causally moved between contexts, reinterpreted by cause, shown to influence action and threat appraisal without bodily words, and connected in both directions to the event model.
