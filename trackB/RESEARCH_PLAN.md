# Track B — J-Space Connection

## Research plan

**Project:** The Spoon Project, Track B ([../README.md](../README.md) holds the narrative charter)
**Parent charter:** [../trackA/RESEARCH_PLAN.md](../trackA/RESEARCH_PLAN.md) — Track B inherits the project-wide governance defined there and restates none of it: the claim ladder (Section 3), the Git and reproducibility contract (Section 4), the experimental vocabulary (Section 7), the falsification-control families (Section 9), and the statistical policy (Section 10) all bind this track as written.
**Method review and evidence floor:** [../docs/j-space-global-workspace.md](../docs/j-space-global-workspace.md)
**Status:** Milestone B1 open — opened 2026-08-10 on gate G02 closing `PIVOT` (amendment below)
**Chartered:** 2026-08-10 ([issue #1](https://github.com/BioNanomics/VirtualVagus/issues/1)); moved to this folder in the two-track restructure of 2026-08-10
**Shared infrastructure:** `src/`, `tests/`, `data/`, `docs/`, and the root `configs/` machinery (CI fixture, parity tolerances) are shared with Track A at the repository root. This folder holds only Track B's plan, configs, experiments, decisions, and results.

---

## 1. Research question

Does the `mobilization`/`body_state` mediator ([glossary](../docs/glossary.md)) lie inside
or outside the verbalization-poised (J) subspace, and is its influence on appraisal
J-mediated? Run on the Gemma family, where fitted Jacobian-lens artifacts and validated
emotion-vector recipes provide external anchors.

Two standing rules, both registered before any Track B measurement:

- **Passive J-lens readout is never gate-eligible evidence** in either track (see
  `j_space` in [../docs/glossary.md](../docs/glossary.md)): token-shuffled-corpus control
  lenses match coherent-corpus lenses on passive readout at 2–4B scale, so passive scores
  are recorded as diagnostics only. The withdrawal that produced this rule is recorded in
  [../docs/cautionary-passive-readout.md](../docs/cautionary-passive-readout.md).
- **Either answer at GB2 is a result.** Inside-J, outside-J, and "the decomposition does
  not localize" are all reportable outcomes; the gate is not a search for a pass.

## 1.1 Background — how we got here, and what this track proposes

**How we got here.** Track A established the behavioral phenomenon this track builds on:
body-state evidence shifts danger appraisal on held-out stimuli, the effect grows
monotonically from Pythia-70M to 410M on five independent measures, and it survives the
keyword-free control at the two larger scales
([../trackA/decisions/GATE-02-v2.md](../trackA/decisions/GATE-02-v2.md)). Gate G02
nevertheless closed `PIVOT`, because the attribution criterion's additive-filler baseline
proved confounded by construction — adding any sentence dilutes the danger reading
regardless of content — which redirected Track A toward an equal-sentence-count redesign
and met this milestone's opening condition. In parallel, the J-space question was
chartered ([issue #1](https://github.com/BioNanomics/VirtualVagus/issues/1)) and a method
review was commissioned
([../docs/j-space-global-workspace.md](../docs/j-space-global-workspace.md)). That review
fixed the evidence floor before any measurement: the strongest available methodology is a
stack — readout, then geometric decomposition, then causal intervention, then path
localization — and passive J-lens readout alone is disqualified as evidence, because
token-shuffled control lenses matched coherent-corpus lenses on every passive evaluation
at 2–4B scale ([../docs/cautionary-passive-readout.md](../docs/cautionary-passive-readout.md)).

**What we propose.** Take the causal chain Track A established behaviorally — evidence of
a mobilized body changes what the model treats as dangerous — and ask *where* the
mediating representation lives relative to the model's verbalization-poised subspace.
Milestone B1 first re-establishes the behavioral phenomenon on the Gemma family and
validates our lens machinery against published artifacts; only then does Milestone B2
extract the mediator direction, sparse-decompose it into J and non-J components, and test
each component causally under norm-matched, shuffled-lens, and rotated-J controls, with
J-clamping to distinguish genuine bypass from write-back into J-space. An inside-J
finding, an outside-J finding, and a failure to localize are all reportable outcomes.

```mermaid
flowchart TD
    TrackA["Track A: body-state evidence shifts danger appraisal, scaling 70M to 410M"] --> Pivot["Gate G02 closes PIVOT: additive-filler attribution baseline confounded by construction"]
    Charter["Issue #1 charters the J-space question"] --> Review["Method review: readout, decomposition, causal intervention, path localization"]
    Withdrawal["Shuffled-corpus lens matches coherent lens on passive readout at 2-4B"] --> Floor["Standing rule: passive J-lens readout is never gate evidence"]
    Review --> Floor
    Pivot --> OpenB1["Milestone B1 opens, 2026-08-10"]
    Floor --> OpenB1
    OpenB1 --> GB1{"GB1: phenomenon and trustworthy machinery on Gemma?"}
    GB1 -->|CONTINUE| B2["Milestone B2: J-space decomposition of the mediator"]
    B2 --> GB2{"GB2: inside or outside J? Either answer is a result"}

    classDef history fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef rule fill:#f7ece8,stroke:#a5654a,color:#41291b
    classDef gate fill:#eef7e8,stroke:#5a8a4a,color:#1b411f
    class TrackA,Charter,Review,Withdrawal,Pivot history
    class Floor,OpenB1 rule
    class GB1,B2,GB2 gate
```

## 2. Model ladder

| Role | Model | Purpose |
|---|---|---|
| Track B behavioral + extraction | Gemma 2 2B | Smallest model with a validated emotion-vector recipe (EmotionScope); behavioral battery partially Mac-runnable |
| Track B lens anchor | Gemma-4-12B | Published fitted J-lenses and preregistered reliability campaign (`solarkyle/jspace`); validates our lens machinery; cluster-only |

No J-space study exists below ~2B parameters, and passive J-lens readouts are already
indistinguishable from shuffled-corpus controls at 2–4B
([../docs/j-space-global-workspace.md](../docs/j-space-global-workspace.md)). Track B
therefore does not run on the Pythia ladder; a Pythia lens fit may be registered only as a
negative-control curiosity, never as gate evidence. Track B revisions are pinned in
`configs/models/` under this folder as Milestone B1 proceeds.

Compute: Gemma 2 2B behavioral work follows the CPU-float32-reference rule locally or on
cluster CPU; all lens fitting and everything at 12B runs on Gilbreth (parent charter,
Sections 4.1 and 5.2).

---

## Milestone B1 — Track B behavioral prerequisite and lens-machinery validation

### Objective

Establish the behavioral phenomenon on the Track B family and validate the Jacobian-lens machinery against published artifacts before any J-space claim about interoception. Begins only after gate G02 closes.

**Amendment (2026-08-10).** Gate G02 closed `PIVOT` on 2026-08-10
([../trackA/decisions/GATE-02-v2.md](../trackA/decisions/GATE-02-v2.md), tag
`gate/G02-pivot`), meeting this milestone's opening condition, and the principal opens
Milestone B1 as of that date. GATE-02-v2 lists Track B under "still not authorized"; that
list records what the gate's own evidence licenses, and this amendment is the separate
opening act the plan requires — the two records are consistent. Scope of the opening, no
wider:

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
- [ ] Run the behavioral battery on Gemma 2 2B (CUDA parity-gated or cluster CPU reference per Section 4.1 of the parent charter).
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

## Experiment sequence

| Experiment | Purpose | First eligible model | Gate supported |
|---|---|---|---|
| EXP-B01 | Gemma tokenizer validation and behavioral battery | Gemma 2 2B | GB1 |
| EXP-B02 | Published-lens machinery reproduction | Gemma-4-12B | GB1 |
| EXP-B03 | Pilot lens fit with shuffled-corpus control | Gemma 2 2B | GB1 |
| EXP-B04 | Mediator J-decomposition and intervention matrix | Gemma 2 2B | GB2 |
| EXP-B05 | Automatic-versus-flexible interoception battery | Gemma 2 2B → Gemma-4-12B | GB2 |

Every experiment follows the protocol template and version rule shared with Track A:
[../trackA/experiments/EXPERIMENT_TEMPLATE.md](../trackA/experiments/EXPERIMENT_TEMPLATE.md)
and [../trackA/experiments/README.md](../trackA/experiments/README.md). Gate decisions are
recorded in `decisions/` under this folder and tagged `gate/GB1-...`, `gate/GB2-...`.
