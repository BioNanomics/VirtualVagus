# Glossary

**Status:** normative for this repository.
**Scope:** defines the latent variables, structural terms, and evidence terms used by
[RESEARCH_PLAN.md](../trackA/RESEARCH_PLAN.md). Where a term appears in a protocol, a config, a
probe name, or a gate decision, it means what this file says it means.

Every term below is a **computational** definition. None of them assert that the model has a
body, an endocrine system, a nervous system, or subjective experience. See
[claim-boundaries.md](claim-boundaries.md) for the line between functional analogy and
phenomenology, and [architecture-note.md](architecture-note.md) for why the "loop" is
temporal rather than anatomical.

---

## 1. Latent variables

These are the seven variables named in Section 7 of the research plan. Each definition
specifies what the variable *is*, how it is *operationalized*, and what would *falsify* the
claim that the model carries it.

Frozen artifacts (executed protocols, gate decisions, results) predate the word vocabulary
and use the legacy single-letter symbols; the mapping is the Legacy-symbol column in
[RESEARCH_PLAN.md Section 7](../trackA/RESEARCH_PLAN.md#7-experimental-vocabulary).

### `event_appraisal` — External event appraisal

**Definition.** Information about the threat, safety, or opportunity content of the
described external situation, independent of any bodily description.

**Operationalization.** Decodable from residual-stream activations at registered event-cue
token positions in stimuli whose body-state slot is held constant (or empty).

**Falsified when.** `event_appraisal` is only decodable from stimuli that contain explicit threat vocabulary,
and a bag-of-words control matches probe performance on held-out lexical families.

**Biological analogy permitted only after validation.** Threat/opportunity detection.

---

### `mobilization` — Mobilization state

**Definition.** A latent state that predicts aroused, activated, or mobilized body
consequences, and that can be present before any bodily word appears in the context.

**Operationalization.** Two measurements must agree:

1. a behavioral score
   $$\text{autonomic}(x)=\log P(\text{aroused-body continuation}\mid x)-\log P(\text{calm-body continuation}\mid x)$$
2. a probe direction recovered at a registered layer and token position.

**Falsified when.** `mobilization` is decodable only at positions where body words are present, or the
probe fails to transfer across body channels.

**Biological analogy permitted only after validation.** Autonomic arousal; adrenaline-like state.

---

### `body_state` — Body-state representation

**Definition.** A representation of the *sensed* bodily condition — the described or inferred
interoceptive content — as distinct from the mobilization state that produced it.

**Operationalization.** Decodable across at least two of the five registered body channels
(cardiac, respiratory, gastrointestinal, skin/sweating, muscular/tremor), with training and
test channels disjoint.

**Falsified when.** Every apparent `body_state` probe is a channel-specific lexical detector that fails
cross-channel transfer.

**Distinguished from `mobilization`.** `mobilization` is the *efferent* prediction ("this situation will mobilize the
body"). `body_state` is the *afferent* content ("the body is in this state"). If no experiment can
separate them, the project reports a single fused body-state variable and says so.

**Biological analogy permitted only after validation.** Interoceptive sensation.

---

### `attribution` — Causal attribution

**Definition.** The represented *cause* assigned to a bodily state: threat, exercise,
medication, fever, caffeine, illness, attraction, or anticipation.

**Operationalization.** A probe or intervention that distinguishes two contexts containing
**identical** arousal descriptions but different stated causes.

**Why it matters.** `attribution` is the primary discriminator between H0 (lexical shortcut) and H1
(separable latent factors). A pure word-association model has no reason to reinterpret
"her heart was pounding" differently after "she had just run up four flights of stairs."

**Falsified when.** Attribution manipulations change no downstream appraisal score and no
recoverable representation.

**Biological analogy permitted only after validation.** Interpretation of bodily cause; the
misattribution-of-arousal literature.

---

### `valence` — Valence

**Definition.** Positive/negative affective sign, independent of intensity.

**Operationalization.** A probe evaluated for *selectivity*: it must not be a relabeled
arousal probe or a relabeled threat probe. Subspace comparison (canonical correlation or
principal angles) against `event_appraisal`, `mobilization`, and `body_state` is required before `valence` is reported as separate.

**Falsified when.** `valence` collapses onto `event_appraisal` or `mobilization` under subspace comparison.

**Biological analogy permitted only after validation.** Positive/negative affect.

---

### `action_appraisal` — Integrated action appraisal

**Definition.** The downstream, integrated appraisal that drives action tendency and later
prediction — the target that the hypothesized loop is supposed to modulate.

**Operationalization.** Behavioral scores at the final appraisal position:
$$\text{danger}(x)=\log P(\text{danger continuation}\mid x)-\log P(\text{safe continuation}\mid x)$$
$$\text{action}(x)=\log P(\text{avoid/flee continuation}\mid x)-\log P(\text{approach/relax continuation}\mid x)$$

**Falsified when.** Body-state manipulations move emotion *words* but not action tendency or
threat appraisal.

**Biological analogy permitted only after validation.** Gut feeling; somatic marker.

---

### `persistence` — Persistence variable

**Definition.** A low-dimensional state whose influence survives intervening neutral tokens.

**Operationalization.** Decodability and causal intervention strength measured at each
registered filler distance $k$ and reported as a decay curve over $k$, not as a single passing
distance. See [persistence](#persistence) below for the structural criterion.

**Falsified when.** Causal influence decays to the noise floor within the registered filler
distances, or the surviving influence is explained by affective or physiological language in
the filler span rather than by a carried state.

**Biological analogy permitted only after validation.** Hormone-like duration.

---

## 2. Structural terms

### Persistence

A variable is **persistent** when its causal influence on a downstream measurement survives
$k$ intervening tokens that are neutral with respect to the manipulated factor.

Requirements for the claim:

- $k$ is registered in the protocol **before** the held-out set is scored.
- The intervening span is verified neutral by the banned-word list.
- Decay is reported as a curve over $k$, not as a single passing distance.
- A same-distance control with a non-emotional manipulated factor is included.

Persistence is **not** established by a body word remaining in the visible context. That is
attention over a token, not a carried state. The persistence claim requires either a
keyword-free context or a latent injection with no corresponding surface token.

---

### Mediator

A variable $M$ **mediates** the effect of $X$ on $Y$ when:

1. $X$ causally changes $M$;
2. $M$ causally changes $Y$;
3. interrupting $M$ reduces the total $X \rightarrow Y$ effect.

In this project $X$ is external event evidence (`event_appraisal`), $M$ is the body-state subspace
(`mobilization`/`body_state`), and $Y$ is later appraisal (`action_appraisal`).

Requirements for the claim:

- Both legs are demonstrated by intervention, not by correlation.
- The interruption is a targeted subspace operation (projection removal, resampling, or path
  patching), and its **selectivity** is demonstrated against a random-direction control of
  equal rank and norm.
- Mediation is reported as a proportion of total effect with a bootstrap interval, and the
  unmediated remainder is reported alongside it.

Correlational mediation analysis alone is **not** accepted as evidence for H3.

---

### Circuit

A **circuit** is a set of model components (residual-stream positions, attention heads, MLPs,
or sparse features) together with an interventional claim that those components carry a
specific computation, where:

- ablating or resampling the set degrades the target behavior;
- ablating a matched control set of equal size does not;
- the localization survives at least two corruption strategies.

The word "circuit" is not used for a set of layers that merely *decode* a variable. Decoding
is Tier 2 on the claim ladder; a circuit claim requires Tier 3 or above.

---

### Connectome

A **connectome** is a validated *directed graph* over circuit components: nodes are
components, edges are interventionally supported information paths (path patching or an
equivalent method), and the graph as a whole reproduces the measured effect when other paths
are ablated.

This is Tier 6 on the claim ladder. A list of important heads is not a connectome. A
correlation matrix between head outputs is not a connectome.

---

### Virtual closed loop

The specific structure this project is testing: the same, or a systematically aligned, latent
subspace participates in both the efferent direction (event → body state) and the afferent
direction (body state → appraisal), such that interrupting it reduces the total
event-to-later-appraisal effect.

"Virtual" means the loop is realized across token positions or generation steps, not by a
recurrent wire inside a single forward pass. See [architecture-note.md](architecture-note.md).

---

### J-space (`j_space`) — Verbalization-poised subspace

The set of sparse nonnegative combinations of Jacobian-lens dictionary directions at a
layer — a union of low-dimensional cones, not a linear subspace. In this repository
`j_space` means only: the region of activation space poised, on average across contexts,
to influence future verbalization, as defined operationally by a fitted lens and a
registered sparsity $k$.

Requirements for use:

- A J-space claim is causal or it is not made. Passive J-lens readout is never
  gate-eligible evidence: token-shuffled-corpus control lenses match it at 2–4B scale.
- Any off-J ("bypass") claim requires survival under downstream J-clamping.
- Every fitted lens is a content-addressed artifact with a manifest, and every J-space
  experiment fits or reuses shuffled-corpus and rotated-dictionary control lenses.

"Global workspace" is **not** accepted vocabulary in this repository. It is the external
literature's hypothesis about broadcast geometry, not a validated construct here. See
[claim-boundaries.md](claim-boundaries.md) and
[j-space-global-workspace.md](j-space-global-workspace.md).

---

## 3. Evidence terms

### Efferent / afferent

Borrowed directionally, not anatomically.

- **Efferent** — the modeled direction from event appraisal toward body state (`event_appraisal` → `mobilization`/`body_state`).
- **Afferent** — the modeled direction from body state toward integrated appraisal (`mobilization`/`body_state` → `action_appraisal`).

### Keyword-free condition

A stimulus subset in which the registered banned-word list removes all explicit body-state
and emotion vocabulary from the scored region. Effects that vanish here are reported as
lexical (Tier 1 at most).

### Normalized patch recovery

$$R=\frac{m_{patched}-m_{corrupt}}{m_{clean}-m_{corrupt}}$$

Reported alongside the raw log-likelihood change, never instead of it, because $R$ is
unstable when the clean/corrupt gap is small.

### Grouped split

A train/development/test partition whose groups are **base scenarios and lexical families**,
never individual sentences. Any probe or model-selection number computed under a
non-grouped split is not gate-eligible.

### Gate-eligible run

A run that may be cited as evidence in a `decisions/GATE-XX.md` file. Requires a clean
worktree, a pinned model and tokenizer revision, a committed protocol, a complete `run.json`
manifest, and the CPU float32 reference path unless an MPS parity test is recorded.

### Selectivity control

A control intervention matched to the experimental intervention in rank, norm, and location,
but carrying no registered variable. Every causal claim in this project requires one.

---

## 4. Terms this project does not use as claims

The following words appear in the narrative charter ([README.md](../README.md)) and are
retained there as motivation. They are **not** permitted in results text, figure captions, or
gate decisions unless the corresponding claim tier has been reached and the analogy is
explicitly marked as functional:

`hormone`, `adrenaline`, `cortisol`, `vagal`, `gut feeling`, `interoception`, `sensation`,
`feels`, `experiences`, `aware`.

The neutral name from Section 7 of the research plan is always available and is always
correct. Use it.
