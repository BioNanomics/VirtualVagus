# Architecture note: why the loop must be temporal, not anatomical

**Status:** normative for this repository.
**Purpose:** Section 1.1 of [RESEARCH_PLAN.md](../trackA/RESEARCH_PLAN.md) asserts that the proposed
virtual interoceptive loop cannot be a literal recurrent wire. This note gives the
architectural reason, states the constraints that follow, and converts them into
falsifiable predictions that the experiments must respect.

Terminology follows [glossary.md](glossary.md).

---

## 1. The narrative charter implies a cycle. The architecture forbids one.

[README.md](../README.md) motivates the project with a cyclic diagram: event → appraisal →
hormone-like state → body change → sensation → revised appraisal → prediction → event.

A decoder-only transformer forward pass cannot contain that cycle. The computation is a
**directed acyclic graph**. Activations do not travel backward from a later layer to an
earlier layer, and there is no fixed-point iteration, no recurrent hidden state carried
across layers, and no mechanism by which a deep-layer conclusion revises a shallow-layer
computation that has already run.

If the project looked for a literal feedback wire, it would be looking for something the
architecture cannot express. The hypothesis would be unfalsifiable in the worst way: it would
be *false by construction* rather than false by evidence.

So the loop is reformulated. This is not a weakening. The biological loop is also unrolled in
time — a vagal afferent signal arrives *after* the efferent signal that provoked it. Temporal
unrolling is the correct analogy, not a concession.

---

## 2. The actual dependency structure

Computation happens on a grid indexed by `(layer, position)`. Two rules govern information
flow:

- **Residual stream (vertical).** Position $i$ at layer $L$ writes to position $i$ at layer
  $L+1$. Never to layer $L-1$.
- **Causal attention (horizontal, and only forward in position).** At layer $L$, position $j$
  may read layer-$L$ input from positions $i \le j$. Never from $i > j$.

Combining them: information at `(L, i)` can influence `(L', j)` **only if**

$$L' > L, \quad\text{or}\quad (L' = L \ \wedge\ j \ge i)$$

```mermaid
flowchart LR
    subgraph Reachable["reachable from BodyWrite"]
        LateShallow["(layer 10, pos 20)"]
        LateDeep["(layer 14, pos 20)"]
    end
    subgraph Unreachable["NOT reachable from BodyWrite"]
        EarlyDeep["(layer 4, pos 20)"]
        Backward["(layer 10, pos 3)"]
    end

    BodyWrite["BodyWrite · (layer 10, pos 5)"] --> LateShallow
    BodyWrite --> LateDeep
    BodyWrite -.->|architecturally impossible| EarlyDeep
    BodyWrite -.->|architecturally impossible| Backward

    classDef ok fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef no fill:#f5e6e6,stroke:#a54a4a,color:#411b1b
    class BodyWrite,LateShallow,LateDeep ok
    class EarlyDeep,Backward no
```

---

## 3. The three admissible realizations of "loop"

Section 1.1 of the research plan names the first two and requires one or both. §3.3 is this
note's addition: not a third way to realize the loop behaviorally, but the weight-level
condition that distinguishes a real shared mediator from two independent mappings that happen
to co-occur. It is what H3 asserts.

### 3.1 Semantic-temporal loop (within one forward pass)

An event is represented at early positions. A body-state representation is written at some
layer $L_{\text{body}}$ at the body-cue positions. Later positions read that representation at layers
$\ge L_{\text{body}}$ and produce a revised appraisal.

This is a real loop **in the model's world-simulation**, unrolled across positions. It is the
primary target of Milestones 3–6.

### 3.2 Autoregressive loop (across generation steps)

The model generates a body consequence. That token enters the context. The next forward pass
conditions on it. The loop closes through the sampled output.

This is trivially available to any language model and is therefore **weak evidence on its
own**. It is studied in this project only as a downstream consequence, never as the primary
claim, because it is fully explained by H0 (lexical shortcut).

### 3.3 Weight-level bidirectionality

The parameters implement both mappings — event → body state, and body state → appraisal — at
different `(layer, position)` sites, and the two mappings share or systematically align a
latent subspace. This is H3, and it is the only version of the hypothesis that would be
surprising.

---

## 4. Constraints the architecture places on the experiments

### 4.1 The layer-ordering constraint

For a within-pass loop to exist, the layer at which the body-state mediator is *written*
must not be deeper than the layer at which the revised appraisal is *read*:

$$L_{\text{write}}(\text{body state}) \le L_{\text{read}}(\text{action appraisal})$$

**Prediction.** If Milestone 3 localizes the `mobilization`/`body_state` mediator only at deep layers and `action_appraisal` only at shallower
layers, the semantic-temporal loop is architecturally impossible in that model, and the
project must either restrict itself to the autoregressive loop or record a `PIVOT`.

This is a genuine falsification route that does not depend on effect sizes.

### 4.2 The position-ordering constraint

The mediator must be written at a position at or before the appraisal readout position.
Patching experiments must therefore be indexed by `(layer, position)` pairs, and any patch
whose source position is after its target position is a coding error, not a null result.
Regression fixtures must assert this.

### 4.3 No revision of past positions

Under a KV cache, activations at earlier positions are fixed once computed. An afferent
signal cannot revise an appraisal that has already been emitted; it can only change *later*
appraisals.

**Consequence.** Every primary endpoint in this project is measured at a position strictly
after the body-state manipulation. "The model changed its mind about the earlier sentence"
is not a measurable claim here and must not appear in results text.

### 4.4 Mediation is a path in the grid, not a path between layers

Because information flows through `(layer, position)` pairs, serial mediation and path
patching in Milestone 6 must specify source and target as pairs. A mediation claim stated
only over layers is under-specified and is not gate-eligible.

---

## 5. What would distinguish the interesting hypothesis from the boring one

The boring result: bodily *words* in the context change later predictions. Attention over an
observable token explains this completely. It is Tier 1 on the claim ladder and requires no
latent body-state variable.

The interesting result: a latent body-state mediator can be **inserted, removed, or rerouted
when no bodily words are present**, and doing so moves threat appraisal and action tendency.
That requires the model to carry the state in the residual stream rather than to re-read it
from the surface.

This is why the keyword-free subset and the latent-injection experiment (EXP-008) carry more
evidential weight than any effect measured on stimuli containing body vocabulary, and why the
research plan's Section 4.1 ban on quantized models as primary causal evidence matters: the
claim rests on small, targeted subspace edits.

---

## 6. Summary of commitments

| Commitment | Enforced by |
|---|---|
| No claim of a within-forward-pass recurrent wire | This note; review of results text |
| Patches indexed by `(layer, position)` | Milestone 1 regression fixtures |
| Source position $\le$ target position | Milestone 1 assertion, not a null result |
| $L_{\text{write}}(\text{body state}) \le L_{\text{read}}(\text{action appraisal})$ checked before circuit claims | Gate G03 target selection |
| Endpoints measured strictly after the manipulation | Milestone 2 protocol |
| Autoregressive loop reported as weak evidence only | Claim ladder, Tier 1 |
