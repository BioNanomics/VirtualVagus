# Cautionary note: passive readout and the shuffled-lens withdrawal

**Status:** cautionary reference. The binding rules this episode produced live in
[trackB/RESEARCH_PLAN.md](../trackB/RESEARCH_PLAN.md) (Section 1 standing rules, gates GB1
and GB2) and are not restated here. This file exists so the *reason* behind those rules
survives after the people who remember it move on.

The full method review is [j-space-global-workspace.md](j-space-global-workspace.md);
this note extracts one episode from it because it is the single strongest argument for
this repository's control discipline.

---

## What happened

An independent replication of Anthropic's Jacobian-lens methodology
([anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)) was run on small
open-weight models — Qwen2.5-3B and Gemma-4-E2B
([amaljithkuttamath/jlens-replication](https://github.com/amaljithkuttamath/jlens-replication)).

1. The fitted lenses produced positive **passive readout** results: hidden intermediate
   concepts ranked highly (mean reciprocal rank) in the lens readout of the residual
   stream. The authors initially interpreted this as workspace evidence.
2. They then fitted a control lens on the **exact same Pile prompts with token positions
   randomly shuffled** — same tokens, no coherent context. A lens fit on nonsense cannot
   have learned contextual workspace structure.
3. **The shuffled lens matched or beat the real lens on all six passive
   intermediate-readout evaluations.**
4. The authors withdrew their earlier interpretation of the passive results as workspace
   evidence, recording the correction in
   [jlens-replication/RESULTS.md](https://github.com/amaljithkuttamath/jlens-replication/blob/main/RESULTS.md).

```mermaid
flowchart TD
    RealLens["Lens fit on coherent corpus"] --> PassiveScore["Passive readout: hidden concepts ranked highly"]
    PassiveScore --> TemptingClaim["Tempting claim: workspace structure detected"]
    ShuffledLens["Control lens fit on token-shuffled corpus"] --> SameScore["Equal or better passive score"]
    SameScore --> Withdrawn["Interpretation withdrawn: signal was generic geometry"]
    TemptingClaim -.->|blocked by the control| Withdrawn
    Withdrawn --> Rule["Standing rule: passive readout is never evidence without a fit-null"]

    classDef signal fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef control fill:#f7ece8,stroke:#a5654a,color:#41291b
    classDef outcome fill:#eef7e8,stroke:#5a8a4a,color:#1b411f
    class RealLens,PassiveScore,TemptingClaim signal
    class ShuffledLens,SameScore control
    class Withdrawn,Rule outcome
```

## Why the control is decisive

Whatever signal the real and shuffled lenses share cannot come from workspace content,
because the shuffled lens never saw coherent context. The shared signal is generic
geometry of the residual stream and unembedding — properties any lens-shaped object picks
up regardless of its fitting corpus. Therefore:

$$\text{high passive J-lens rank} \;\not\Rightarrow\; \text{workspace evidence}$$

## What was withdrawn, and what was not

- **Withdrawn:** the interpretation of passive readout scores as workspace evidence.
- **Not withdrawn:** the measurements themselves; the truncation result (detected
  intermediates vanish when the semantic referent is removed); Gemma's stronger causal
  effects. The episode does not disprove J-space in those models — it removes one class
  of evidence for it.
- **Scale matters:** a frontier-scale replication on DeepSeek-V4-Flash and GLM-5.2
  ([xiangchensong/jacobian-lens-open-frontier](https://github.com/xiangchensong/jacobian-lens-open-frontier))
  reported positive causal results, with its own partial non-replication (next-token
  agreement under J-ablation fell to ~0.51/0.50). The passive-readout failure is
  documented specifically at 2–4B — exactly where Track B's entry model sits.
- It was a self-correction in the authors' own repository, not a journal retraction. That
  is the practice this project aims to imitate, one step earlier: run the null **before**
  publishing the interpretation.

## Rules in this repository that descend from this episode

All in [trackB/RESEARCH_PLAN.md](../trackB/RESEARCH_PLAN.md):

- Passive J-lens readout is never gate-eligible evidence in either track
  (see `j_space` in [glossary.md](glossary.md)).
- GB1 requires a token-shuffled control lens beside every pilot lens, and the pilot must
  beat it on a registered **causal** diagnostic.
- GB2 adds disjoint-corpus and rotated-dictionary controls; no conclusion may rest on
  passive readout.
- Pythia lens fits are registered only as negative-control curiosities. Published lens
  anchors for validation come from
  [solarkyle/jspace](https://github.com/solarkyle/jspace) (Gemma-4-12B).

## The same pattern inside this repository

The S2F filler episode is this story at behavioral scale
([trackA/decisions/GATE-02-v2.md](../trackA/decisions/GATE-02-v2.md), confound 8). The
registered "contentless" clause was assumed neutral; the EXP-003-v2 calibration ran the
instrument where it should read nothing — seven candidate clauses on the train split —
and every one of them moved the danger score. The criterion was voided rather than
reinterpreted.

The transferable rule: **before believing an instrument, measure what it reads on data
where it should read nothing.** A passive signal without a fit-null is a claim about the
instrument, not the model.
