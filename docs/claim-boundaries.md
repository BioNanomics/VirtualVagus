# Claim boundaries

**Status:** normative for this repository. Binding on every result, figure caption, commit
message, gate decision, abstract, README edit, talk, and press response.

The claim ladder itself is defined once, in Section 3 of
[RESEARCH_PLAN.md](../trackA/RESEARCH_PLAN.md#3-claim-ladder). This file does **not** restate it. It
defines the boundary the ladder sits inside, and the policy that makes the ladder binding.

---

## 1. The one sentence that governs everything

> This project can produce evidence about **computational organization**. It cannot produce
> evidence about **subjective experience**. No result at any tier changes this.

The project is named after a nerve and motivated by gut feelings. That framing is a research
heuristic, not a finding. Every analogy in [README.md](../README.md) is a hypothesis generator
and is stripped out at the point of reporting.

---

## 2. Functional analogy versus phenomenology

| | Functional analogy — in scope | Phenomenology — out of scope |
|---|---|---|
| **Question** | Does a latent state play a *causal role* structurally similar to a bodily signal? | Is there something it is like to be the model in that state? |
| **Evidence** | Probes, patching, steering, ablation, mediation, persistence curves | None available; the project has no instrument for it |
| **Falsifiable** | Yes — see the STOP conditions at each gate | Not by any experiment in this plan |
| **Example permitted claim** | "A latent direction at layers 6–9 causally increases threat-continuation likelihood and survives keyword removal." | "The model feels uneasy." |

The middle ground is the dangerous ground. These are the specific slips this project is most
likely to make:

1. **Analogy creep.** Calling the mediator "the adrenaline variable" in a config file, then
   in a plot label, then in an abstract. Naming is enforced by the neutral vocabulary in
   Section 7 of the research plan and in [glossary.md](glossary.md).
2. **Generation as evidence.** Treating the model's own emotional output as proof of an
   internal mechanism. Section 8's STOP condition for Gate G00 exists precisely for this.
3. **Probe accessibility as use.** Decodable does not mean used. This is Outcome C in Section
   15 of the plan and is a *result*, not a failure.
4. **Biology import.** Citing the vagus nerve literature to explain a transformer result. The
   biology motivated the design; it cannot supply evidence for the finding.
5. **Deficit-to-presence inversion.** "The effect is weak, which shows the mechanism is
   subtle." A weak effect is a weak effect.

---

## 3. The Kantian constraint

[README.md](../README.md) raises the point; here it becomes an operational rule.

The model does not receive events. It receives tokens. Any latent variable this project
recovers is the model's construction, mediated by our probes, our stimuli, and our choice of
basis. It is not the thing itself, and interpretability may never reach the thing itself.

**Rule.** A representational claim is reported as a claim about an *invariant*, and the
invariance class must be stated. The strongest available formulation is:

> "A direction that survives paraphrase, body channel, causal attribution, keyword removal,
> and two corruption strategies."

Not:

> "The model's representation of fear."

If the invariance class has not been tested, it is not claimed. This is why Milestone 3
requires cross-channel, cross-cause, and cross-lexical evaluation before any Tier 2 statement.

---

## 4. Claim-ladder reporting policy

The ladder in Section 3 of the research plan is the **project-wide reporting policy**, not a
summary. Specifically:

### 4.1 Where the tier must appear

- Every `decisions/GATE-XX.md` file ends with **Claim tier now permitted**.
- Every generated report in `results/reports/` states the current permitted tier in its first
  section.
- Every figure asserting a mechanism carries the tier in its caption.
- Any external communication (paper, preprint, talk, README edit, post) states the tier or
  uses only language permitted at that tier.

### 4.2 How the tier is set

- The permitted tier is the **highest tier whose minimum evidence is satisfied by passed
  gates**. It is not the highest tier the evidence gestures at.
- The tier can only be raised by a gate decision recorded in Git and tagged.
- The tier is lowered immediately, without a gate, if a criterion that supported it is later
  found to have failed. Lowering does not require a repeat authorization.
- A `PIVOT` decision resets the permitted tier to the highest tier supported by the surviving
  criteria, not to the tier held before the pivot.

### 4.3 Language enforcement

The current tier determines the permitted verb. Rewrites, not exceptions:

| Tier | Permitted verb about the mechanism | Forbidden at this tier |
|---|---|---|
| 0 | "was not detected in" | "is absent from" (a null is not an absence proof) |
| 1 | "influences" (about *text*) | "encodes", "represents" |
| 2 | "encodes", "is decodable from" | "uses", "causes", "drives" |
| 3 | "causally influences" | "mediates", "loop", "circuit" |
| 4 | "mediates", "bidirectional coupling" | "persistent", "hormone-like", "broadcast" |
| 5 | "persists across", "modulates multiple" | "connectome", "component-level graph" |
| 6 | "component-level circuit graph" | anything phenomenological, at every tier |

The banned-word list in Section 4 of [glossary.md](glossary.md) applies at all tiers unless
the analogy is explicitly marked as functional **and** the corresponding tier has been reached.

### 4.4 Preregistration coupling

Thresholds and primary endpoints are committed before held-out data is inspected (Section 4.1
of the plan). A tier claimed on a metric that was chosen after seeing held-out results is void
regardless of its value.

---

## 5. Negative and partial results

A null is a deliverable, not a failure. Outcomes A–E in Section 15 of the research plan are
all publishable, and the project's protocol is designed so that reaching Outcome D
(lexical shortcut) is *informative* — it falsifies an attractive and widely-suggested
biological reading of emotion effects in language models.

**Rule.** The write-up plan does not branch on the result. The same report structure, the same
gate records, and the same claim-tier statement are produced whether the loop is supported or
falsified. If a member of the project would only write up a positive result, that is a
conflict to disclose, not a scheduling preference.

---

## 6. Answers to predictable questions

Committed in advance so they are not improvised later.

> **"Does this mean the model has feelings?"**
> No. This project has no instrument capable of addressing that question, and no result here
> bears on it.

> **"Does the model have a virtual body?"**
> The tested claim is whether a latent variable behaves like a body-state mediator in a
> specific, measurable sense. The word "body" is shorthand for that measurement.

> **"Is this consciousness research?"**
> No. See Section 1.

> **"You found a fear circuit."**
> If Tier 3+ is reached: a set of components whose intervention changes threat-continuation
> likelihood under registered controls. The word "fear" describes the stimuli, not the state.

> **"Why use biological words at all?"**
> They generated the hypothesis and the factorial design. They are removed from the claims.
> That trade is explicit and is the subject of this document.

---

## 7. Review checklist

Applied before any gate decision is committed and before any external communication.

- [ ] Every mechanism claim carries an explicit tier.
- [ ] No claim exceeds the tier permitted by passed gates.
- [ ] No banned analogy term appears unmarked.
- [ ] Every representational claim names its tested invariance class.
- [ ] No generated emotional text is offered as mechanistic evidence.
- [ ] No absence of evidence is stated as evidence of absence.
- [ ] Every threshold cited was committed before held-out inspection.
- [ ] Nothing implies or invites a phenomenological reading.
