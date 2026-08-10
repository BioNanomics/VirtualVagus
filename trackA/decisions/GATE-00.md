# GATE-00 — Is there a distinct, testable research contribution?

- **Decision:** _PENDING SIGN-OFF_ — proposed `CONTINUE`
- **Decision commit:** recorded by the `gate/G00-<decision>` tag applied to the commit that
  sets the decision line above
- **Protocol commit:** n/a — no experiment protocol is executed at this gate
- **Evidence run IDs:** n/a — this is a charter and novelty gate, not an empirical one
- **Model revisions:** n/a
- **Dataset hashes:** n/a

Gate definition: Section 8, Milestone 0 of [RESEARCH_PLAN.md](../RESEARCH_PLAN.md).
Decision-state semantics: Section 4.2 of the same file.

---

## Criteria

- [x] **C1 — The target claim is narrower than "LLMs represent emotion."**
- [x] **C2 — No located paper has already demonstrated the full event → body-state →
      interoceptive update → revised appraisal loop in a text-only autoregressive model.**
- [x] **C3 — At least one experiment can falsify the loop hypothesis rather than merely fail
      to find it.**
- [ ] **C4 — The team agrees that a null or partial result is publishable and useful.**
      _Requires human sign-off. Not assertable from documents._

---

## Evidence summary

### C1 — Claim narrowness

The target claim is stated in Section 6 of [../../docs/literature-matrix.md](../../docs/literature-matrix.md):
**body state as an independently manipulable factor, and its bidirectional mediation** —
not emotion representation. The broad claim is explicitly conceded to prior work (L01–L04).

Narrowing is enforced structurally, not rhetorically:

- The variables T, A, I, C, V, G are separately defined with separate falsification conditions
  in [../../docs/glossary.md](../../docs/glossary.md).
- [../../docs/claim-boundaries.md](../../docs/claim-boundaries.md) fixes a per-tier permitted verb,
  so a Tier 2 result cannot be written up in Tier 3 language.
- The primary endpoint is a *paired difference* under matched conditions
  ($\Delta_{body\rightarrow danger}$), not a classification score.

### C2 — Novelty boundary

Five arXiv queries were run on 2026-08-02; the protocol, hit counts, and coverage limits are
recorded in Section 1 of the literature matrix. Twenty-three works were tabulated: eighteen
affective and appraisal studies (L01–L18) spanning emotion localization, steering, appraisal,
and body/interoception, plus five patching-method references (M01–M05).

The decisive result is Q3: the intersection of `interoception` and `language model` on arXiv
is **three papers** (exhaustive), and none is a mechanistic interpretability study. Of those,
L17 treats interoception as a knowledge-benchmark dimension and L18 as a self-report item.

Section 3 tabulates per-study coverage of the body-state, bidirectionality, and persistence
axes. Section 6 records that **no located work** satisfies any of:

1. body state manipulated as a factor independent of event and emotion label;
2. the efferent leg (event → body-state prediction before bodily words);
3. bidirectional coupling through a shared or aligned mediator;
4. causal attribution as a moderator of a body → appraisal effect;
5. persistence measured as a decay curve across neutral tokens.

Section 4 of the matrix records the targeted search for independent manipulation of the four
factors and its null result, in five nearest-work rows covering six works (L17 and L18 share a
row), each annotated with the specific factor it lacks.

### C3 — Falsifiability

The plan contains falsification routes that produce a positive verdict against the hypothesis,
not merely an absence of evidence:

| Route | Where | What it falsifies |
|---|---|---|
| Layer-ordering constraint $L_{\text{write}}(A/I) \le L_{\text{read}}(G)$ | [../../docs/architecture-note.md](../../docs/architecture-note.md#41-the-layer-ordering-constraint) | The within-pass loop, on architectural grounds, independent of effect size |
| Keyword-free subset | Milestone 2, Gate G02 | Reduces the phenomenon to lexical association (Outcome D) |
| Cross-body-channel and cross-cause probe transfer | Milestone 3, Gate G03 | Body-state representation as a channel-specific word detector |
| Attribution manipulation (S4/S5 vs S2) | Milestone 2, Gate G02 | H1's C variable; a pure word-association model predicts no attenuation |
| Selectivity control matched in rank and norm | [../../docs/glossary.md](../../docs/glossary.md#selectivity-control), all causal milestones | Intervention effects attributable to perturbation magnitude rather than content |
| Latent injection without body words (EXP-008) | Milestone 5 | The distinction between a carried state and attention over a visible token |

Outcome D in Section 15 of the plan is a stated, publishable falsification of the biological
reading, and [claim-boundaries.md](../../docs/claim-boundaries.md#5-negative-and-partial-results)
fixes the report structure so it does not branch on the result.

### C4 — Null-result commitment

Not assertable from documents. The written commitment exists
([claim-boundaries.md §5](../../docs/claim-boundaries.md#5-negative-and-partial-results)), but
the criterion is about the people, not the file. It requires a name and a date below.

---

## Failed criteria

None. C4 is **unevaluated**, not failed. This gate cannot close as `CONTINUE` until C4 is
signed.

---

## Known confounds

Risks to this gate's own conclusion, not to the research hypothesis:

1. **Search coverage.** arXiv only; no ACL Anthology, PubMed, or psychology venues; no
   citation-graph expansion from L01/L03; English only. No query targeted affective salience
   as its own band, so the salience literature named by the Gate G03 `PIVOT` clause is not
   represented in the matrix. The novelty claim is therefore "no located work," not "no work."
2. **Abstract-level assessment.** Coverage judgements in Section 3 of the matrix were made
   from abstracts and metadata. A full-text pass on L01, L03, L05, L06, and L10 could
   reclassify a cell — most plausibly the persistence column for L05 and L06.
3. **Moving target.** L02–L07, L10–L12, L15, and L18 are all 2025 or 2026 work. The matrix
   names L03 as the closest prior on this project's model scale. The novelty boundary can be
   occupied while this project runs; Section 7 of the matrix requires re-opening this gate if
   it is.
4. **Construct risk.** A and I may prove empirically inseparable, collapsing the loop to a
   single body-state variable. This weakens the framing but not the gate: the glossary already
   requires reporting a fused variable if no experiment separates them.
5. **Motivated framing.** The novelty search was conducted by the same party that benefits
   from a novelty finding. Mitigation is the recorded, re-runnable query protocol.
6. **Unrecorded Q3 hit.** Q3 is the load-bearing exhaustive query and returned three papers,
   but only L17 and L18 are tabulated. The third hit is not identified anywhere in the matrix.
   It must be tabulated, or its exclusion recorded with a reason, before this gate closes. The
   C2 verdict does not turn on it — the matrix asserts of all three that none is a mechanistic
   interpretability study — but the audit trail is incomplete until it is named.

---

## Sensitivity analyses

Not applicable — no quantitative result is being gated. The nearest equivalent is confound 2:
the verdict is unchanged unless a full-text pass shows a located work manipulating body state
as a factor independent of both event and emotion label, which no abstract claims.

---

## Authorized next work

On `CONTINUE`, Milestone 1 only:

- reproducible CLI platform, typed config loader, run-manifest contract, clean-worktree gate;
- Hugging Face and TransformerLens adapters plus the logits reference test;
- determinism, CPU reference tests, MPS parity test;
- selective activation capture; tiny-model CI fixture; regression fixtures.

Explicitly **not** authorized before Gate G01 passes: any stimulus generation, probe training,
patching experiment, or claim about the models.

---

## Claim tier now permitted

**Tier 0.** No empirical work has been run. The project may state a hypothesis and a design.
It may not state any finding about any model.

Tier 0 is named here as a **ceiling**, not a licence. The claim ladder's own Tier 0 statement
— "no reliable phenomenon in the tested models" — is itself a finding whose minimum evidence
is a failed behavioral gate. No behavioral gate has run, so that statement is not permitted
either.

---

## Sign-off

| Role | Name | Date | Decision |
|---|---|---|---|
| Principal | | | |

C4 is confirmed by signing this table. Until then the gate is open and the decision line at
the top of this file stays `PENDING SIGN-OFF`.
