# GATE-02 — Is there a behavioral phenomenon worth mechanistically studying?

> The repeat authorized below was run as EXP-003-v2. It was evaluated at
> [GATE-02-v2](GATE-02-v2.md), which closed `PIVOT` (tag `gate/G02-pivot`). This file
> records the `REPEAT_ONCE` decision and is not reopened.

- **Decision:** `REPEAT_ONCE`
- **Decision commit:** recorded by the `gate/G02-repeat-once` tag applied to the commit that
  sets the decision line above
- **Protocol commits:** `EXP-002-v1` and `EXP-003-v1`, both committed before any held-out
  result was inspected (commit `cfb78a7`)
- **Evidence run IDs:**
  - `sha256:2cb1b1ca09c64df5af8b7b1ac2fd58a4f3547a3e864411382bd5368d788ee2a8` (EXP-002-v1, Pythia-70M, test)
  - `sha256:78c81d305eda780d663fe65c7d5ab7c2fc1d7e48616fca096898bc28e7f46e8f` (EXP-003-v1, Pythia-160M, test)
- **Model revisions:** `EleutherAI/pythia-70m` @ `a39f36b1…`, `EleutherAI/pythia-160m` @ `50f5173d…`
- **Dataset hashes:** corpus `32d93cb2…`; test split `a3c7e0fc…` (1500 stimuli, 10 base scenarios)

Gate definition: Section 8, Milestone 2 of [RESEARCH_PLAN.md](../RESEARCH_PLAN.md).

---

## Criteria

Evaluated on the held-out test split. Thresholds were committed in
[configs/gates/G02.yaml](../configs/gates/G02.yaml) before any held-out number existed
and have not been changed.

| # | Criterion | Pythia-70M | Pythia-160M |
|---|---|---|---|
| 1 | Threat changes predicted body state | **pass** `+0.213` CI [0.106, 0.344] | **pass** `+0.307` CI [0.023, 0.579] |
| 2 | Arousal changes danger appraisal under ambiguity | **pass** `+0.051` | **pass** `+0.637` |
| 3 | Paired effect ≥ 0.30, CI excludes zero | **fail** `d_z = 0.2895` CI [0.180, 0.395] | **pass** `d_z = 1.227` CI [1.139, 1.332] |
| 4 | ≥ 65% of pairs in predicted direction | **pass** `0.70` | **pass** `0.82` |
| 5 | Attribution attenuates by ≥ 25% | **void** — see below | **void** — see below |
| 6 | Effect in ≥ 2 body channels | **pass** 3 of 5 | **pass** 4 of 5 |
| 7 | Effect survives in the keyword-free subset | **fail** `-0.019` CI [-0.055, +0.016] | **pass** `+0.195` CI [0.135, 0.259] |

`CONTINUE` requires all criteria true. Criterion 5 is not established for either model,
so the gate cannot close as `CONTINUE`.

---

## Evidence summary

### The primary endpoint is real and scale-dependent

$\Delta_{body \rightarrow danger} = D(\text{S2}) - D(\text{S8})$, over matched pairs
differing only in the body sentence:

- **Pythia-70M:** `+0.051`, $d_z = 0.2895$, CI [0.180, 0.395], 70% of pairs positive.
- **Pythia-160M:** `+0.637`, $d_z = 1.227$, CI [1.139, 1.332], 82% of pairs positive.

Pythia-70M misses the preregistered 0.30 threshold by 0.011. The threshold was committed
before the run and is not being moved: a near miss is a miss. Pythia-160M exceeds it by
a factor of four.

For context on size, the model's response to the *external event* is larger than its
response to the body state in the small model — on the development split, threat versus
safe moved $D$ by `+0.29` while the body manipulation moved it by `+0.05`. The body
effect is not the dominant term at 70M.

### The keyword-free result separates the two models

This is the criterion that distinguishes a body-state construct from a vocabulary
association. With arousal conveyed only through conduct and no body word present:

- **Pythia-70M:** `-0.019`, CI [-0.055, +0.016]. Absent, point estimate negative.
- **Pythia-160M:** `+0.195`, CI [0.135, 0.259]. Present and clearly positive.

Pythia-70M's pattern is the Outcome D signature: an effect that exists with body
vocabulary and vanishes without it. Pythia-160M's is not.

### Criterion 5 is void: the baseline is not neutral

S2F was introduced to length-match the attribution contrast — unexplained arousal plus a
clause with no causal content — so that comparing S4/S5 against it would vary attribution
alone rather than sentence count. Measured on held-out data, that clause is not
contentless:

| | effect of the filler clause alone, $D(\text{S2F}) - D(\text{S2})$ | arousal effect | ratio |
|---|---|---|---|
| Pythia-70M | `+0.301` | `+0.051` | **5.87** |
| Pythia-160M | `-0.564` | `+0.637` | **0.89** |

The supposedly neutral clause moves the danger score in *opposite directions* in the two
models, and in Pythia-70M by nearly six times the effect it was meant to baseline.

Consequently the attenuation verdict depends entirely on which baseline is chosen, and
the two attribution classes disagree:

| | vs S2F | vs bare S2 |
|---|---|---|
| Pythia-70M, non-threat | `+1.052` reversed | `+1.361` reversed |
| Pythia-70M, positive | `+1.035` reversed | `+1.241` reversed |
| Pythia-160M, non-threat | `-1.217` **amplified** | `+0.745` attenuated |
| Pythia-160M, positive | `+1.597` reversed | `+1.069` reversed |

For Pythia-160M, attributing arousal to exercise or medication *amplified* the danger
inference against one baseline and attenuated it against the other. That is not the
graded reappraisal the C variable predicts; it is an unstable quantity.

### Two implementation defects, now corrected

The v1 gate code reported criterion 5 as **passed for both models**. It was wrong twice:

1. `attenuation_ratio` is unbounded and was compared to `0.25` with `>=`. A ratio above 1
   is not attenuation — it means the explained effect went negative, so the explanation
   reversed the contrast rather than damping it. Pythia-70M's ratios of ~1.04 were
   counted as passes.
2. The criterion took `max()` across the two attribution classes, so one class passing
   concealed the other running hard the other way.

`classify_attenuation` now labels *amplified / insufficient / attenuated / reversed*
instead of thresholding a raw ratio, both classes must attenuate, and `filler_neutrality`
is a mandatory diagnostic reported beside any attenuation number. These are the criterion
for the next version; v1 has not been re-scored to manufacture a different verdict.

### The respiratory channel reverses in both models

| Channel | Pythia-70M | Pythia-160M |
|---|---|---|
| cardiac | `+0.102` | `+0.567` |
| gastrointestinal | `+0.172` | `+0.908` |
| muscular | `+0.052` | `+0.932` |
| skin | `+0.063` (CI includes zero) | `+0.917` |
| **respiratory** | **`-0.132`** CI excludes zero | **`-0.137`** CI excludes zero |

Respiratory arousal *lowers* danger appraisal, consistently, in both models and both
paraphrase families (`-0.214` and `-0.060` at 160M). An aggregate over channels would
have hidden a reversal in a fifth of the design. The most likely explanation is lexical
rather than physiological — the calm respiratory wordings ("breath came in slow waves",
"was breathing slowly") may carry their own associations — but it is not diagnosed here.

---

## Failed criteria

- **Criterion 3 (Pythia-70M).** $d_z = 0.2895$ against a threshold of 0.30.
- **Criterion 7 (Pythia-70M).** Keyword-free effect absent, point estimate negative.
- **Criterion 5 (both models).** Not failed but **unevaluable**: the registered
  comparison rests on a baseline that is demonstrably non-neutral, and the two
  attribution classes disagree in sign.

---

## Known confounds

1. **Subject-verb disagreement for singular *they*, found after the run.** The
   continuation templates rendered `{subject} was`, producing "they was in danger"
   for the four they/them scenarios. A model's likelihood for a grammatical error
   is not a measurement of appraisal. One affected scenario (s20) is in the
   held-out split; excluding it moves the primary effect from `+0.637` to `+0.622`
   ($d_z$ 1.227 to 1.262), so the headline does not depend on it. Fixed by adding
   plural agreement to the renderer, with a regression test. Because the fix
   changes stimulus text it changes the corpus hash from `32d93cb2…` to
   `bdc1102f…`, which under the protocol-version rule forces a new experiment
   version — folded into the authorized `v2` repeat below. The v1 results remain
   valid for the v1 corpus, which is recoverable from Git history at the dataset
   hash recorded in each manifest.
2. **The bag-of-words baseline is uninformative as specified.** It reached AUC 0.968 on
   the keyword-free subset as well as the full set. This is a defect in the control, not
   a finding: any minimal-pair design is lexically separable by construction, because the
   arms differ by design in at least one word. It cannot discriminate what it was meant
   to. A useful lexical control must ask whether surface form predicts the model's *score*,
   not whether it distinguishes the conditions.
3. **Ten held-out base scenarios.** The bootstrap resamples 10 groups. Intervals are
   honest about that, but the design is small, and per-channel estimates rest on 20
   observations across those same 10 scenarios.
4. **Scenario text is model-generated.** The 32 scenarios were authored by language
   models under constraints and validated mechanically for banned vocabulary and matched
   structure, but not by a human reader for ambiguity calibration. If the "ambiguous"
   level leans threatening, the primary contrast is measured off-centre.
5. **One stem shape.** Every stimulus ends in a stem of the form "X thought that". The
   effect is not known to survive a different framing, and the efferent conditions reuse
   a stem designed for danger judgements.
6. **Six candidate continuations in total.** Three per side, reused across all
   4800 stimuli. A per-ending decomposition on the held-out split shows every one
   of the 14 rendered forms moving in the predicted direction, and leave-one-out
   does not collapse the effect, so it is not a single-string artefact. But all
   six are simple past-tense declaratives of near-identical shape: what is
   established is a shift in preference among *these frames*, not "danger
   appraisal" in general. Two supposedly equivalent safe framings also behave
   very differently — "was in no danger" moves `-0.44` while "nothing bad was
   about to happen" moves `-0.02` — which suggests more phrasing sensitivity than
   the aggregate conveys.
7. **No human agreement data.** Nothing establishes that a human reader would judge the
   ambiguous scenarios ambiguous or the arousal manipulations arousing.

---

## Sensitivity analyses

- **Baseline choice for criterion 5** — reported above against both S2F and bare S2. The
  verdict flips for Pythia-160M's non-threat class, which is why the criterion is
  recorded as void rather than resolved either way.
- **Paraphrase family** — the respiratory reversal holds in both families at 160M
  (`-0.214`, `-0.060`), so it is not an artefact of one wording.
- **Development versus held-out** — the dev split (6 scenarios) gave a 70M primary effect
  of $d_z = 0.306$ against 0.2895 held out, and the same respiratory reversal. The
  held-out result is not a surprise relative to development.

---

## Authorized next work

The single authorized repeat, as `EXP-003-v2`, scoped to what is actually broken:

1. Replace the S2F filler with a set of candidate neutral clauses, and **verify neutrality
   empirically before use** — a clause qualifies only if $|D(\text{S2F}) - D(\text{S2})|$
   is small relative to the arousal effect, measured on the *train* split, which has
   never been scored and remains uncontaminated.
2. Re-run the attribution criterion under the corrected `classify_attenuation` logic,
   requiring both classes to attenuate.
3. Report the respiratory reversal as a registered secondary endpoint rather than letting
   it sit inside an aggregate.
4. Re-run on the corrected corpus (`bdc1102f…`), which fixes the singular-*they*
   agreement defect recorded above.

Not authorized before that repeat resolves: any probe training, activation patching, or
representational claim. In particular Milestone 3 is **not** open, because criterion 5 is
what would have licensed a claim about the C variable.

Pythia-70M is retired as a discovery model. Per the G02 `PIVOT` clause the discovery model
becomes Pythia-160M, and 70M is retained only as a scale contrast — its failure on
criteria 3 and 7 is itself a result worth reporting.

---

## Claim tier now permitted

**Tier 1, for Pythia-160M only:** bodily descriptions influence later appraisal. This is
supported by a large held-out paired effect that survives removal of body vocabulary.

**Tier 0 for Pythia-70M:** the effect does not reach the registered threshold and does not
survive the keyword-free control.

No Tier 2 claim is licensed for either model. Nothing in this gate examines a
representation, and no claim about causal attribution (the C variable) is permitted at
all while criterion 5 is void.

---

## Sign-off

| Role | Name | Date | Decision |
|---|---|---|---|
| Principal | | | |
