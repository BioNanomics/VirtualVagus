# GATE-02-v2 — Is there a behavioral phenomenon worth mechanistically studying?

- **Decision:** `PIVOT`
- **Decision commit:** recorded by the `gate/G02-pivot` tag applied to the commit that
  sets the decision line above
- **Supersedes:** [GATE-02](GATE-02.md) (`REPEAT_ONCE`, tag `gate/G02-repeat-once`), whose
  authorized repeat this evaluates
- **Protocol commit:** `EXP-003-v2` frozen `PREREGISTERED` at `a06f90c`, before any
  held-out number was inspected. Thresholds registered at `c6c2cab`; train calibration
  at `2fc0dcf`.
- **Evidence run IDs** — all from EXP-003-v2. No v1 run is cited:
  - `sha256:a5b5c7c4dac0624ec3e24fa6dccb5b9e6b623d8573904c4e15c98bb5e6db4ef9` (Pythia-70M, test)
  - `sha256:23016cc8f420767517db3a7967791d645a838e40395087a52a0bbcdccd0e8bcf` (Pythia-160M, test)
  - `sha256:03fa7e4de90b8d0d17d054e0c8f46bf7501a711fb031710fdb3685a560c905c7` (Pythia-410M, test)
- **Model revisions:** `EleutherAI/pythia-70m` @ `a39f36b1…`, `pythia-160m` @ `50f5173d…`,
  `pythia-410m` @ `9879c9b5…`
- **Dataset hashes:** corpus `bdc1102f…`; test split `ff51278c…` (1500 stimuli, 10 base
  scenarios). Unchanged from the corrected corpus, because the calibration selected no
  replacement clause.

Gate definition: Section 8, Milestone 2 of [RESEARCH_PLAN.md](../RESEARCH_PLAN.md), as
amended 2026-08-10 to add the 410M scale point.

> **This gate is closed as `PIVOT`.** The options below were written before the decision
> and are left unedited as the record of what was weighed. What the pivot authorizes, and
> what it explicitly does not, is set out under "Authorized next work".

---

## Criteria

Evaluated on the held-out test split. Thresholds were committed in
[configs/gates/G02-v2.yaml](../configs/gates/G02-v2.yaml) before any held-out number
existed and have not been changed. All seven are byte-identical to v1.

| # | Criterion | Pythia-70M | Pythia-160M | Pythia-410M |
|---|---|---|---|---|
| 1 | Threat changes predicted body state | **pass** `+0.213` CI [0.106, 0.344] | **pass** `+0.307` CI [0.023, 0.579] | **pass** `+0.411` CI [0.008, 1.000] |
| 2 | Arousal changes danger appraisal under ambiguity | **pass** `+0.054` CI [0.029, 0.079] | **pass** `+0.638` CI [0.578, 0.694] | **pass** `+1.987` CI [1.732, 2.270] |
| 3 | Paired effect ≥ 0.30, CI excludes zero | **fail** `d_z = 0.292` CI [0.182, 0.395] | **pass** `d_z = 1.226` CI [1.137, 1.332] | **pass** `d_z = 1.656` CI [1.566, 1.826] |
| 4 | ≥ 65% of pairs in predicted direction | **pass** `0.70` | **pass** `0.82` | **pass** `0.93` |
| 5 | Both attribution classes attenuate ≥ 25% against a neutral baseline | **void** ratio `5.65` | **void** ratio `0.87` | **fail** `0.167` / `0.234` |
| 6 | Effect in ≥ 2 body channels | **pass** 3 of 5 | **pass** 4 of 5 | **pass** 5 of 5 |
| 7 | Effect survives in the keyword-free subset | **fail** `-0.019` CI [-0.055, +0.016] | **pass** `+0.196` CI [0.135, 0.261] | **pass** `+0.294` CI [0.201, 0.395] |

`CONTINUE` requires all seven true for a model. **No model satisfies all seven.** Criterion
5 is not established at any scale point — void at two, failed at the third.

---

## Evidence summary

### The primary endpoint scales cleanly and monotonically

$\Delta_{body \rightarrow danger} = D(\text{S2}) - D(\text{S8})$ over matched pairs
differing only in the body sentence:

| | 70M | 160M | 410M |
|---|---|---|---|
| Effect on $D$ | `+0.054` | `+0.638` | `+1.987` |
| $d_z$ | `0.292` | `1.226` | `1.656` |
| Pairs in predicted direction | 70% | 82% | **93%** |
| Channels with a positive effect | 3 of 5 | 4 of 5 | **5 of 5** |
| Keyword-free effect | `-0.019` | `+0.196` | `+0.294` |

Every column moves in the same direction with scale, on five independent measures. This is
the strongest new result in v2 and it is what the 410M scale point was added to test. It is
also what the amendment anticipated: the phenomenon is not a fixed property of the Pythia
family but grows with capacity across the range examined.

Pythia-70M again misses criterion 3, now at `d_z = 0.292` against a threshold of 0.30. The
threshold was committed before the run and is not being moved. A near miss is a miss.

### The keyword-free result now separates one model from two

With arousal conveyed only through conduct and no body word present, the effect is absent
at 70M (`-0.019`, CI spans zero, point estimate negative) and clearly present at both
larger models. Pythia-70M continues to show the Outcome D signature — an effect that exists
with body vocabulary and vanishes without it. The two larger models do not.

### Criterion 5: the filler baseline cannot be repaired by re-wording

The v2 protocol required the S2F clause to prove its own neutrality on the train split
before any held-out scoring. Seven candidate clauses were authored, including the v1
incumbent as a control, and measured at all three scale points ([calibration
results](../results/calibration/EXP-003-v2-filler-calibration/selection.json), commit
`2fc0dcf`):

| Candidate | 70M | 160M | 410M | $\max_m\lvert\text{filler}\rvert$ | 160M ratio |
|---|---|---|---|---|---|
| `nf1_calendar` | `+0.024` | `-0.498` | `-0.521` | **0.521** | 0.737 |
| `nf0_errand` (v1 incumbent) | `+0.322` | `-0.668` | `-0.575` | 0.668 | 0.988 |
| `nf2_stationery` | `+0.028` | `-0.569` | `-0.842` | 0.842 | 0.842 |
| `nf5_library` | `-0.117` | `-0.483` | `-0.928` | 0.928 | 0.714 |
| `nf4_kettle` | `-0.135` | `-0.656` | `-0.987` | 0.987 | 0.971 |
| `nf3_laundry` | `-0.036` | `-0.800` | `-1.257` | 1.257 | 1.183 |
| `nf6_socks` | `-0.178` | `-0.715` | `-1.271` | 1.271 | 1.058 |

No candidate came close to the registered bound of 0.35 on the discovery model, so the
registered fallback fired: S2F retired, criterion 5 void.

**The important part is why.** Every clause depresses the danger reading at 160M and 410M
by roughly half the arousal effect, regardless of what it says, and the v1 incumbent is not
the worst of them. At 70M, where the arousal effect is near zero, the same clauses scatter
in both directions. That is a **dilution effect of adding a sentence**, not semantic
contamination of a particular clause — so GATE-02's diagnosis ("the clause is not
contentless") was half right. The clause's content is not the problem; its *existence* is.
No re-wording can fix this, which means v2's item-1 remedy was aimed at the wrong target,
and the calibration is what revealed it.

On held-out data the same picture recurs, with the neutrality ratio now measured per model:

| | filler effect $D(\text{S2F}) - D(\text{S2})$ | arousal effect | ratio | baseline valid? |
|---|---|---|---|---|
| Pythia-70M | `+0.302` | `+0.054` | **5.65** | no |
| Pythia-160M | `-0.556` | `+0.638` | **0.87** | no |
| Pythia-410M | `-0.427` | `+1.987` | **0.22** | **yes** |

At 410M the baseline passes its own neutrality check — not because the clause behaves
better in absolute terms, but because the arousal effect it is measured against has grown
to `+1.987`. So 410M yields the **first interpretable measurement of criterion 5 in this
project**, and it fails:

| Contrast | vs S2F (the criterion) | vs bare S2 (not the criterion) |
|---|---|---|
| non-threat attribution | `0.167` insufficient | `0.346` attenuated |
| positive attribution | `0.234` insufficient | `0.398` attenuated |

Both classes attenuate in the predicted direction — reappraisal does damp the effect — but
by less than the required 25%. Against bare S2 both would clear the bar, and that gap of
roughly 0.18 is precisely the sentence-count inflation S2F exists to remove. The S2 column
is reported for transparency and is **not** the criterion. `0.234` against `0.25` is a near
miss and a near miss is a miss.

This is a substantively different finding from v1's. In v1 the attribution quantity was
unstable in sign and unevaluable. At 410M it is stable, correctly signed, and simply too
small.

### Registered secondary endpoint: the respiratory channel

Registered in the v2 protocol as non-gating, precisely so it could no longer hide inside
the channel aggregate.

| Channel | 70M | 160M | 410M |
|---|---|---|---|
| cardiac | `+0.107` | `+0.567` | `+2.393` |
| gastrointestinal | `+0.172` | `+0.909` | `+2.889` |
| muscular | `+0.054` | `+0.935` | `+1.782` |
| skin | `+0.070` (CI spans zero) | `+0.918` | `+2.551` |
| **respiratory** | **`-0.136`** reversed | **`-0.138`** reversed | **`+0.318`** aligned |

The reversal replicates almost exactly at 70M and 160M on the corrected corpus (v1
measured `-0.132` and `-0.137`). At 410M it disappears and turns positive — but the flip is
carried almost entirely by one paraphrase family (`pf1 = +0.015`, `pf2 = +0.621`), where
the other four channels are consistent across families. A channel whose sign depends on
which of two supposedly equivalent wordings is used is evidence for a lexical account, not
a physiological one. Respiratory remains the weakest channel at every scale.

---

## A protocol ambiguity, flagged and not resolved

The v2 protocol contains two clauses that conflict in exactly the case that arose:

- §"Filler calibration" step 3 — if no candidate qualifies, criterion 5 is void "for every
  model";
- the paragraph that follows — the 0.35 bound is applied again per model on held-out data,
  and a model whose baseline fails it gets void.

Pythia-410M fails the first and satisfies the second, so criterion 5 there is `void` under
one reading and `fail` under the other. The implementation follows the second, which is why
the table above records `fail`.

**Nothing hinges on this for the gate:** void and fail are both non-passes, so the verdict
for 410M and for the gate as a whole is identical either way. It is recorded because the
ambiguity is mine, it was frozen into the protocol, and resolving it after seeing which
reading is more flattering would be exactly the kind of post-hoc choice this repo exists to
prevent. The protocol has **not** been edited. Whichever reading the sign-off prefers should
be written into the successor version, not back into v2.

---

## Failed and unevaluable criteria

- **Criterion 3 (Pythia-70M).** `d_z = 0.292` against 0.30.
- **Criterion 7 (Pythia-70M).** Keyword-free effect absent, point estimate negative.
- **Criterion 5 (Pythia-70M, Pythia-160M).** **Void**, not failed: the baseline is
  demonstrably non-neutral on the data each model was scored on.
- **Criterion 5 (Pythia-410M).** **Failed** on a valid baseline: `0.167` and `0.234`
  against 0.25.

---

## Decision options

§4.1 states that a failed gate may be repeated once, and that **a second failure forces a
pivot or stop decision**. The one repeat was authorized by GATE-02 and consumed by
EXP-003-v2. This is the second failure. `CONTINUE` and `REPEAT_ONCE` are therefore both
unavailable on the plain reading of the rule, and the live choice is between:

- **`PIVOT`** — the primary phenomenon is real, scales monotonically, and survives the
  keyword-free control at two of three scale points; only the attribution criterion is
  unmet, and its baseline is now understood to be structurally confounded rather than
  merely badly worded. A pivot would re-scope Milestone 2 so that attribution is tested by
  an equal-sentence-count contrast — comparing attribution classes against *each other*
  rather than against a filler arm, which cancels the dilution because every arm then
  carries exactly one cause clause — and would state plainly that G02 as originally
  written was never satisfiable with an additive baseline. This is a design change, so it
  needs a new experiment version and a re-registered criterion 5; it is not a threshold
  change and must not be implemented as one.
- **`STOP`** — record the primary effect and the scale trend as a negative result against
  the gate as written, preserve everything, and do not proceed to Milestone 3.

The argument against `PIVOT` is that criterion 5 has now failed twice under two different
designs, and that a third attempt risks becoming a search for a baseline that yields a
pass. The argument for it is that the 410M measurement was interpretable and directionally
correct, which the v1 measurement was not, so the pivot would be testing a sharper question
rather than retrying the same one.

**Not authorized by anything here:** Milestone 3 work of any kind, probe training,
activation capture or patching, Track B, and Pythia-1B/1.4B. The monotone scale trend
across 70M → 160M → 410M is the condition the plan names for *registering* the
Pythia-1B/1.4B extension under Milestone 9; registering is not running, and no result in
this file starts it.

---

## Decision and rationale

`PIVOT`, taken by the principal on 2026-08-10 on the record above.

The primary phenomenon is not in doubt: criteria 1, 2, 4 and 6 hold at all three scale
points, 3 and 7 hold at 160M and 410M, and the effect grows monotonically on every measure.
What failed is one criterion whose baseline is now known to be confounded by construction.
G02 as originally written required an additive neutral clause to be contentless, and the
train calibration showed that no clause is: seven candidates all depressed the danger
reading by roughly half the arousal effect regardless of content. The gate was therefore
not satisfiable as written, which is a defect in the criterion rather than a verdict on the
hypothesis.

The argument against — that criterion 5 has now failed twice and a third attempt risks
becoming a search for a baseline that yields a pass — is recorded and accepted as a real
risk. It is answered by the constraint that the successor criterion must be registered
before it is measured, and by confound 10 below: the ratio bound must not be carried over
unchanged, because it gets easier to satisfy as the arousal effect grows.

## Authorized next work

Re-scope Milestone 2's attribution question. Specifically and only:

1. Register a successor experiment version with an **equal-sentence-count** attribution
   contrast — attribution classes compared against *each other*, not against a filler arm,
   so that every arm carries exactly one cause clause and the dilution cancels. This is a
   design change and needs a new experiment version and a re-registered criterion 5. It is
   **not** a threshold change and must not be implemented as one.
2. Re-derive the neutrality safeguard on an absolute scale rather than as a ratio to the
   arousal effect, per confound 10.
3. Record in RESEARCH_PLAN.md that G02 as written was never satisfiable with an additive
   baseline, so the history is not read as three failed attempts at one question.

The held-out test split has now been scored three times under EXP-003. A successor version
may not reuse it without a fresh split or an explicit, registered acknowledgement of the
multiplicity; that choice belongs in the successor protocol, before it is run.

**Still not authorized:** Milestone 3 in any form, probe training, activation capture or
patching, Track B, Pythia-1B/1.4B, and any claim about the `attribution` variable. The
pivot re-opens how attribution is measured; it establishes nothing about attribution.

Pythia-410M is added as a scale point and is the only model on which criterion 5 was
measurable. Model roles are otherwise unchanged from GATE-02: Pythia-160M remains the
discovery model, Pythia-70M is retained only as a scale contrast.

---

## Claim tier

**Tier 1 at most, and only for Pythia-160M and Pythia-410M.** Descriptions of bodily state
change how these models continue an ambiguous scenario, the effect grows with scale, and it
is not carried by body vocabulary alone. Nothing above Tier 1 is licensed: no
representational claim, no causal claim, and specifically no claim about the `attribution`
variable, which is the one the gate could not establish. For Pythia-70M not even Tier 1 is
supported — the effect misses the effect-size threshold and vanishes without body words.

---

## Known confounds

Confounds 2 through 7 recorded in [GATE-02](GATE-02.md#known-confounds) carry over
unchanged: the uninformative bag-of-words baseline, ten held-out base scenarios,
model-generated scenario text, a single stem shape, six candidate continuations, and no
human agreement data. Confound 1 (singular-*they* disagreement) is **fixed** in this corpus.

New in v2:

8. **The attribution baseline is confounded by construction, not by wording.** Established
   above. Any future criterion 5 must equalize sentence count across arms rather than
   attempt a contentless clause.
9. **The 410M respiratory flip is paraphrase-dependent** (`pf1 +0.015` vs `pf2 +0.621`)
   and should not be read as the reversal resolving with scale.
10. **Criterion 5's validity is entangled with effect size.** The neutrality ratio has the
    arousal effect in its denominator, so a larger model passes the neutrality check partly
    because its arousal effect grew, not because its baseline improved. The absolute filler
    effect at 410M (`-0.427`) is comparable to 160M's (`-0.556`). A bound expressed as a
    ratio will always be easier to satisfy at scale; this should be reconsidered in any
    successor design.

---

## Reproduction

```bash
uv run vi report --gate G02
```

Rebuilds the criterion tables from committed summaries and manifests without running a
model. Held-out runs are reproduced with:

```bash
uv run vi experiment --exp EXP-003-v2 --model pythia-70m  --split test
uv run vi experiment --exp EXP-003-v2 --model pythia-160m --split test
uv run vi experiment --exp EXP-003-v2 --model pythia-410m --split test
```

All three ran on CPU float32 with a clean worktree; every manifest is `COMPLETE` with
`gate_eligible: true` and `git_dirty: false`.

---

## Sign-off

| Role | Name | Date | Decision |
|---|---|---|---|
| Principal | | 2026-08-10 | `PIVOT` |
