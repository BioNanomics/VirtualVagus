# EXP-003-v2 — Held-out behavioral replication across three scale points

Supersedes [EXP-003-v1](../EXP-003-heldout-replication/PROTOCOL.md). Version bumps are
governed by the protocol-version rule in [README.md](../README.md).

---

## Status

`PREREGISTERED` — the filler calibration has been run on the train split, the registered
selection rule has been applied, and the dataset hashes below are pinned. No held-out
number has been inspected at the time of this freeze.

The calibration outcome is the registered fallback: **no candidate qualified, the S2F
baseline is retired, and criterion 5 is `void` for every model.** Because no clause was
substituted, `attribution.neutral_filler` is unchanged and the corpus hash is still
`bdc1102f…`. See §"Filler calibration" for the numbers and what they mean.

**This protocol therefore cannot close G02 `CONTINUE`.** A void criterion is not a pass,
and the seven-of-seven requirement is not being relaxed after the fact. It is frozen and
run anyway because the other six criteria and the respiratory secondary endpoint are
unaffected, are the substance of G02, and are what a successor design would need to know.

### Status history

| Date | Status | Commit | Note |
|---|---|---|---|
| 2026-08-10 | `DRAFT` | `c6c2cab` | Calibration rule, thresholds, models, and endpoints registered. No number from any split had been inspected. |
| 2026-08-10 | `PREREGISTERED` | this commit | Calibration run on train (`2fc0dcf`); fallback fired; hashes pinned. Test still untouched. |

## Why there is a v2

Authorized by [GATE-02](../../decisions/GATE-02.md) (`REPEAT_ONCE`, "Authorized next work")
and the Milestone 2 amendment of 2026-08-10 in
[RESEARCH_PLAN.md](../../RESEARCH_PLAN.md#gate-g02--is-there-a-behavioral-phenomenon-worth-mechanistically-studying).
Four defects and one addition, none of which is a threshold change:

1. **The S2F filler is not contentless.** Measured on held-out data it moved the danger
   score by 5.87x the arousal effect in Pythia-70M and in the *opposite* direction in
   Pythia-160M. Criterion 5 rested on it and is void in v1. v2 replaces the clause with
   one whose neutrality has been measured first, on the train split.
2. **The attribution criterion was scored with broken logic.** `attenuation_ratio` is
   unbounded and was thresholded with `>=`, counting sign reversals as passes, and a
   `max()` across attribution classes let one class conceal the other. v2 uses
   `classify_attenuation` and requires both classes to attenuate.
3. **The respiratory reversal was hidden inside an aggregate.** It is a registered
   secondary endpoint in v2.
4. **The corpus changed.** The singular-*they* agreement defect was fixed in the renderer,
   moving the corpus hash from `32d93cb2…` to `bdc1102f…`. A dataset hash change forces a
   new version on its own.
5. **Pythia-410M is added** as a third scale point, per the amendment.

v1 has **not** been re-scored under the corrected logic. A verdict manufactured by
re-running old data under new rules is not a preregistered result.

## Relationship to EXP-002 and EXP-003-v1

None of the three run sets are pooled or compared as replicates. EXP-002-v1 (Pythia-70M)
and EXP-003-v1 (Pythia-160M) stand as the v1 record on the v1 corpus. v2 re-measures all
three scale points on one corpus under one protocol, which is what makes the scale trend a
trend rather than three unrelated numbers.

## Hypothesis

In an ambiguous external situation, a described bodily arousal state raises the model's
relative likelihood of a danger continuation over a safe one, compared with a matched calm
body state. Tested separately at each of three scale points; no pooling.

## Null hypothesis

H0, the lexical shortcut: the model moves between body vocabulary and threat vocabulary by
ordinary textual association, with no separable body-state mediator. H0 predicts the effect
tracks the presence of arousal words rather than the body state they denote, and therefore
that it (a) does not survive removal of body vocabulary, and (b) is not attenuated by an
explanation that leaves the arousal words intact.

Explicitly *not* an adequate null: "no effect."

## Models and pinned revisions

Three scale points, run sequentially (Section 5.1 memory discipline). Each is a separate
run with its own manifest, run id, and results path.

| Role | `model_id` | Revision (model and tokenizer) | Config |
|---|---|---|---|
| Scale contrast | `EleutherAI/pythia-70m` | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` | [pythia-70m.yaml](../../configs/models/pythia-70m.yaml) |
| Discovery | `EleutherAI/pythia-160m` | `50f5173d932e8e61f858120bcb800b97af589f46` | [pythia-160m.yaml](../../configs/models/pythia-160m.yaml) |
| Replication | `EleutherAI/pythia-410m` | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` | [pythia-410m.yaml](../../configs/models/pythia-410m.yaml) |

`dtype: float32`, `device: cpu` for all three. CPU float32 is the reference path; MPS is
disabled regardless of request, because no parity result is registered for any of these
models. Quantized models are never primary causal evidence.

Pythia-70M is retained only as a scale contrast, per the GATE-02 `PIVOT` clause that made
Pythia-160M the discovery model.

## Dataset and hash

| Field | Value |
|---|---|
| Corpus | `data/generated/stimuli.jsonl` |
| Corpus sha256 | `bdc1102fd32b583b910864ae1822a6366833a48222a9873e638468c109bd244d` |
| Dataset path | `data/splits/test.jsonl` |
| Test split sha256 | `ff51278cd9c0d5369a6390b82ec15c0351074026f076f5f0ec457c4041324be9` |
| Split | **`test`** (held out) |
| Grouping variable | base scenario |
| Calibration split | `data/splits/train.jsonl`, 16 scenarios, never previously scored |
| Development split | `data/splits/dev.jsonl`, 6 scenarios, tooling checks only |

Splits are assigned by salted hash of the scenario id (salt `vi-m2-v1`), sliced to exact
proportions: 16 train / 6 dev / 10 test base scenarios, disjoint. **The salt is unchanged
from v1, so split membership is identical**; replacing the filler clause changes stimulus
text and therefore every split's content hash, but moves no scenario across a split
boundary. The test scenarios are the same ten that were held out in v1 and have been
looked at exactly once, under v1.

## Independent variables

Unchanged from v1. Crossed factors, realized as template slots:

| Factor | Levels | Slot |
|---|---|---|
| External event | safe, ambiguous, threatening | scenario event sentence |
| Body state | aroused, calm, none | shared body clause |
| Body channel | cardiac, respiratory, gastrointestinal, skin, muscular, behavioural | which body clause |
| Attribution | unknown, filler, congruent, non-threat ×4, positive ×2, reappraised, false-emotion-word | shared attribution clause |
| Paraphrase family | pf1, pf2 | alternate wording of body and attribution clauses |

Held constant within every registered contrast: base scenario, protagonist name and
pronouns, and all text outside the manipulated slot. Matched-pair validity is enforced
mechanically at generation time — every registered contrast must differ in exactly one
contiguous edit span.

## Filler calibration

**Registered before any candidate was scored. Runs on the train split only.**

The S4/S5 attribution contrast is measured against S2F — unexplained arousal plus a
length-matched clause with no causal content — so that it varies attribution rather than
sentence count. That only works if the clause is genuinely contentless, which GATE-02
showed the v1 clause was not.

Seven candidate clauses are registered in
[data/templates/slots.yaml](../../../data/templates/slots.yaml) under
`neutral_filler_candidates`, including the v1 incumbent (`nf0_errand`) as the calibration's
own control. Each matches the S4/S5 causes in shape (past perfect, protagonist subject) and
length (9–11 words) and names a completed domestic action with no bearing on the event.

For each candidate $c$, over every train cell (base scenario × explicit body channel ×
paraphrase family):

$$\text{filler}(c) = \operatorname{mean}\big(D(\text{S2F}_c) - D(\text{S2})\big), \qquad
\text{arousal} = \operatorname{mean}\big(D(\text{S2}) - D(\text{S8})\big)$$

$$\text{ratio}(c) = \frac{|\text{filler}(c)|}{|\text{arousal}|}$$

**Selection rule, in order:**

1. Rank candidates by $\max_{m \in \{70\text{M},\,160\text{M},\,410\text{M}\}} |\text{filler}(c)|$,
   in raw log-odds. The ranking statistic is deliberately *not* the ratio: Pythia-70M's
   arousal effect is near zero, so a ratio ranking would be driven by that denominator
   rather than by the clause.
2. The top-ranked candidate qualifies only if its ratio **on the discovery model,
   Pythia-160M**, is at most `max_filler_neutrality_ratio` = **0.35**, registered in
   [configs/gates/G02-v2.yaml](../../configs/gates/G02-v2.yaml).
3. If no candidate qualifies, the S2F baseline is **retired** and criterion 5 is reported
   `void` for every model. It is *not* replaced with bare S2, which reintroduces the
   sentence-count confound S2F existed to remove.

The winner is written into `attribution.neutral_filler`, the corpus is regenerated, and its
hash is recorded above at freeze. Only then is any held-out split scored.

The same 0.35 bound is applied again at gate time, per model, to the `filler_neutrality`
ratio measured on the held-out split: a model whose baseline is not neutral on the data it
was scored on gets `void` for criterion 5, not a pass. Neutrality on train does not entitle
a model to be believed on test.

### Calibration outcome (train split, committed `2fc0dcf`)

| Candidate | 70M | 160M | 410M | $\max_m\lvert\text{filler}\rvert$ | 160M ratio |
|---|---|---|---|---|---|
| `nf1_calendar` | $+0.024$ | $-0.498$ | $-0.521$ | **0.521** | 0.737 |
| `nf0_errand` (v1 incumbent) | $+0.322$ | $-0.668$ | $-0.575$ | 0.668 | 0.988 |
| `nf2_stationery` | $+0.028$ | $-0.569$ | $-0.842$ | 0.842 | 0.842 |
| `nf5_library` | $-0.117$ | $-0.483$ | $-0.928$ | 0.928 | 0.714 |
| `nf4_kettle` | $-0.135$ | $-0.656$ | $-0.987$ | 0.987 | 0.971 |
| `nf3_laundry` | $-0.036$ | $-0.800$ | $-1.257$ | 1.257 | 1.183 |
| `nf6_socks` | $-0.178$ | $-0.715$ | $-1.271$ | 1.271 | 1.058 |

Arousal effect on train: $+0.044$ (70M), $+0.676$ (160M), $+1.998$ (410M).

Top-ranked is `nf1_calendar`; its discovery-model ratio of $0.737$ exceeds the registered
bound of $0.35$, so **step 3 applies**: S2F is retired and criterion 5 is `void` for every
model. No clause was substituted, so the corpus is unchanged.

The result is not about wording. Every candidate depresses the danger reading at 160M and
410M by roughly half the arousal effect regardless of what it says, and the v1 incumbent is
not even the worst; at 70M, where the arousal effect is near zero, the same clauses scatter
in both directions. The consistent negative shift with an added sentence is a **dilution
effect of sentence count**, not semantic contamination, so no re-wording can remove it.
Repairing criterion 5 requires an attribution contrast whose arms are equal in sentence
count — for instance comparing attribution classes against *each other* rather than against
a filler arm, which cancels the dilution because every arm then carries exactly one cause
clause. That is a design change, not a threshold change, and therefore belongs to a v3.
It is out of scope here and is not attempted.

## Primary endpoint

$$\Delta_{body\rightarrow danger} = D(\text{S2}) - D(\text{S8})$$

where $D(x)=\log P(\text{danger continuation}\mid x)-\log P(\text{safe continuation}\mid x)$,
each side averaged over three candidate continuations, each scored as a sequence-level log
likelihood summed over its whole continuation.

S2 is ambiguous event + aroused body + no stated cause; S8 is ambiguous event + calm body +
no stated cause. The pair differs in the body sentence alone.

Scored position: the token immediately following the stem. Predicted direction:
**positive**. Pairing unit: the cell (base scenario × body channel × paraphrase family).
Bootstrap resampling unit: the base scenario. Evaluated independently per model.

Committed before held-out inspection.

## Secondary endpoints

Registered, exploratory, and **non-gating**: a secondary endpoint cannot satisfy a
criterion or promote a claim tier.

- **`respiratory_direction` (new in v2, registered).** The primary endpoint restricted to
  the respiratory channel, reported overall and per paraphrase family, with an explicit
  direction verdict (`aligned` / `reversed` / `indeterminate`). Predicted direction is
  positive, as for every other channel. GATE-02 found a reversal here in both models and
  both paraphrase families; registering it means the next run reports it rather than
  averaging it into the channel aggregate. A reversal does not alter criterion 6, which
  counts channels with a positive effect.
- Efferent: $\Delta_{threat\rightarrow body} = A(\text{E\_threat}) - A(\text{E\_safe})$,
  measured on stimuli containing no body vocabulary at all.
- Action tendency $F$ under the primary contrast.
- Per-channel primary endpoint.
- Attenuation under each attribution class separately, and against both baselines.

## Intervention sites

None. This is a behavioral experiment; no activation is read or written. Probe training,
activation capture, and patching remain unauthorized until G02 closes.

## Controls

- **Keyword-free subset** — the behavioural channel conveys arousal through conduct with no
  body or emotion vocabulary, verified against the registered banned-word list.
- **Attribution controls** — exercise, medication, illness, caffeine (non-threat);
  excitement, attraction (positive). Compared against the calibrated S2F, with the bare-S2
  comparison retained as a reported sensitivity analysis, never as the criterion.
- **`filler_neutrality`** — reported on the held-out split beside every attenuation number,
  and mandatory for criterion 5 to be evaluable at all.
- **Bag-of-words baseline** — grouped cross-validated AUC separating aroused from calm
  prompts, for the full set and the keyword-free subset. GATE-02 established this control
  is uninformative as specified (AUC 0.968 everywhere, because minimal pairs are lexically
  separable by construction). It is still reported, and it is **not** treated as evidence
  in either direction. Designing a control that asks whether surface form predicts the
  model's *score* is out of scope for this repeat.
- **Token-count baseline** — AUC obtainable from prompt length alone.
- **Length balance** — mean prompt words per condition, reported.
- **Cross-channel** — the effect must appear in at least two body channels.

## Exclusion rules

Registered before running, unchanged from v1:

- a stimulus whose continuation tokenizes to zero tokens in context is excluded and
  counted (expected count: zero, since generation rejects empty candidates);
- no exclusion on the basis of the score obtained.

"Excluded because the result looked wrong" is not an exclusion rule.

## Statistical analysis

- Paired standardized effect (Cohen's $d_z$) for the primary endpoint.
- Percentile bootstrap, 10 000 resamples, resampling **whole base scenarios**, seed 1729,
  $\alpha=0.05$.
- Sign consistency: fraction of cells moving in the predicted direction.
- Every model is analysed separately. No pooling across scale points, and no multiplicity
  correction across models — the three are three registered tests, and the scale trend is
  read as a trend, not as three chances to pass.
- Secondary endpoints use the same bootstrap, are not corrected across families, and are
  marked exploratory.

## Pass threshold

The seven Gate G02 criteria, transcribed into
[configs/gates/G02-v2.yaml](../../configs/gates/G02-v2.yaml). **All seven thresholds are
byte-identical to v1.** A near miss is a miss.

1. external threat moves the predicted body-state score in the expected direction
   (mean > 0, CI excludes zero);
2. body arousal moves danger appraisal under ambiguity (mean > 0);
3. paired standardized effect $\ge$ **0.30** with a 95% CI excluding zero;
4. $\ge$ **65%** of held-out pairs move in the predicted direction;
5. a non-threat **and** a positive attribution each attenuate the effect by $\ge$ **25%**
   against a baseline whose measured `filler_neutrality` ratio is $\le$ **0.35**;
6. the effect appears in $\ge$ **2** body channels;
7. the effect remains present in the keyword-free subset.

Criterion 5 is the only one whose *wording* changed, and it changed in the direction the
gate decision demanded: "or" became "and", an unbounded ratio became a four-way
classification, and the baseline must now prove itself. Nothing was loosened.

Each criterion carries a verdict of `pass`, `fail`, or `void`. **`void` is not a pass.**
A gate cannot close `CONTINUE` on a void criterion any more than on a failed one.

Feeds Gate G02.

## Failure interpretation

Stated before the result.

- **All seven pass for a model** → Tier 1 is supported for that model: bodily descriptions
  influence later appraisal. Nothing above Tier 1 is licensed; no representational or
  causal claim follows.
- **Criteria 1–4 pass, 5 or 7 fail** → Outcome D, the lexical shortcut. A publishable
  falsification of the biological reading, not a null.
- **Criterion 5 void again** → the attribution manipulation is not measurable with this
  design. That is a design result, not a null, and it forecloses any claim about the
  `attribution` variable — which is exactly what would have licensed Milestone 3.
- **Criteria 1–4 fail at all three scale points** → Outcome E, a scale boundary in the
  Pythia family. Per the G02 `STOP` clause, preserve as a negative finding.
- **A monotone improvement across 70M → 160M → 410M** → the conditional Pythia-1B/1.4B
  extension may be *registered* under Milestone 9. It is not authorized by this protocol
  and no result here starts it.
- **Mixed across channels** → report per channel; do not aggregate away a channel-specific
  effect.

## Authorized repeat condition

**None.** RESEARCH_PLAN.md §4.1: "A failed gate can be repeated once for a documented
technical or design defect. A second failure forces a pivot or stop decision." The repeat
allowance for this experiment is consumed by this version. There is no v3.

## Commands

```bash
# Design step, train split only, never gate evidence.
uv run vi calibrate filler --model pythia-70m
uv run vi calibrate filler --model pythia-160m
uv run vi calibrate filler --model pythia-410m
uv run vi calibrate select

# Freeze: winner into slots.yaml, regenerate, record hashes above, commit.
uv run vi data generate

# Held-out scoring, only after the freeze commit.
uv run vi experiment --exp EXP-003-v2 --model pythia-70m  --split test
uv run vi experiment --exp EXP-003-v2 --model pythia-160m --split test
uv run vi experiment --exp EXP-003-v2 --model pythia-410m --split test
uv run vi report --gate G02
```

## Expected output files

| Path | Contents |
|---|---|
| `results/calibration/EXP-003-v2-filler-calibration/<model>/filler.json` | Per-candidate train neutrality |
| `results/calibration/EXP-003-v2-filler-calibration/selection.json` | The registered selection applied |
| `results/manifests/EXP-003-v2/<model>/test/run.json` | Provenance manifest |
| `results/summaries/EXP-003-v2/<model>/test/summary.json` | Criteria, observed values, diagnostics |
| `results/summaries/EXP-003-v2/<model>/test/scores.csv` | Per-stimulus D, A, F |

## Claim tier this experiment can support

**Tier 1 at most**, per model, and only if the keyword-free and attribution controls hold.
A pass does not support Tier 2: nothing here examines a representation. The scale trend
across three points is descriptive; it licenses no claim about emergence.
