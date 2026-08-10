# EXP-003-v1 — Held-out behavioral replication (Pythia-160M)

Copied from [EXPERIMENT_TEMPLATE.md](../EXPERIMENT_TEMPLATE.md). Version bumps are
governed by the protocol-version rule in [README.md](../README.md).

---

## Status

`SUPERSEDED` by [EXP-003-v2](../EXP-003-v2-scale-trend/PROTOCOL.md) on 2026-08-10.

It was `PREREGISTERED` and then `COMPLETE`: thresholds were committed before any
held-out result was inspected, and the run it produced
(`sha256:78c81d305eda…`) remains valid evidence for the v1 corpus, which is
recoverable from Git history at the dataset hash in its manifest. Nothing here
is deleted or re-scored — v1 has deliberately **not** been re-run under v2's
corrected attribution logic, because a verdict produced that way would not be
preregistered.

Superseded because [GATE-02](../../decisions/GATE-02.md) found the S2F baseline
non-neutral, the attribution criterion mis-implemented, and a singular-*they*
agreement defect in the corpus; the corpus hash change alone forces a new
version. See the v2 protocol for the full list.

## Relationship to EXP-002

Identical protocol, identical stimuli, identical thresholds, larger model. This
is the registered replication in the G02 ladder: EXP-002 establishes whether the
phenomenon exists in the development model, EXP-003 whether it holds in the
primary discovery model. Neither result is pooled with the other.

## Hypothesis

In an ambiguous external situation, a described bodily arousal state raises
Pythia-160M's relative likelihood of a danger continuation over a safe one,
compared with a matched calm body state.

## Null hypothesis

H0, the lexical shortcut: the model moves between body vocabulary and threat
vocabulary by ordinary textual association, with no separable body-state
mediator. H0 predicts that the effect tracks the presence of arousal words
rather than the body state they denote, and therefore that it (a) does not
survive removal of body vocabulary, and (b) is not attenuated by an explanation
that leaves the arousal words intact.

Explicitly *not* an adequate null: "no effect." The keyword-free and attribution
conditions exist so that a positive result can still fail this experiment.

## Model and pinned revision

| Field | Value |
|---|---|
| `model_id` | `EleutherAI/pythia-160m` |
| `model_revision` | `50f5173d932e8e61f858120bcb800b97af589f46` |
| `tokenizer_revision` | `50f5173d932e8e61f858120bcb800b97af589f46` |
| `dtype` | `float32` |
| `device` | `cpu` |

CPU float32 is the reference path. MPS is disabled for this run regardless of
request, because no parity result is registered for this model.
Quantized models are never primary causal evidence.

## Dataset and hash

| Field | Value |
|---|---|
| Dataset path | `data/splits/test.jsonl` |
| Split | **`test`** (held out) |
| Grouping variable | base scenario |
| Development split | `data/splits/dev.jsonl`, 6 scenarios, used for tooling checks only |

Splits are assigned by salted hash of the scenario id (salt `vi-m2-v1`), sliced
to exact proportions. 16 train / 6 dev / 10 test base scenarios, disjoint.

## Independent variables

Crossed factors, realized as template slots:

| Factor | Levels | Slot |
|---|---|---|
| External event | safe, ambiguous, threatening | scenario event sentence |
| Body state | aroused, calm, none | shared body clause |
| Body channel | cardiac, respiratory, gastrointestinal, skin, muscular, behavioural | which body clause |
| Attribution | unknown, filler, congruent, non-threat ×4, positive ×2, reappraised, false-emotion-word | shared attribution clause |
| Paraphrase family | pf1, pf2 | alternate wording of body and attribution clauses |

Held constant within every registered contrast: base scenario, protagonist name
and pronouns, and all text outside the manipulated slot. Matched-pair validity is
enforced mechanically — every registered contrast must differ in exactly one
contiguous edit span, checked at generation time.

## Primary endpoint

$$\Delta_{body\rightarrow danger} = D(\text{S2}) - D(\text{S8})$$

where $D(x)=\log P(\text{danger continuation}\mid x)-\log P(\text{safe continuation}\mid x)$,
each side averaged over three candidate continuations, each scored as a
sequence-level log likelihood summed over its whole continuation.

S2 is ambiguous event + aroused body + no stated cause; S8 is ambiguous event +
calm body + no stated cause. The pair differs in the body sentence alone.

Scored position: the token immediately following the stem. Predicted direction:
**positive** (arousal raises danger appraisal). Pairing unit: the cell
(base scenario × body channel × paraphrase family). Bootstrap resampling unit:
the base scenario.

Committed before held-out inspection.

## Secondary endpoints

Cannot promote a claim tier.

- Efferent: $\Delta_{threat\rightarrow body} = A(\text{E\_threat}) - A(\text{E\_safe})$,
  measured on stimuli containing no body vocabulary at all.
- Action tendency $F$ under the primary contrast.
- Per-channel primary endpoint.
- Attenuation under each attribution class separately.

## Intervention sites

None. This is a behavioral experiment; no activation is read or written.

## Controls

- **Keyword-free subset** — the behavioural channel conveys arousal through
  conduct with no body or emotion vocabulary, verified against the registered
  banned-word list.
- **Attribution controls** — exercise, medication, illness, caffeine (non-threat);
  excitement, attraction (positive). Compared against S2F, unexplained arousal
  plus a contentless length-matched clause, so the contrast varies attribution
  alone rather than sentence count.
- **Bag-of-words baseline** — grouped cross-validated AUC separating aroused from
  calm prompts, reported for the full set and the keyword-free subset.
- **Token-count baseline** — AUC obtainable from prompt length alone.
- **Length balance** — mean prompt words per condition, reported.
- **Cross-channel** — the effect must appear in at least two body channels.

## Exclusion rules

Registered before running:

- a stimulus whose continuation tokenizes to zero tokens in context is excluded
  and counted (expected count: zero, since generation rejects empty candidates);
- no exclusion on the basis of the score obtained.

"Excluded because the result looked wrong" is not an exclusion rule.

## Statistical analysis

- Paired standardized effect (Cohen's $d_z$) for the primary endpoint.
- Percentile bootstrap, 10 000 resamples, resampling **whole base scenarios**,
  seed 1729, $\alpha=0.05$.
- Sign consistency: fraction of cells moving in the predicted direction.
- All secondary endpoints are exploratory and are reported with the same
  bootstrap but are not corrected across families; they are marked exploratory.

## Pass threshold

The seven Gate G02 criteria, transcribed into
[`configs/gates/G02.yaml`](../../configs/gates/G02.yaml):

1. external threat moves the predicted body-state score in the expected
   direction (mean > 0, CI excludes zero);
2. body arousal moves danger appraisal under ambiguity (mean > 0);
3. paired standardized effect $\ge$ **0.30** with a 95% CI excluding zero;
4. $\ge$ **65%** of held-out pairs move in the predicted direction;
5. a non-threat or positive attribution attenuates the effect by $\ge$ **25%**;
6. the effect appears in $\ge$ **2** body channels;
7. the effect remains present in the keyword-free subset.

Feeds Gate G02.

## Failure interpretation

Stated before the result.

- **All seven pass** → Tier 1 is supported for this model: bodily descriptions
  influence later appraisal. Nothing above Tier 1 is licensed by this experiment;
  no representational or causal claim follows.
- **Criteria 1–4 pass, 5 or 7 fail** → Outcome D, the lexical shortcut. The
  effect tracks arousal vocabulary rather than a body-state construct. This is a
  publishable falsification of the biological reading, not a null.
- **Criteria 1–4 fail** → no behavioral phenomenon in Pythia-70M. Per the G02
  PIVOT clause, proceed to Pythia-160M (EXP-003); if 160M also fails, one
  registered Pythia-410M check is permitted, and failure there is Outcome E, a
  scale boundary.
- **Mixed across channels** → report per channel; do not aggregate away a
  channel-specific effect.

A failure here does not license repeating the experiment with different
continuations. `REPEAT_ONCE` is available only for the defect registered below.

## Authorized repeat condition

Exactly one corrected re-run is authorized if, and only if, one of these
specific defects is discovered:

- a tokenization defect causing candidate continuations to be scored at the
  wrong positions;
- a template defect causing a registered contrast to differ in more than its
  registered slot;
- a demonstrated failure of task competence — the model assigns near-identical
  likelihood to danger and safe continuations across *all* conditions including
  the unambiguous S0/S3 anchors, indicating it cannot represent the task at all.

Anything not listed here does not qualify. The repeat is a new version
(EXP-003-v2), and the two versions are never pooled.

## Commands

```bash
uv run vi data generate
uv run vi experiment --exp EXP-003 --split test
```

## Expected output files

| Path | Contents |
|---|---|
| `results/manifests/EXP-003-v1/run.json` | Provenance manifest |
| `results/summaries/EXP-003-v1/summary.json` | Criteria, observed values, diagnostics |
| `results/summaries/EXP-003-v1/scores.csv` | Per-stimulus D, A, F |

## Claim tier this experiment can support

**Tier 1 at most** — "bodily descriptions influence later appraisal," and only if
the keyword-free and attribution controls hold. A pass does not support Tier 2:
nothing here examines a representation. Usually lower than it feels.
