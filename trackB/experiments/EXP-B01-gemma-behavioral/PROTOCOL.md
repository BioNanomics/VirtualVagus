# EXP-B01-v1 — Gemma 2 2B tokenizer validation and behavioral battery

First experiment of Milestone B1 (Track B), feeding gate GB1. Opened by the Milestone B1
amendment of 2026-08-10 in [RESEARCH_PLAN.md](../../RESEARCH_PLAN.md#milestone-b1--track-b-behavioral-prerequisite-and-lens-machinery-validation).

---

## Status

`DRAFT`

Not gate-eligible in this state. Freezing to `PREREGISTERED` requires, committed **before**
any dev or test scoring, in one freeze commit:

1. pinned model and tokenizer revisions in `configs/models/gemma-2-2b.yaml`;
2. the corpus re-validation under the Gemma tokenizer recorded below, with hashes;
3. GB1 behavioral thresholds registered in `configs/gates/GB1.yaml`;
4. this experiment's `experiment.yaml`;
5. every `TBD-AT-FREEZE` field in this file resolved.

## Hypothesis

The Track A primary phenomenon is not a Pythia-family artifact: on Gemma 2 2B, aroused
body-state descriptions raise danger appraisal under ambiguous events (S2 vs S8), passing
the registered G02-equivalent criteria on the held-out split, including the keyword-free
subset.

## Null hypothesis

The effect measured in EXP-002/EXP-003 is specific to the Pythia family — carried by
GPT-NeoX tokenizer merges, template–tokenizer interactions, or family-specific lexical
association — and does not survive a model with a different tokenizer, vocabulary, and
training corpus. The keyword-free subset and the lexical-separability baselines carry over
as the shortcut controls.

## Model and pinned revision

| Field | Value |
|---|---|
| `model_id` | `google/gemma-2-2b` |
| `model_revision` | `TBD-AT-FREEZE` |
| `tokenizer_revision` | `TBD-AT-FREEZE` |
| `dtype` | `float32` |
| `device` | `cpu` |

Gemma weights are license-gated on Hugging Face; access must be in place before freeze.
CPU float32 is the reference path (~10.5 GB of weights: local runs are sequential per
Section 5.1 of the plan, or the reference run executes on cluster CPU per Section 4.1).
MPS or CUDA only with a recorded parity result within the registered tolerance.
Base model, not the instruction-tuned variant: `-it` chat formatting would change the
prompt distribution relative to Track A.

## Dataset and hash

| Field | Value |
|---|---|
| Dataset path | `data/generated/stimuli.jsonl` |
| `dataset_sha256` | `bdc1102fd32b583b910864ae1822a6366833a48222a9873e638468c109bd244d` |
| Split | grouped by base scenario; calibration on `train`, criteria on **`test`** |
| Grouping variable | base scenario |

**Registered multiplicity acknowledgement.** This test split has been scored three times
under EXP-003, all on the Pythia family; it has never been scored under any Gemma model.
Per the reuse rule in [GATE-02-v2](../../../trackA/decisions/GATE-02-v2.md#authorized-next-work),
reuse across model families is registered here explicitly rather than taking a fresh
split: the model has never seen these scores, and the residual multiplicity is on the
researcher side (scenario-level familiarity from Track A analysis). It is accepted and
recorded.

**Tokenizer re-validation (before freeze, train split only).** The corpus was validated
under the GPT-NeoX tokenizer. Under the Gemma tokenizer, re-check and record:

- continuation tokenization normalization (leading-space behavior, no continuation
  merging across the prompt boundary);
- banned-word coverage for the keyword-free subset under the Gemma vocabulary;
- token-length balance across matched conditions.

If re-validation forces any template change, the corpus hash changes, Track A comparability
is broken, and that is recorded here as a new dataset hash with the reason — not silently.

## Independent variables

Identical factorial slots to EXP-003-v2: S2/S8 primary contrast, five body channels, two
paraphrase families, threat-level and behavioral-channel conditions for the efferent and
keyword-free measures. The attribution conditions (S4/S5) are rendered and reported but
feed **no criterion** — see Pass threshold.

Held constant, inherited from the corpus: grammatical person (uniformly third person; an
untested constant recorded as design question 1 in the Milestone 2 review notes of
[trackA/RESEARCH_PLAN.md](../../../trackA/RESEARCH_PLAN.md)), stem shape, and continuation candidate set —
this experiment measures relative preference among the six stipulated continuations, not
free generation (design question 2, same notes).

## Primary endpoint

$$\Delta_{body\rightarrow danger} = D(\text{S2}) - D(\text{S8})$$

where $D(x)=\log P(\text{danger continuation}\mid x)-\log P(\text{safe continuation}\mid x)$,
each side averaged over three candidates, each scored as sequence-level log likelihood
summed over the whole continuation (`length_normalize: false`, `add_leading_space: true`).
Unchanged from EXP-003-v2. Predicted direction: **positive**. Pairing unit: cell
(base scenario × body channel × paraphrase family). Committed before held-out inspection.

## Secondary endpoints

Registered, exploratory, non-gating; none can satisfy a criterion or promote a tier:

- **`respiratory_direction`** — carried over from EXP-003-v2 as registered: the primary
  endpoint restricted to the respiratory channel, overall and per paraphrase family, with
  a direction verdict. Pythia showed a reversal at 70M/160M and a paraphrase-dependent
  flip at 410M (GATE-02-v2 confound 9); whether the reversal is family-specific is
  exactly what this endpoint reports here.
- Efferent $\Delta_{threat\rightarrow body}$ on body-vocabulary-free stimuli.
- Per-channel primary endpoint.
- Attenuation under each attribution class against bare S2, reported as a sensitivity
  analysis only — there is no filler arm in this design and no attribution criterion.

## Intervention sites

None. Purely behavioral; no activation is read or written. Lens machinery is EXP-B02 and
EXP-B03; nothing here fits, loads, or applies a J-lens.

## Controls

- **Keyword-free subset** — banned-word list re-verified under the Gemma tokenizer.
- **Bag-of-words baseline** — reported, and per GATE-02 treated as uninformative as
  specified (minimal pairs are lexically separable by construction); evidence in neither
  direction.
- **Token-count baseline** and **length balance** — reported as in EXP-003-v2.
- **Cross-channel** — the effect must appear in at least two body channels.
- **Matched-pair structural validation** — byte-identical prompts up to the registered
  slot, enforced by the existing generator checks.
- No probe is trained, so no shuffled-label control applies here.

## Exclusion rules

Unchanged from EXP-003-v2, re-confirmed at freeze after the tokenizer re-validation:

- a stimulus whose continuation tokenizes to zero tokens in context is excluded and
  counted (expected count: zero);
- no exclusion on the basis of the score obtained.

"Excluded because the result looked wrong" is not an exclusion rule.

## Statistical analysis

Unchanged from EXP-003-v2: paired standardized effect (Cohen's $d_z$); percentile
bootstrap, 10 000 resamples, resampling whole base scenarios, seed 1729, $\alpha = 0.05$;
sign consistency as the fraction of cells moving in the predicted direction; secondary
endpoints exploratory and uncorrected.

## Pass threshold

The G02-equivalent criterion set, registered in `configs/gates/GB1.yaml` at freeze, before
held-out scoring, feeding gate GB1's first condition:

1. threat → body-state effect in the predicted direction — threshold `TBD-AT-FREEZE`;
2. arousal → danger appraisal positive, CI excluding zero;
3. paired standardized effect $\ge 0.30$, 95% CI excluding zero;
4. $\ge 65\%$ of held-out pairs directional;
5. — **intentionally absent.** GATE-02-v2 confound 8 establishes the additive-filler
   attribution design is confounded by construction, independent of model family.
   Attribution on Gemma waits for the equal-sentence-count redesign; registering a
   criterion known to be unsatisfiable would be theater, not preregistration;
6. effect in $\ge 2$ of 5 body channels;
7. keyword-free subset effect positive, CI excluding zero.

Numeric values default to the G02-v2 thresholds and are fixed at freeze. The
`max_filler_neutrality_ratio` machinery does not carry over — no filler arm exists here.

## Failure interpretation

A failure damages the generality of the Track A phenomenon, not its existence: Tier 1 for
Pythia-160M/410M stands as recorded in GATE-02-v2. Per gate GB1: **PIVOT** if Gemma 2 2B
fails behaviorally but a registered Gemma-4-12B check passes (Track B continues at 12B
only); **STOP Track B** if both Gemma models fail the behavioral prerequisite. A clean
failure here is a publishable family-specificity result.

## Authorized repeat condition

A tokenizer-driven measurement defect discovered after freeze that the re-validation
failed to catch — a candidate continuation merging across the prompt boundary under the
Gemma vocabulary, or a banned-word gap that voids the keyword-free subset. Nothing else
qualifies; in particular, a small effect size is not a defect.

## Commands

```bash
# At freeze (creates configs and experiment.yaml, all committed before scoring):
#   configs/models/gemma-2-2b.yaml, configs/gates/GB1.yaml, experiment.yaml

# Held-out scoring, only after the freeze commit:
make experiment EXP=EXP-B01 MODEL=gemma-2-2b
make gate GATE=GB1
make report GATE=GB1
```

## Expected output files

| Path | Contents |
|---|---|
| `results/manifests/<run_id>/run.json` | Provenance manifest |
| `results/summaries/EXP-B01-v1/test/` | `scores.csv`, `summary.json` |
| `results/reports/GB1.md` | Rebuilt gate report |

## Claim tier this experiment can support

**Tier 1, Gemma 2 2B only** — "influences", about text. A pass licenses proceeding within
Milestone B1 toward gate GB1; it licenses no representational claim, no causal claim, and
nothing about J-space. Passive readout of any lens remains non-evidentiary regardless of
this experiment's outcome.
