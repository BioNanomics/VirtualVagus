# EXP-XXX-vN — Title

Copy this file to `experiments/EXP-XXX-short-name/PROTOCOL.md` and fill every section. Delete
the guidance in blockquotes. An unfilled section blocks gate eligibility.

Version bumps are governed by the protocol-version rule in [README.md](README.md).

---

## Status

`DRAFT` | `PREREGISTERED` | `RUNNING` | `COMPLETE` | `SUPERSEDED`

> If `SUPERSEDED`, state the replacing version and the reason on this line.

## Hypothesis

> One sentence. Must be specific enough that the null below is a real alternative.

## Null hypothesis

> The lexical, template, length, or salience explanation this experiment is designed to rule
> out. If H0 here is just "no effect," the experiment is under-designed.

## Model and pinned revision

| Field | Value |
|---|---|
| `model_id` | |
| `model_revision` | |
| `tokenizer_revision` | |
| `dtype` | `float32` |
| `device` | `cpu` |

> MPS requires a recorded parity test within the registered tolerance (Milestone 1).
> Quantized models are never primary causal evidence.

## Dataset and hash

| Field | Value |
|---|---|
| Dataset path | |
| `dataset_sha256` | |
| Split | `train` / `dev` / **`test`** |
| Grouping variable | base scenario and lexical family |

## Independent variables

> Each factor, its levels, and which template slot realizes it. State which factors are
> crossed and which are held constant.

## Primary endpoint

> One. Give the formula, the scored token positions, and the direction of the predicted
> effect. Committed before held-out inspection.

## Secondary endpoints

> Explicitly secondary. These cannot promote a claim tier.

## Intervention sites

> `(layer, position)` pairs, hook names, and the selection rule that chose them. Source
> position must be at or before target position — see
> [architecture-note.md](../../docs/architecture-note.md#42-the-position-ordering-constraint).

## Controls

> At minimum:
> - selectivity control matched in rank, norm, and location;
> - a second corruption strategy;
> - keyword-free subset;
> - a non-affective semantic control;
> - shuffled-label or random-direction baseline where a probe is involved.

## Exclusion rules

> Registered before running. Tokenization failures, degenerate continuations, length outliers.
> "Excluded because the result looked wrong" is not an exclusion rule.

## Statistical analysis

> Paired effect size, bootstrap procedure and resample count, grouping unit, multiple-comparison
> handling, and the seed.

## Pass threshold

> The numeric criterion, committed before held-out inspection. Cite the gate it feeds.

## Failure interpretation

> What a failure means *before* it happens. Which hypothesis it damages, and which claim tier
> the project drops to.

## Authorized repeat condition

> The specific technical or design defect that would justify the single `REPEAT_ONCE`
> (Section 4.2) permitted by the repeat allowance in Section 4.1 of the research plan.
> Anything not listed here does not qualify.

## Commands

```bash
make experiment EXP=EXP-XXX MODEL=...
```

## Expected output files

| Path | Contents |
|---|---|
| `results/manifests/<run_id>/run.json` | Provenance manifest |
| `results/summaries/EXP-XXX-vN/...` | Committed summary tables |
| `results/figures/EXP-XXX-vN/...` | Deterministic figures |
| `artifacts/EXP-XXX-vN/...` | Large tensors, hashed, not in ordinary Git |

## Claim tier this experiment can support

> The maximum tier a *pass* would permit, per
> [claim-boundaries.md](../../docs/claim-boundaries.md). Usually lower than it feels.
