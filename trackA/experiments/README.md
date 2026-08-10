# Experiments

Each subdirectory is one experiment ID and contains a committed `PROTOCOL.md`, an
`experiment.yaml` config, and a `README.md`. Copy [EXPERIMENT_TEMPLATE.md](EXPERIMENT_TEMPLATE.md)
to start one. The experiment ladder (EXP-001 … EXP-016) is listed in Section 11 of
[RESEARCH_PLAN.md](../RESEARCH_PLAN.md).

---

## Protocol-version rule

**Normative. Enforced at gate review.**

An experiment ID plus version — `EXP-003-v1` — identifies a *frozen* protocol. It is the
`protocol_id` recorded in every run manifest (Section 4.3 of the research plan).

### The rule

> **Results produced under a changed protocol require a new experiment version ID, and results
> from different versions are never pooled, compared as replicates, or reported together as
> one endpoint.**

### What counts as a protocol change

Any edit to a `PROTOCOL.md` section that could move the primary endpoint:

- hypothesis or null hypothesis;
- model, pinned revision, dtype, or device class;
- dataset, dataset hash, or split assignment;
- independent variables, factor levels, or stimulus templates;
- primary or secondary endpoints, or their scoring rule;
- intervention sites, corruption strategy, or control design;
- exclusion rules;
- statistical analysis or pass threshold.

Bumping the version is **mandatory** for these, even if the change looks like a fix.

### What does not require a version bump

Typos, formatting, clarifying prose that does not alter a definition, and additions to
`## Commands` that reproduce the same computation. When in doubt, bump; versions are cheap and
a contaminated endpoint is not.

### Version lifecycle

```mermaid
flowchart LR
    Draft["v1 · DRAFT"] --> Prereg["v1 · PREREGISTERED<br/>thresholds committed"]
    Prereg --> Running["v1 · RUNNING"]
    Running --> Complete["v1 · COMPLETE"]
    Complete --> Gate["Gate decision cites v1 run IDs"]

    Running -->|protocol defect found| Superseded["v1 · SUPERSEDED"]
    Superseded --> NewVersion["v2 · DRAFT<br/>new protocol_id"]

    classDef live fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef dead fill:#f5e6e6,stroke:#a54a4a,color:#411b1b
    class Draft,Prereg,Running,Complete,Gate,NewVersion live
    class Superseded dead
```

Rules attached to this lifecycle:

1. A superseded version is **never deleted**. Its `## Status` becomes `SUPERSEDED` and it
   records which version replaced it and why. The history is the audit trail.
2. Preregistered thresholds are committed before held-out inspection. A version whose
   thresholds were set after seeing its own held-out results is void
   (see [claim-boundaries.md](../../docs/claim-boundaries.md#44-preregistration-coupling)).
3. `REPEAT_ONCE` (a decision state defined in Section 4.2 of the plan, exercising the repeat
   allowance granted by Section 4.1) authorizes exactly one corrected re-run, and
   that re-run is always a **new version**. The repeat allowance is consumed per experiment,
   not per version.
4. A gate decision cites run IDs; each run ID resolves to exactly one `protocol_id`. A gate
   citing runs from two versions of the same experiment is invalid.
