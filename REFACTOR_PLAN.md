# Refactor Plan — Latent-Variable Vocabulary: Single Letters → Words

**Status:** executed 2026-08-09 (this PR); rules below remain binding for future work
**Motivation:** the single-letter vocabulary (T, A, I, C, V, G, P) is hard to read and
collides with unrelated single-letter notation (gate IDs, condition codes, metric symbols).
All living documents and code now use word terms.

---

## 1. Canonical term set

The normative mapping lives in **[RESEARCH_PLAN.md Section 7](trackA/RESEARCH_PLAN.md#7-experimental-vocabulary)**
(single source of truth, with a Legacy-symbol column). Summary:

`T → event_appraisal`, `A → mobilization`, `I → body_state`, `C → attribution`,
`V → valence`, `G → action_appraisal`, `P → persistence`.

The behavioral metric letters are renamed with them, matching the existing
`scores.csv` column names and `scoring/metrics.py` identifiers:

`D(x) → danger(x)`, `A(x) → autonomic(x)`, `F(x) → action(x)`.

## 2. Usage rules

- **Markdown prose:** set the formal term in backticks — "the `mobilization` state".
- **Code, configs, CSV columns, probe names:** bare identifier — `mobilization`.
- **Math (KaTeX):** the word inside `\text{…}` — $\text{autonomic}(x)$,
  $L_{\text{write}}(\text{body state}) \le L_{\text{read}}(\text{action appraisal})$.
  In formulas, "body state" denotes the `mobilization`/`body_state` mediator pair.
- **Mermaid diagrams:** bare term as the node label; memorable node IDs
  (`EventAppraisal`, `BodyState`), never single letters.
- **Legacy symbols** appear only when quoting frozen artifacts, and always with a pointer
  to the Section 7 mapping.

## 3. Out of scope — identifiers that keep their letters

| Family | Examples | Why untouched |
|---|---|---|
| Gate IDs | `G00`–`G11`, `configs/gates/G02.yaml` | Stable identifiers, tagged in Git |
| Stimulus conditions | `S0`–`S8`, `S2F`, `E_threat`, `E_safe`, `E_ambiguous` | Registered factorial codes |
| Hypotheses | `H0`–`H4` | Conventional |
| Publishable outcomes | Outcome A–E | Registered in Section 15 |
| Experiment IDs | `EXP-001`… | Stable identifiers |
| Local math symbols | $R$ (patch recovery), $M$ (mediation ratio), $d_z$, $k$, $X/M/Y$ | Standard notation, defined at point of use |

## 4. Frozen artifacts — intentionally not rewritten

Preregistration and decision history must stay byte-stable; the Legacy-symbol column in
Section 7 carries the mapping for readers.

- `decisions/GATE-00.md`, `GATE-01.md`, `GATE-02.md`
- `experiments/EXP-002-behavioral-factorial/` and `experiments/EXP-003-heldout-replication/`
  (executed v1 protocols; a rewrite would blur the frozen-protocol guarantee even though a
  rename would not move an endpoint)
- `results/**` (generated evidence), `configs/gates/G02.yaml` (registered thresholds)

## 5. File checklist

- [x] `RESEARCH_PLAN.md` — Section 7 table (adds Term + Legacy symbol columns), H1 list,
  H2 diagram, Section 2.2 metric names, Milestones 0/3/4/5/6/9 checklists and gate
  criteria, layer-ordering formulas, EXP-004 row.
- [x] `docs/glossary.md` — variable headings and bodies, mediator/efferent/afferent
  definitions, operationalization formulas; note added that frozen artifacts use legacy
  symbols.
- [x] `docs/architecture-note.md` — layer-ordering constraint (§4.1, §6 table), $L_A$ →
  $L_{\text{body}}$ in §3.1.
- [x] `README.md` — candidate-variables section and both letter-labeled diagram nodes.
- [x] `src/virtual_interoception/scoring/metrics.py`, `scoring/sequence.py` — docstrings
  referencing D/A(x)/F.
- [x] `docs/claim-boundaries.md`, `docs/literature-matrix.md`, `tests/**`, `configs/**` —
  audited; no letter usage to change.

## 6. Rule going forward

New protocols (EXP-004+), gate decisions (GATE-03+), configs, and code use word terms
exclusively. A future document that needs a legacy symbol quotes it once and links to
Section 7. CI/code review should reject new single-letter latent-variable names.
