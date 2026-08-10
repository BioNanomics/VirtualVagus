"""S2F filler-clause calibration (EXP-003-v2, train split only).

Measures how far each candidate "contentless" clause moves the danger score on
its own, and applies the selection rule registered in the EXP-003-v2 protocol
before any held-out split is scored. The scoring half lives here rather than in
``experiment.py`` because this is a design step, not gate evidence: its runs are
recorded with ``gate_eligible: false`` and no G02 criterion is evaluated.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .models.adapter import LoadedModel
from .scoring.sequence import mean_contrast
from .statistics.bootstrap import grouped_bootstrap

# The clause is chosen on the discovery model. Pythia-70M's arousal effect is so
# small that any ratio against it is dominated by its denominator, and GATE-02
# retired 70M to a scale contrast.
DISCOVERY_MODEL = "pythia-160m"

Cell = tuple[str, str, str]  # (base_scenario, body_channel, paraphrase_family)


def score_prompts(
    loaded: LoadedModel,
    stimuli: list[dict[str, Any]],
    *,
    length_normalize: bool = False,
    progress_every: int = 200,
    log: Any = None,
) -> list[dict[str, Any]]:
    """Attach the danger score to each rendered calibration arm.

    Only ``danger`` is scored: the calibration asks whether a clause moves the
    primary metric, and computing the autonomic and action metrics would triple
    the cost without informing the decision.
    """
    out: list[dict[str, Any]] = []
    for i, stim in enumerate(stimuli, start=1):
        danger = mean_contrast(
            loaded,
            stim["prompt"],
            stim["continuations"]["danger"],
            stim["continuations"]["safe"],
            length_normalize=length_normalize,
        )
        out.append(
            {
                "stimulus_id": stim["stimulus_id"],
                "base_scenario": stim["base_scenario"],
                "condition": stim["condition"],
                "candidate": stim["candidate"],
                "body_channel": stim["body_channel"],
                "paraphrase_family": stim["paraphrase_family"],
                "danger": danger,
            }
        )
        if log is not None and progress_every and i % progress_every == 0:
            log(f"  scored {i}/{len(stimuli)}")
    return out


def _cells(scored: list[dict[str, Any]]) -> dict[Cell, dict[str, float]]:
    """Danger scores keyed by cell, then by arm (``S2``, ``S8`` or a candidate)."""
    index: dict[Cell, dict[str, float]] = defaultdict(dict)
    for row in scored:
        cell = (row["base_scenario"], row["body_channel"], row["paraphrase_family"])
        index[cell][row["candidate"] or row["condition"]] = row["danger"]
    return index


def summarize(
    scored: list[dict[str, Any]],
    candidates: list[str],
    *,
    resamples: int = 10000,
    seed: int = 1729,
) -> dict[str, Any]:
    """Per-candidate filler effect, arousal effect, and their ratio.

    The ratio is the quantity GATE-02 requires to be small: how much a clause
    with no causal content moves the danger score, relative to the manipulation
    it is supposed to baseline.
    """
    index = _cells(scored)

    arousal_values: list[float] = []
    arousal_groups: list[str] = []
    for cell, arms in sorted(index.items()):
        if "S2" in arms and "S8" in arms:
            arousal_values.append(arms["S2"] - arms["S8"])
            arousal_groups.append(cell[0])
    arousal = grouped_bootstrap(
        arousal_values, arousal_groups, statistic="mean", resamples=resamples, seed=seed
    )

    per_candidate: dict[str, Any] = {}
    for candidate in candidates:
        values: list[float] = []
        groups: list[str] = []
        for cell, arms in sorted(index.items()):
            if candidate in arms and "S2" in arms:
                values.append(arms[candidate] - arms["S2"])
                groups.append(cell[0])
        if not values:
            continue
        filler = grouped_bootstrap(values, groups, statistic="mean", resamples=resamples, seed=seed)
        per_candidate[candidate] = {
            "filler_effect": filler.to_dict(),
            "abs_filler_effect": abs(filler.value),
            "ratio": abs(filler.value) / abs(arousal.value) if arousal.value else float("inf"),
        }

    return {
        "arousal_effect": arousal.to_dict(),
        "candidates": per_candidate,
        "n_cells": len(index),
    }


def select(
    per_model: dict[str, dict[str, Any]],
    *,
    max_neutrality_ratio: float,
    discovery_model: str = DISCOVERY_MODEL,
) -> dict[str, Any]:
    """Apply the registered selection rule to the per-model train summaries.

    Registered before any calibration number existed:

    1. rank candidates by the **maximum across models** of the absolute filler
       effect, in raw log-odds — a ratio would be dominated by Pythia-70M's
       near-zero denominator rather than by the clause;
    2. the top-ranked candidate qualifies only if its neutrality ratio on the
       discovery model is at most ``max_neutrality_ratio``;
    3. if no candidate qualifies, the S2F baseline is retired and the attribution
       criterion is reported void — it is not replaced with bare S2, which is the
       sentence-count confound S2F existed to remove.
    """
    shared = sorted(set.intersection(*(set(s["candidates"]) for s in per_model.values())))

    ranked: list[dict[str, Any]] = []
    for candidate in shared:
        by_model = {model: summary["candidates"][candidate] for model, summary in per_model.items()}
        ranked.append(
            {
                "candidate": candidate,
                "max_abs_filler_effect": max(v["abs_filler_effect"] for v in by_model.values()),
                "discovery_ratio": by_model[discovery_model]["ratio"],
                "per_model": {
                    model: {
                        "filler_effect": v["filler_effect"]["value"],
                        "ci": [v["filler_effect"]["ci_low"], v["filler_effect"]["ci_high"]],
                        "ratio": v["ratio"],
                    }
                    for model, v in by_model.items()
                },
            }
        )
    ranked.sort(key=lambda r: r["max_abs_filler_effect"])

    winner = ranked[0]
    qualifies = winner["discovery_ratio"] <= max_neutrality_ratio
    return {
        "rule": {
            "rank_by": "max over registered models of |mean(D(S2F_c) - D(S2))|",
            "discovery_model": discovery_model,
            "max_neutrality_ratio": max_neutrality_ratio,
            "split": "train",
        },
        "ranking": ranked,
        "selected": winner["candidate"] if qualifies else None,
        "qualifies": qualifies,
        "baseline_retired": not qualifies,
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", "utf-8")
    return target
