"""Tests for the EXP-003-v2 filler calibration and its selection rule."""

from __future__ import annotations

from pathlib import Path

import pytest

from virtual_interoception.calibration import select, summarize
from virtual_interoception.stimuli.filler import candidate_ids, render
from virtual_interoception.stimuli.generate import Templates
from virtual_interoception.stimuli.validate import _differing_spans

REPO = Path(__file__).resolve().parents[2]
TEMPLATES = REPO / "data" / "templates"


@pytest.fixture(scope="module")
def templates() -> Templates:
    return Templates.load(TEMPLATES)


# --- rendering --------------------------------------------------------------


def test_registered_filler_is_one_of_the_candidates(templates: Templates) -> None:
    """The alias in slots.yaml is what makes this structural rather than a promise."""
    registered = templates.slots["attribution"]["neutral_filler"]
    candidates = templates.slots["neutral_filler_candidates"]
    assert registered in candidates.values()


def test_render_is_restricted_to_the_given_scenarios(templates: Templates) -> None:
    rows = render(templates, {"s02", "s03"})
    assert {r["base_scenario"] for r in rows} == {"s02", "s03"}


def test_every_candidate_arm_differs_from_bare_s2_in_one_span(templates: Templates) -> None:
    """A calibration arm that varied two slots would measure the wrong thing."""
    rows = render(templates, {"s02"})
    by_cell: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        cell = (row["body_channel"], row["paraphrase_family"])
        by_cell.setdefault(cell, {})[row["candidate"] or row["condition"]] = row["prompt"]

    candidates = candidate_ids(templates)
    assert len(candidates) > 1
    for arms in by_cell.values():
        for candidate in candidates:
            assert _differing_spans(arms["S2"], arms[candidate]) == 1, candidate


def test_calibration_covers_every_candidate_in_every_cell(templates: Templates) -> None:
    rows = render(templates, {"s02"})
    expected = {"S2", "S8", *candidate_ids(templates)}
    seen: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        cell = (row["body_channel"], row["paraphrase_family"])
        seen.setdefault(cell, set()).add(row["candidate"] or row["condition"])
    assert seen and all(arms == expected for arms in seen.values())


# --- summary ----------------------------------------------------------------


def _scored(bare: float, calm: float, fillers: dict[str, float]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for scenario in ("s01", "s02", "s03", "s04"):
        base = {
            "base_scenario": scenario,
            "body_channel": "cardiac",
            "paraphrase_family": "pf1",
            "stimulus_id": scenario,
        }
        rows.append({**base, "condition": "S2", "candidate": "", "danger": bare})
        rows.append({**base, "condition": "S8", "candidate": "", "danger": calm})
        for candidate, danger in fillers.items():
            rows.append({**base, "condition": "S2F", "candidate": candidate, "danger": danger})
    return rows


def test_summary_reports_the_ratio_gate_02_demanded() -> None:
    # Arousal effect 1.0; the noisy clause moves D by half of it.
    summary = summarize(
        _scored(1.0, 0.0, {"quiet": 1.1, "noisy": 1.5}),
        ["quiet", "noisy"],
        resamples=200,
    )
    assert summary["arousal_effect"]["value"] == pytest.approx(1.0)
    assert summary["candidates"]["quiet"]["ratio"] == pytest.approx(0.1)
    assert summary["candidates"]["noisy"]["ratio"] == pytest.approx(0.5)


# --- selection --------------------------------------------------------------


def _summary(fillers: dict[str, float], arousal: float) -> dict[str, object]:
    return {
        "arousal_effect": {"value": arousal},
        "candidates": {
            candidate: {
                "filler_effect": {"value": value, "ci_low": value, "ci_high": value},
                "abs_filler_effect": abs(value),
                "ratio": abs(value) / abs(arousal),
            }
            for candidate, value in fillers.items()
        },
    }


def test_selection_ranks_by_the_worst_model_not_the_best() -> None:
    """A clause that is neutral at 160M but wild at 410M must not win."""
    decision = select(
        {
            "pythia-160m": _summary({"steady": 0.05, "lopsided": 0.01}, 1.0),
            "pythia-410m": _summary({"steady": 0.06, "lopsided": 0.90}, 1.0),
        },
        max_neutrality_ratio=0.35,
    )
    assert decision["selected"] == "steady"
    assert decision["ranking"][0]["max_abs_filler_effect"] == pytest.approx(0.06)


def test_selection_retires_the_baseline_when_nothing_qualifies() -> None:
    """No candidate neutral enough is a registered outcome, not a licence to relax."""
    decision = select(
        {"pythia-160m": _summary({"a": 0.8, "b": 0.9}, 1.0)},
        max_neutrality_ratio=0.35,
    )
    assert decision["selected"] is None
    assert decision["baseline_retired"] is True
