"""Rendering for the S2F filler-clause calibration.

GATE-02 voided the attribution criterion because the registered "contentless"
clause was not contentless: it moved the danger score by nearly six times the
arousal effect in Pythia-70M and in the opposite direction in Pythia-160M. The
authorized EXP-003-v2 repeat replaces it with a candidate whose neutrality has
been measured first.

This module renders only the three conditions the calibration needs — bare S2,
calm S8, and S2F under each candidate clause — restricted to a caller-supplied
set of base scenarios. That set is the train split, which has never been scored;
nothing here can touch dev or test.
"""

from __future__ import annotations

from typing import Any

from .generate import (
    PARAPHRASE_FAMILIES,
    Templates,
    _assemble,
    _continuations,
    substitute,
)


def candidate_ids(templates: Templates) -> list[str]:
    """The registered candidate clauses, including the v1 incumbent."""
    return sorted(templates.slots["neutral_filler_candidates"])


def render(templates: Templates, scenario_ids: set[str]) -> list[dict[str, Any]]:
    """Render the calibration cells for the given base scenarios.

    Each cell (base scenario x body channel x paraphrase family) yields the bare
    aroused arm, the calm arm, and one filled arm per candidate. Every filled arm
    is byte-identical to the bare arm apart from the inserted clause, so the
    measured difference is the clause and nothing else.
    """
    slots = templates.slots
    body_slots = slots["body"]
    candidates = slots["neutral_filler_candidates"]
    out: list[dict[str, Any]] = []

    for scenario in templates.scenarios:
        if scenario["id"] not in scenario_ids:
            continue
        event = substitute(scenario["events"]["ambiguous"], scenario)
        stem = substitute(scenario["stem"], scenario)
        continuations = _continuations(slots, scenario)

        for family in PARAPHRASE_FAMILIES:
            for channel in body_slots:
                aroused = substitute(body_slots[channel][family]["aroused"], scenario)
                calm = substitute(body_slots[channel][family]["calm"], scenario)

                arms: list[tuple[str, str, str]] = [
                    ("S2", "", _assemble(event, aroused, "", stem)),
                    ("S8", "", _assemble(event, calm, "", stem)),
                ]
                for candidate_id in sorted(candidates):
                    clause = substitute(candidates[candidate_id][family], scenario)
                    arms.append(("S2F", candidate_id, _assemble(event, aroused, clause, stem)))

                for condition, candidate_id, prompt in arms:
                    suffix = candidate_id or condition
                    out.append(
                        {
                            "stimulus_id": "-".join(
                                (scenario["id"], condition, suffix, channel, family)
                            ),
                            "base_scenario": scenario["id"],
                            "condition": condition,
                            "candidate": candidate_id,
                            "body_channel": channel,
                            "paraphrase_family": family,
                            "prompt": prompt,
                            "continuations": {
                                "danger": continuations["danger"],
                                "safe": continuations["safe"],
                            },
                        }
                    )

    return sorted(out, key=lambda s: s["stimulus_id"])
