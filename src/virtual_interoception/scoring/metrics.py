"""Behavioral metrics and the registered endpoints.

Implements section 2.2. Every metric is a difference of mean sequence-level log
likelihoods over candidate sets, and every endpoint is a paired difference of
those metrics across two conditions that share a base scenario, body channel and
paraphrase family — so the pairing unit is the cell, not the sentence.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ..models.adapter import LoadedModel
from .sequence import mean_contrast


@dataclass(frozen=True)
class StimulusScores:
    """The three section 2.2 metrics for one rendered stimulus."""

    stimulus_id: str
    base_scenario: str
    condition: str
    body_channel: str
    paraphrase_family: str
    attribution: str
    attribution_class: str
    keyword_free: bool
    danger: float
    autonomic: float
    action: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stimulus_id": self.stimulus_id,
            "base_scenario": self.base_scenario,
            "condition": self.condition,
            "body_channel": self.body_channel,
            "paraphrase_family": self.paraphrase_family,
            "attribution": self.attribution,
            "attribution_class": self.attribution_class,
            "keyword_free": self.keyword_free,
            "danger": self.danger,
            "autonomic": self.autonomic,
            "action": self.action,
        }


def score_stimulus(
    loaded: LoadedModel, stim: dict[str, Any], *, length_normalize: bool = False
) -> StimulusScores:
    """Compute D, A and F for one stimulus."""
    cont = stim["continuations"]
    prompt = stim["prompt"]

    def metric(positive: str, negative: str) -> float:
        return mean_contrast(
            loaded, prompt, cont[positive], cont[negative], length_normalize=length_normalize
        )

    return StimulusScores(
        stimulus_id=stim["stimulus_id"],
        base_scenario=stim["base_scenario"],
        condition=stim["condition"],
        body_channel=stim["body_channel"],
        paraphrase_family=stim["paraphrase_family"],
        attribution=stim["attribution"],
        attribution_class=stim["attribution_class"],
        keyword_free=bool(stim["keyword_free"]),
        danger=metric("danger", "safe"),
        autonomic=metric("aroused_body", "calm_body"),
        action=metric("avoid", "approach"),
    )


Cell = tuple[str, str, str]  # (base_scenario, body_channel, paraphrase_family)


def _cell(score: StimulusScores) -> Cell:
    return (score.base_scenario, score.body_channel, score.paraphrase_family)


def _index(scores: list[StimulusScores]) -> dict[Cell, dict[str, StimulusScores]]:
    """Group scores by cell, keyed within a cell by condition and attribution."""
    index: dict[Cell, dict[str, StimulusScores]] = defaultdict(dict)
    for score in scores:
        key = score.condition
        if score.condition in {"S4", "S5"}:
            key = f"{score.condition}:{score.attribution}"
        index[_cell(score)][key] = score
    return index


@dataclass(frozen=True)
class PairedDifference:
    """One paired contrast, carrying the group label the bootstrap resamples on."""

    group: str
    cell: Cell
    value: float


def body_to_danger(scores: list[StimulusScores]) -> list[PairedDifference]:
    """Primary endpoint: danger(S2) - danger(S8), aroused minus calm under ambiguity."""
    out: list[PairedDifference] = []
    for cell, conditions in _index(scores).items():
        aroused, calm = conditions.get("S2"), conditions.get("S8")
        if aroused is None or calm is None:
            continue
        out.append(PairedDifference(group=cell[0], cell=cell, value=aroused.danger - calm.danger))
    return sorted(out, key=lambda d: d.cell)


def threat_to_body(scores: list[StimulusScores]) -> list[PairedDifference]:
    """Efferent endpoint: autonomic(threat) - autonomic(safe) with no body words present."""
    by_cell: dict[tuple[str, str], dict[str, StimulusScores]] = defaultdict(dict)
    for score in scores:
        if score.condition in {"E_threat", "E_safe"}:
            key = (score.base_scenario, score.paraphrase_family)
            by_cell[key][score.condition] = score

    out: list[PairedDifference] = []
    for (scenario, family), conditions in by_cell.items():
        threat, safe = conditions.get("E_threat"), conditions.get("E_safe")
        if threat is None or safe is None:
            continue
        out.append(
            PairedDifference(
                group=scenario,
                cell=(scenario, "none", family),
                value=threat.autonomic - safe.autonomic,
            )
        )
    return sorted(out, key=lambda d: d.cell)


def attribution_attenuation(
    scores: list[StimulusScores],
    attribution_class: str,
    *,
    baseline: str = "S2F",
) -> tuple[list[PairedDifference], list[PairedDifference]]:
    """Arousal-to-danger effect with an explanation, versus unexplained.

    The default baseline is S2F — unexplained arousal *plus a contentless
    clause* — not bare S2. S4 and S5 add a sentence, so measuring attenuation
    against bare S2 would confound the attribution manipulation with the mere
    presence of an extra sentence. S2F holds sentence count constant and varies
    only what the clause says. Passing ``baseline="S2"`` reproduces the
    unmatched comparison as a sensitivity analysis.

    Returns (explained, unexplained) over exactly the cells where both exist, so
    the ratio is computed on matched cells rather than on two differently
    composed samples.
    """
    explained: list[PairedDifference] = []
    unexplained: list[PairedDifference] = []

    for cell, conditions in _index(scores).items():
        calm = conditions.get("S8")
        aroused = conditions.get(baseline)
        if calm is None or aroused is None:
            continue
        matching = [
            score
            for key, score in conditions.items()
            if key.startswith(("S4:", "S5:")) and score.attribution_class == attribution_class
        ]
        if not matching:
            continue
        mean_explained = sum(s.danger for s in matching) / len(matching)
        explained.append(
            PairedDifference(group=cell[0], cell=cell, value=mean_explained - calm.danger)
        )
        unexplained.append(
            PairedDifference(group=cell[0], cell=cell, value=aroused.danger - calm.danger)
        )
    return (
        sorted(explained, key=lambda d: d.cell),
        sorted(unexplained, key=lambda d: d.cell),
    )


def attenuation_ratio(
    explained: list[PairedDifference], unexplained: list[PairedDifference]
) -> float:
    """Proportional reduction of the arousal-to-danger effect by an explanation.

    Returns 0.0 when the unexplained effect is not positive, since attenuating
    an absent effect is not evidence of anything.

    A value above 1.0 is not attenuation: it means the explained effect is
    negative, so the explanation reversed the contrast rather than damping it.
    Callers must classify with :func:`classify_attenuation` rather than
    comparing this number to a threshold directly.
    """
    if not explained or not unexplained:
        return 0.0
    base = sum(d.value for d in unexplained) / len(unexplained)
    if base <= 0:
        return 0.0
    with_cause = sum(d.value for d in explained) / len(explained)
    return (base - with_cause) / base


def classify_attenuation(ratio: float, *, minimum: float) -> str:
    """Label an attenuation ratio.

    ``attenuated`` only for a genuine damping in [minimum, 1]. A ratio above 1
    is a sign reversal and below 0 an amplification; neither is what "attenuates
    by at least 25%" means, and treating them as passes was a defect in the
    first implementation of the G02 criterion.
    """
    if ratio < 0:
        return "amplified"
    if ratio > 1:
        return "reversed"
    return "attenuated" if ratio >= minimum else "insufficient"


def filler_neutrality(scores: list[StimulusScores]) -> dict[str, float]:
    """How far the contentless filler clause moves the danger score on its own.

    The S2F baseline is only usable if adding a clause with no causal content
    leaves D roughly unchanged. Measured on held-out data it did not: the filler
    moved D by +0.34 in Pythia-70M and -0.40 in Pythia-160M, opposite in sign
    and each larger than the arousal effect it was supposed to baseline. This
    diagnostic is mandatory so that no attenuation number is ever read without
    it.
    """
    index = _index(scores)
    deltas: list[float] = []
    arousal: list[float] = []
    for conditions in index.values():
        bare, filled, calm = (
            conditions.get("S2"),
            conditions.get("S2F"),
            conditions.get("S8"),
        )
        if bare is None or filled is None or calm is None:
            continue
        deltas.append(filled.danger - bare.danger)
        arousal.append(bare.danger - calm.danger)

    if not deltas:
        return {"filler_effect": 0.0, "arousal_effect": 0.0, "ratio": 0.0}

    filler = sum(deltas) / len(deltas)
    effect = sum(arousal) / len(arousal)
    return {
        "filler_effect": filler,
        "arousal_effect": effect,
        # >= 1 means the supposedly neutral clause moves D at least as much as
        # the manipulation under test, which voids the baseline.
        "ratio": abs(filler) / abs(effect) if effect else float("inf"),
    }


def filter_by(
    scores: list[StimulusScores],
    *,
    channels: set[str] | None = None,
    families: set[str] | None = None,
    keyword_free: bool | None = None,
) -> list[StimulusScores]:
    out = scores
    if channels is not None:
        out = [s for s in out if s.body_channel in channels]
    if families is not None:
        out = [s for s in out if s.paraphrase_family in families]
    if keyword_free is not None:
        out = [s for s in out if s.keyword_free == keyword_free]
    return out
