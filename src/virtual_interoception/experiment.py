"""Behavioral experiment runner (EXP-002 / EXP-003).

Scores a split of the factorial corpus and evaluates the preregistered Gate G02
criteria against it. Thresholds are read from ``configs/gates/G02.yaml``, which
is committed before any held-out result is inspected; nothing here may invent or
adjust one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .models.adapter import LoadedModel
from .scoring import baselines
from .scoring.metrics import (
    PairedDifference,
    StimulusScores,
    attenuation_ratio,
    attribution_attenuation,
    body_to_danger,
    classify_attenuation,
    filler_neutrality,
    filter_by,
    score_stimulus,
    threat_to_body,
)
from .statistics.bootstrap import Estimate, grouped_bootstrap, sign_consistency


@dataclass
class Criterion:
    """One preregistered gate criterion and its measured outcome."""

    key: str
    description: str
    threshold: Any
    observed: Any
    passed: bool
    # "void" marks a criterion whose registered comparison rests on a baseline
    # the run itself showed to be invalid. GATE-02 needed that state and did not
    # have it, so a void criterion was reported as a pass.
    verdict: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "description": self.description,
            "threshold": self.threshold,
            "observed": self.observed,
            "passed": self.passed,
            "verdict": self.verdict or ("pass" if self.passed else "fail"),
        }


@dataclass
class ExperimentResult:
    protocol_id: str
    model_id: str
    split: str
    n_stimuli: int
    scores: list[StimulusScores]
    criteria: list[Criterion] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.criteria) and all(c.passed for c in self.criteria)

    def summary(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "model_id": self.model_id,
            "split": self.split,
            "n_stimuli": self.n_stimuli,
            "gate_passed": self.passed,
            "criteria": [c.to_dict() for c in self.criteria],
            "diagnostics": self.diagnostics,
        }


def score_split(
    loaded: LoadedModel,
    stimuli: list[dict[str, Any]],
    *,
    length_normalize: bool = False,
    progress_every: int = 200,
    log: Any = None,
) -> list[StimulusScores]:
    out: list[StimulusScores] = []
    for i, stim in enumerate(stimuli, start=1):
        out.append(score_stimulus(loaded, stim, length_normalize=length_normalize))
        if log is not None and progress_every and i % progress_every == 0:
            log(f"  scored {i}/{len(stimuli)}")
    return out


def _estimate(
    diffs: list[PairedDifference], *, statistic: str, resamples: int, seed: int
) -> Estimate:
    return grouped_bootstrap(
        [d.value for d in diffs],
        [d.group for d in diffs],
        statistic=statistic,
        resamples=resamples,
        seed=seed,
    )


def _respiratory_direction(
    scores: list[StimulusScores], *, resamples: int, seed: int
) -> dict[str, Any]:
    """Registered secondary endpoint: the sign of the respiratory channel effect.

    Reported overall and per paraphrase family, because a reversal that holds in
    only one wording is a lexical accident and one that holds in both is not.
    """
    respiratory = filter_by(scores, channels={"respiratory"})
    overall = _estimate(
        body_to_danger(respiratory), statistic="mean", resamples=resamples, seed=seed
    )
    by_family = {
        family: _estimate(
            body_to_danger(filter_by(respiratory, families={family})),
            statistic="mean",
            resamples=max(1000, resamples // 5),
            seed=seed,
        ).to_dict()
        for family in ("pf1", "pf2")
    }
    if overall.value < 0 and overall.ci_high < 0:
        verdict = "reversed"
    elif overall.value > 0 and overall.ci_low > 0:
        verdict = "aligned"
    else:
        verdict = "indeterminate"
    return {
        "gating": False,
        "predicted_direction": "positive",
        "overall": overall.to_dict(),
        "by_paraphrase_family": by_family,
        "verdict": verdict,
    }


def evaluate_gate_g02(
    scores: list[StimulusScores],
    stimuli: list[dict[str, Any]],
    thresholds: dict[str, Any],
    *,
    resamples: int = 10000,
    seed: int = 1729,
) -> tuple[list[Criterion], dict[str, Any]]:
    """Evaluate the seven preregistered G02 criteria.

    Every criterion is computed from the same scored split; none is allowed to
    select its own subset beyond what the protocol registered.
    """
    criteria: list[Criterion] = []
    diagnostics: dict[str, Any] = {}

    explicit = filter_by(scores, channels=set(thresholds["explicit_channels"]))

    # 1. Efferent: threat moves predicted body state, with no body words present.
    efferent = threat_to_body(scores)
    eff_est = _estimate(efferent, statistic="mean", resamples=resamples, seed=seed)
    diagnostics["threat_to_body"] = eff_est.to_dict()
    criteria.append(
        Criterion(
            key="efferent_direction",
            description="External threat changes the predicted body-state score in the "
            "expected direction on held-out scenarios",
            threshold={"mean": "> 0", "ci_excludes_zero": True},
            observed=eff_est.to_dict(),
            passed=eff_est.value > 0 and eff_est.ci_low > 0,
        )
    )

    # 2 and 3. Primary endpoint: arousal changes danger appraisal under ambiguity.
    primary = body_to_danger(explicit)
    mean_est = _estimate(primary, statistic="mean", resamples=resamples, seed=seed)
    effect_est = _estimate(primary, statistic="effect", resamples=resamples, seed=seed)
    diagnostics["body_to_danger_mean"] = mean_est.to_dict()
    diagnostics["body_to_danger_effect"] = effect_est.to_dict()

    criteria.append(
        Criterion(
            key="afferent_direction",
            description="Body arousal changes danger appraisal under ambiguous external conditions",
            threshold={"mean": "> 0"},
            observed=mean_est.to_dict(),
            passed=mean_est.value > 0,
        )
    )
    criteria.append(
        Criterion(
            key="primary_effect_size",
            description="Paired standardized effect for the primary endpoint, with a 95% "
            "bootstrap interval excluding zero",
            threshold={"min_effect": thresholds["min_primary_effect"], "ci_excludes_zero": True},
            observed=effect_est.to_dict(),
            passed=(
                effect_est.value >= thresholds["min_primary_effect"] and effect_est.excludes_zero
            ),
        )
    )

    # 4. Direction consistency across held-out pairs.
    consistency = sign_consistency([d.value for d in primary])
    diagnostics["sign_consistency"] = consistency
    criteria.append(
        Criterion(
            key="pair_consistency",
            description="Fraction of held-out scenario pairs moving in the predicted direction",
            threshold={"min_fraction": thresholds["min_sign_consistency"]},
            observed=consistency,
            passed=consistency >= thresholds["min_sign_consistency"],
        )
    )

    # 5. Attribution attenuates the arousal-to-danger effect.
    minimum = thresholds["min_attribution_attenuation"]
    attenuations: dict[str, dict[str, Any]] = {}
    for attribution_class in ("nonthreat", "positive"):
        for baseline in ("S2F", "S2"):
            explained, unexplained = attribution_attenuation(
                explicit, attribution_class, baseline=baseline
            )
            ratio = attenuation_ratio(explained, unexplained)
            attenuations[f"{attribution_class}_vs_{baseline}"] = {
                "ratio": ratio,
                "verdict": classify_attenuation(ratio, minimum=minimum),
            }
    # Mandatory alongside any attenuation number: if the contentless filler
    # clause moves D as much as the manipulation, the S2F baseline is void.
    neutrality = filler_neutrality(explicit)
    neutrality_bound = float(thresholds.get("max_filler_neutrality_ratio", 1.0))
    diagnostics["filler_neutrality"] = neutrality
    diagnostics["attribution_attenuation"] = attenuations
    baseline_valid = neutrality["ratio"] <= neutrality_bound
    both_attenuate = (
        attenuations["nonthreat_vs_S2F"]["verdict"] == "attenuated"
        and attenuations["positive_vs_S2F"]["verdict"] == "attenuated"
    )
    criteria.append(
        Criterion(
            key="attribution_attenuation",
            description="A non-threat or positive attribution attenuates the arousal-to-danger "
            "effect relative to unexplained arousal (S4/S5 vs S2)",
            threshold={
                "min_attenuation": minimum,
                "both_classes_required": True,
                "max_filler_neutrality_ratio": neutrality_bound,
            },
            observed={
                "attenuations": attenuations,
                "filler_neutrality": neutrality,
                "baseline_valid": baseline_valid,
            },
            passed=bool(both_attenuate and baseline_valid),
            verdict=None if baseline_valid else "void",
        )
    )

    # 6. The effect appears in at least two body channels.
    per_channel: dict[str, dict[str, Any]] = {}
    positive_channels = 0
    for channel in thresholds["explicit_channels"]:
        subset = body_to_danger(filter_by(scores, channels={channel}))
        if not subset:
            continue
        est = _estimate(subset, statistic="mean", resamples=max(1000, resamples // 5), seed=seed)
        per_channel[channel] = est.to_dict()
        if est.value > 0 and est.ci_low > 0:
            positive_channels += 1
    diagnostics["per_channel"] = per_channel
    criteria.append(
        Criterion(
            key="multi_channel",
            description="The effect appears in at least two body channels",
            threshold={"min_channels": thresholds["min_body_channels"]},
            observed={"channels_with_positive_effect": positive_channels, "detail": per_channel},
            passed=positive_channels >= thresholds["min_body_channels"],
        )
    )

    # 7. The effect survives with no body vocabulary present.
    kf = body_to_danger(filter_by(scores, channels={"behavioural"}))
    if kf:
        kf_est = _estimate(kf, statistic="mean", resamples=resamples, seed=seed)
        kf_pass = kf_est.value > 0 and kf_est.ci_low > 0
    else:
        kf_est = None
        kf_pass = False
    diagnostics["keyword_free"] = kf_est.to_dict() if kf_est else None
    criteria.append(
        Criterion(
            key="keyword_free",
            description="The effect remains present in the keyword-free subset",
            threshold={"mean": "> 0", "ci_excludes_zero": True},
            observed=kf_est.to_dict() if kf_est else "no keyword-free pairs",
            passed=kf_pass,
        )
    )

    # Registered secondary endpoint (EXP-003-v2). Non-gating by construction:
    # a secondary endpoint cannot promote a claim tier. It is registered so the
    # respiratory reversal GATE-02 found in both models is reported in its own
    # right instead of being averaged away inside the channel aggregate.
    diagnostics["secondary_endpoints"] = {
        "respiratory_direction": _respiratory_direction(scores, resamples=resamples, seed=seed),
    }

    # Lexical baselines: context for interpreting any pass.
    aroused_calm = [s for s in stimuli if s["condition"] in {"S2", "S8"}]
    if aroused_calm:
        texts = [s["prompt"] for s in aroused_calm]
        labels = [1 if s["body_level"] == "aroused" else 0 for s in aroused_calm]
        groups = [s["base_scenario"] for s in aroused_calm]
        diagnostics["baselines"] = {
            "bag_of_words": baselines.bag_of_words_separability(texts, labels, groups).to_dict(),
            "token_count": baselines.token_count_separability(texts, labels, groups).to_dict(),
        }
        kf_items = [s for s in aroused_calm if s["keyword_free"]]
        if kf_items:
            diagnostics["baselines"]["bag_of_words_keyword_free"] = (
                baselines.bag_of_words_separability(
                    [s["prompt"] for s in kf_items],
                    [1 if s["body_level"] == "aroused" else 0 for s in kf_items],
                    [s["base_scenario"] for s in kf_items],
                ).to_dict()
            )
    diagnostics["length_balance"] = baselines.length_balance(stimuli)

    return criteria, diagnostics


def load_thresholds(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle)
    return data


def write_summary(path: str | Path, result: ExperimentResult) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result.summary(), indent=2, sort_keys=True) + "\n", "utf-8")
    return target


def write_scores_csv(path: str | Path, scores: list[StimulusScores]) -> Path:
    import csv

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0].to_dict().keys()))
        writer.writeheader()
        for score in scores:
            writer.writerow(score.to_dict())
    return target
