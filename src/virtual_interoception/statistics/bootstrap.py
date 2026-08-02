"""Grouped bootstrap and paired effect sizes.

Section 10 requires resampling at the base-scenario level, not the sentence
level: sentences within a scenario are not independent, so a sentence-level
interval would be too narrow and would overstate significance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a bootstrap interval."""

    value: float
    ci_low: float
    ci_high: float
    n_groups: int
    n_observations: int

    @property
    def excludes_zero(self) -> bool:
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "value": self.value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_groups": self.n_groups,
            "n_observations": self.n_observations,
            "excludes_zero": self.excludes_zero,
        }


def paired_standardized_effect(differences: Sequence[float] | np.ndarray) -> float:
    """Cohen's d_z: mean paired difference over its standard deviation.

    This is the standardized effect the G02 threshold of 0.30 refers to. A
    constant-difference sample has undefined d_z; it is reported as 0.0 rather
    than infinity so a degenerate run cannot pass a gate.
    """
    arr = np.asarray(differences, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        return 0.0
    return float(arr.mean()) / sd


def grouped_bootstrap(
    values: Sequence[float],
    groups: Sequence[str],
    *,
    statistic: str = "mean",
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 1729,
) -> Estimate:
    """Percentile bootstrap resampling whole groups with replacement.

    ``statistic`` is either ``mean`` or ``effect`` (the standardized paired
    effect). Groups are the base scenarios; every observation belonging to a
    drawn group enters the resample together.
    """
    vals = np.asarray(values, dtype=np.float64)
    grp = np.asarray(groups, dtype=object)
    if vals.shape[0] != grp.shape[0]:
        raise ValueError("values and groups must have equal length")
    if vals.size == 0:
        raise ValueError(
            "cannot bootstrap an empty sample: no paired cells were found for this "
            "contrast, which usually means the split is missing one arm of the pair"
        )

    unique = np.unique(grp)
    index_by_group = {g: np.flatnonzero(grp == g) for g in unique}

    def compute(sample: np.ndarray) -> float:
        if statistic == "mean":
            return float(sample.mean())
        if statistic == "effect":
            return paired_standardized_effect(sample)
        raise ValueError(f"unknown statistic: {statistic!r}")

    point = compute(vals)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    n_groups = unique.shape[0]

    for i in range(resamples):
        picked = np.asarray(rng.integers(0, n_groups, size=n_groups))
        idx = np.concatenate([index_by_group[unique[int(p)]] for p in picked.tolist()])
        draws[i] = compute(vals[idx])

    low, high = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(
        value=point,
        ci_low=float(low),
        ci_high=float(high),
        n_groups=int(n_groups),
        n_observations=int(vals.size),
    )


def sign_consistency(differences: Sequence[float] | np.ndarray, *, positive: bool = True) -> float:
    """Fraction of pairs moving in the predicted direction.

    G02 requires at least 65% of held-out scenario pairs to move the predicted
    way — a distributional check that a single large outlier cannot satisfy.
    """
    arr = np.asarray(differences, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    hits = (arr > 0).sum() if positive else (arr < 0).sum()
    return float(hits) / float(arr.size)
