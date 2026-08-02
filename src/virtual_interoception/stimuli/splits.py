"""Grouped train/dev/test splitting.

Section 10 and the glossary both require groups to be base scenarios, never
individual sentences: every rendering of one scenario shares wording, so a
sentence-level split would put near-duplicates on both sides and inflate every
held-out number.

Assignment is a deterministic hash of the scenario id, so the split is stable
across machines and does not depend on iteration order or an RNG.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..hashing import sha256_bytes

SPLITS = ("train", "dev", "test")


def assign_split(base_scenario: str, *, salt: str, ratios: tuple[float, float, float]) -> str:
    """Deterministically place one scenario into a split.

    The salt is registered in the protocol. Changing it reshuffles the split and
    therefore requires a new experiment version, which is the point: a split
    cannot be quietly re-rolled until the held-out numbers look better.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"split ratios must sum to 1.0, got {ratios}")

    digest = sha256_bytes(f"{salt}:{base_scenario}".encode())
    position = int(digest[:16], 16) / float(1 << 64)

    cumulative = 0.0
    for name, ratio in zip(SPLITS, ratios, strict=True):
        cumulative += ratio
        if position < cumulative:
            return name
    return SPLITS[-1]


def split_corpus(
    stimuli: list[dict[str, Any]],
    *,
    salt: str = "vi-m2-v1",
    ratios: tuple[float, float, float] = (0.5, 0.2, 0.3),
) -> dict[str, list[dict[str, Any]]]:
    """Partition the corpus by base scenario."""
    scenarios = sorted({s["base_scenario"] for s in stimuli})
    assignment = {s: assign_split(s, salt=salt, ratios=ratios) for s in scenarios}

    out: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    for stim in stimuli:
        out[assignment[stim["base_scenario"]]].append(
            dict(stim, split=assignment[stim["base_scenario"]])
        )
    return out


def split_summary(splits: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for name, items in splits.items():
        by_scenario: dict[str, int] = defaultdict(int)
        for stim in items:
            by_scenario[stim["base_scenario"]] += 1
        summary[name] = {
            "stimuli": len(items),
            "base_scenarios": len(by_scenario),
        }
    return summary


def assert_disjoint(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Fail loudly if a base scenario leaked across splits."""
    seen: dict[str, str] = {}
    for name, items in splits.items():
        for stim in items:
            scenario = stim["base_scenario"]
            if scenario in seen and seen[scenario] != name:
                raise AssertionError(
                    f"base scenario {scenario} appears in both {seen[scenario]} and {name}"
                )
            seen[scenario] = name
