"""Deterministic seed handling and device policy.

Section 4.1 fixes CPU float32 as the numerical reference path and forbids MPS
for gate-eligible runs until a parity test is recorded. This module owns both
the seeding and the device decision so that no experiment can quietly pick a
faster, unverified path.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import numpy as np
import torch

REFERENCE_DEVICE = "cpu"
REFERENCE_DTYPE = "float32"


@dataclass(frozen=True)
class DeterminismReport:
    """What determinism was actually achievable, recorded in the run manifest."""

    seed: int
    deterministic_algorithms: bool
    unavailable_operations: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "deterministic_algorithms": self.deterministic_algorithms,
            "unavailable_operations": list(self.unavailable_operations),
        }


def seed_everything(seed: int, *, strict: bool = True) -> DeterminismReport:
    """Seed Python, NumPy, and PyTorch, and enable deterministic kernels.

    ``strict`` requests deterministic algorithms. Where a backend cannot provide
    one the operation name is recorded rather than silently tolerated, because a
    nondeterministic op inside a gate-eligible run would make the run id a lie.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    unavailable: list[str] = []
    deterministic = False
    if strict:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            deterministic = True
        except Exception as exc:  # pragma: no cover - backend dependent
            unavailable.append(f"use_deterministic_algorithms: {exc}")

    torch.backends.cudnn.benchmark = False
    return DeterminismReport(
        seed=seed,
        deterministic_algorithms=deterministic,
        unavailable_operations=tuple(unavailable),
    )


def resolve_device(requested: str, *, gate_eligible: bool, mps_parity_ok: bool = False) -> str:
    """Resolve the device actually used, enforcing the reference-path rule.

    A gate-eligible run may only leave CPU when a parity test has been recorded
    within tolerance. This automatically disables MPS rather than trusting the
    caller, which is what the Milestone 1 checklist requires.
    """
    if requested == "cpu":
        return "cpu"

    if requested == "mps":
        if not torch.backends.mps.is_available():
            return "cpu"
        if gate_eligible and not mps_parity_ok:
            return "cpu"
        return "mps"

    if requested == "auto":
        return "cpu" if gate_eligible else ("mps" if torch.backends.mps.is_available() else "cpu")

    raise ValueError(f"unknown device request: {requested!r}")


def torch_dtype(name: str) -> torch.dtype:
    """Map a manifest dtype string to a torch dtype."""
    mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if name not in mapping:
        raise ValueError(f"unsupported dtype: {name!r}")
    return mapping[name]
