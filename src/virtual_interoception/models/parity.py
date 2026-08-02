"""Numerical parity between computation paths.

Two paths must be pinned together before either is trusted: Hugging Face against
TransformerLens (so a Milestone 3+ mechanistic result describes the same
computation the Milestone 2 behavioral result was measured on), and MPS against
the CPU reference (so acceleration cannot silently change a number).

Tolerances are read from ``configs/gates/tolerances.yaml`` rather than written
into assertions, so that loosening one is a reviewable commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class ParityTolerance:
    max_relative_logit_gap: float
    max_logprob_gap: float
    require_argmax_agreement: bool

    @classmethod
    def load(cls, section: str, path: str | Path) -> ParityTolerance:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        cfg = data[section]
        return cls(
            max_relative_logit_gap=float(cfg["max_relative_logit_gap"]),
            max_logprob_gap=float(cfg["max_logprob_gap"]),
            require_argmax_agreement=bool(cfg["require_argmax_agreement"]),
        )


@dataclass(frozen=True)
class ParityResult:
    """Measured divergence, recorded in the run manifest whichever way it goes."""

    max_absolute_logit_gap: float
    logit_scale: float
    max_relative_logit_gap: float
    max_logprob_gap: float
    argmax_agreement: float
    n_positions: int

    def passes(self, tol: ParityTolerance) -> bool:
        if tol.require_argmax_agreement and self.argmax_agreement < 1.0:
            return False
        return (
            self.max_relative_logit_gap <= tol.max_relative_logit_gap
            and self.max_logprob_gap <= tol.max_logprob_gap
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_absolute_logit_gap": self.max_absolute_logit_gap,
            "logit_scale": self.logit_scale,
            "max_relative_logit_gap": self.max_relative_logit_gap,
            "max_logprob_gap": self.max_logprob_gap,
            "argmax_agreement": self.argmax_agreement,
            "n_positions": self.n_positions,
        }


def compare_logits(reference: torch.Tensor, candidate: torch.Tensor) -> ParityResult:
    """Compare two logit tensors on the axes that matter for this project.

    The relative gap is normalized by the reference logit scale because an
    absolute bound is uninterpretable across models — Pythia's logits run near
    1e3, so a 1e-3 absolute gap is a 1e-6 relative one.
    """
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {candidate.shape}")

    ref = reference.to("cpu", torch.float32)
    cand = candidate.to("cpu", torch.float32)

    absolute = float((ref - cand).abs().max())
    scale = float(ref.abs().max())
    relative = absolute / scale if scale > 0 else absolute

    logprob_gap = float(
        (torch.log_softmax(ref, dim=-1) - torch.log_softmax(cand, dim=-1)).abs().max()
    )
    agreement = float((ref.argmax(-1) == cand.argmax(-1)).to(torch.float32).mean())

    return ParityResult(
        max_absolute_logit_gap=absolute,
        logit_scale=scale,
        max_relative_logit_gap=relative,
        max_logprob_gap=logprob_gap,
        argmax_agreement=agreement,
        n_positions=int(ref.shape[1]) if ref.dim() >= 2 else 1,
    )
