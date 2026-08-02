"""Typed configuration loading.

Configs are YAML on disk and validated Pydantic models in memory. Every config
carries its own content hash, which feeds the run identifier, so an unrecorded
edit to a config cannot masquerade as the same run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .hashing import sha256_obj


class _Strict(BaseModel):
    """Reject unknown keys: a typo in a config must fail, not be ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Strict):
    """A pinned model. Revisions are mandatory — 'main' is not reproducible."""

    model_id: str
    model_revision: str
    tokenizer_revision: str
    dtype: str = "float32"
    device: str = "cpu"


class DatasetConfig(_Strict):
    path: str
    split: str = "test"
    grouping: str = "base_scenario"


class ScoringConfig(_Strict):
    """How continuations are scored.

    ``length_normalize`` divides by continuation token count. It is off by
    default because the primary endpoint is a paired difference over matched
    conditions, where the same continuations are scored under both arms.
    """

    length_normalize: bool = False
    add_leading_space: bool = True


class ExperimentConfig(_Strict):
    experiment_id: str
    protocol_version: str
    model: ModelConfig
    dataset: DatasetConfig
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    seed: int = 1729
    batch_size: int = 1
    max_sequence_tokens: int = 256
    gate_eligible: bool = True
    bootstrap_resamples: int = 10000

    @property
    def protocol_id(self) -> str:
        """The frozen protocol identity recorded in every manifest."""
        return f"{self.experiment_id}-{self.protocol_version}"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"config root must be a mapping: {path}")
    return data


def load_experiment_config(path: str | Path) -> tuple[ExperimentConfig, str]:
    """Load and validate an experiment config, returning it with its hash."""
    raw = load_yaml(path)
    config = ExperimentConfig.model_validate(raw)
    return config, sha256_obj(raw)
