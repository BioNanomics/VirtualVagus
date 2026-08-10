"""Typed configuration loading.

Configs are YAML on disk and validated Pydantic models in memory. Every config
carries its own content hash, which feeds the run identifier, so an unrecorded
edit to a config cannot masquerade as the same run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    dataset: DatasetConfig
    # A protocol pins either one model inline, or several by config name when it
    # registers a scale trend. Exactly one form is allowed, so "which model
    # produced this number" is never ambiguous.
    model: ModelConfig | None = None
    models: list[str] = Field(default_factory=list)
    gate_thresholds: str = "configs/gates/G02.yaml"
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    seed: int = 1729
    batch_size: int = 1
    max_sequence_tokens: int = 256
    gate_eligible: bool = True
    bootstrap_resamples: int = 10000

    @model_validator(mode="after")
    def _exactly_one_model_form(self) -> ExperimentConfig:
        if (self.model is None) == (not self.models):
            raise ValueError("an experiment registers either `model` or `models`, not both")
        return self

    @property
    def protocol_id(self) -> str:
        """The frozen protocol identity recorded in every manifest."""
        return f"{self.experiment_id}-{self.protocol_version}"

    def resolve_model(
        self, name: str | None, models_dir: str | Path
    ) -> tuple[ModelConfig, dict[str, Any] | None, str]:
        """Pick the pinned model to run, with its raw config and its key.

        The raw config is returned so a multi-model run can fold it into the
        config hash: two models under one protocol must not share a run id.
        """
        if self.model is not None:
            if name is not None:
                raise ValueError(f"{self.protocol_id} pins one model; --model is not accepted")
            return self.model, None, self.model.model_id.split("/")[-1]
        if name is None:
            raise ValueError(f"{self.protocol_id} registers {self.models}; pass --model")
        if name not in self.models:
            raise ValueError(f"{name!r} is not registered by {self.protocol_id}: {self.models}")
        raw = load_yaml(Path(models_dir) / f"{name}.yaml")
        return ModelConfig.model_validate(raw), raw, name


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
