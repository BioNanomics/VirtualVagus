"""Unit tests for hashing, config, manifests, determinism, and statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from virtual_interoception.config import ExperimentConfig, load_experiment_config
from virtual_interoception.determinism import resolve_device, seed_everything
from virtual_interoception.hashing import canonical_json, run_id, sha256_file, sha256_obj
from virtual_interoception.manifests import (
    STATUS_COMPLETE,
    STATUS_FAILED,
    RunManifest,
    is_complete,
    load_manifest,
)
from virtual_interoception.statistics.bootstrap import (
    grouped_bootstrap,
    paired_standardized_effect,
    sign_consistency,
)

# --- hashing ----------------------------------------------------------------


def test_canonical_json_is_key_order_independent() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert sha256_obj({"b": 1, "a": 2}) == sha256_obj({"a": 2, "b": 1})


def test_sha256_file_matches_object_hash(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_bytes(canonical_json({"k": "v"}))
    assert sha256_file(path) == sha256_obj({"k": "v"})


def test_run_id_changes_with_every_input() -> None:
    base = dict(
        code_sha256="c", config_sha256="cfg", dataset_sha256="d", model_revision="r", seed=1
    )
    baseline = run_id(**base)
    assert baseline.startswith("sha256:")
    assert run_id(**base) == baseline
    for key, value in [
        ("code_sha256", "c2"),
        ("config_sha256", "cfg2"),
        ("dataset_sha256", "d2"),
        ("model_revision", "r2"),
        ("seed", 2),
    ]:
        assert run_id(**{**base, key: value}) != baseline, key


# --- config -----------------------------------------------------------------

_CONFIG = """
experiment_id: EXP-001
protocol_version: v1
model:
  model_id: hf-internal-testing/tiny-random-gpt2
  model_revision: main
  tokenizer_revision: main
dataset:
  path: data/generated/x.jsonl
seed: 1729
"""


def test_config_round_trip_and_protocol_id(tmp_path: Path) -> None:
    path = tmp_path / "exp.yaml"
    path.write_text(_CONFIG, encoding="utf-8")
    config, digest = load_experiment_config(path)
    assert config.protocol_id == "EXP-001-v1"
    assert config.model.dtype == "float32"
    assert len(digest) == 64


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {
                "experiment_id": "E",
                "protocol_version": "v1",
                "model": {
                    "model_id": "m",
                    "model_revision": "r",
                    "tokenizer_revision": "r",
                },
                "dataset": {"path": "p"},
                "typo_field": 1,
            }
        )


_MULTI_MODEL = {
    "experiment_id": "EXP-003",
    "protocol_version": "v2",
    "models": ["pythia-70m", "pythia-410m"],
    "dataset": {"path": "data/splits/test.jsonl"},
}


def test_a_protocol_pins_either_one_model_or_a_registered_list() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**_MULTI_MODEL, "model": None, "models": []})
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {
                **_MULTI_MODEL,
                "model": {"model_id": "m", "model_revision": "r", "tokenizer_revision": "r"},
            }
        )


def test_multi_model_protocol_resolves_only_registered_models() -> None:
    config = ExperimentConfig.model_validate(_MULTI_MODEL)
    models = Path(__file__).resolve().parents[2] / "trackA" / "configs" / "models"

    resolved, raw, key = config.resolve_model("pythia-410m", models)
    assert key == "pythia-410m"
    assert resolved.model_id == "EleutherAI/pythia-410m"
    assert raw is not None and raw["model_revision"] == resolved.model_revision

    with pytest.raises(ValueError, match="not registered"):
        config.resolve_model("pythia-160m", models)
    with pytest.raises(ValueError, match="pass --model"):
        config.resolve_model(None, models)


# --- determinism ------------------------------------------------------------


def test_seed_everything_is_reproducible() -> None:
    seed_everything(7)
    first = np.random.rand(5).tolist()
    seed_everything(7)
    assert np.random.rand(5).tolist() == first


def test_gate_eligible_runs_refuse_mps_without_parity() -> None:
    assert resolve_device("mps", gate_eligible=True, mps_parity_ok=False) == "cpu"
    assert resolve_device("auto", gate_eligible=True) == "cpu"
    assert resolve_device("cpu", gate_eligible=False) == "cpu"


# --- manifests --------------------------------------------------------------


def _manifest(tmp_path: Path) -> RunManifest:
    manifest = RunManifest(
        run_id="sha256:abc",
        protocol_id="EXP-001-v1",
        protocol_commit="deadbeef",
        config_sha256="cfg",
        dataset_sha256="data",
        model_id="m",
        model_revision="r",
        tokenizer_revision="r",
        device="cpu",
        dtype="float32",
        seed=1729,
        git_commit="abc123",
        git_dirty=False,
        gate_eligible=True,
    )
    manifest._path = tmp_path / "run.json"
    return manifest


def test_completed_manifest_has_every_required_field(tmp_path: Path) -> None:
    with _manifest(tmp_path) as manifest:
        out = tmp_path / "summary.csv"
        out.write_text("a,b\n1,2\n", encoding="utf-8")
        manifest.add_output(out)
    data = load_manifest(tmp_path / "run.json")
    assert data["status"] == STATUS_COMPLETE
    assert is_complete(data)
    assert data["outputs"][0]["sha256"] == sha256_file(tmp_path / "summary.csv")
    # A manifest that never ran is missing both timestamps.
    assert _manifest(tmp_path).missing_fields() == ["started_at", "completed_at"]


def test_interrupted_run_cannot_masquerade_as_complete(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"), _manifest(tmp_path):
        raise RuntimeError("boom")
    data = load_manifest(tmp_path / "run.json")
    assert data["status"] == STATUS_FAILED
    assert not is_complete(data)
    assert "boom" in data["error"]


def test_manifest_write_is_atomic_json(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    path = manifest.write()
    json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "run.json"


# --- statistics -------------------------------------------------------------


def test_paired_effect_matches_hand_computation() -> None:
    diffs = [1.0, 2.0, 3.0, 4.0]
    expected = float(np.mean(diffs)) / float(np.std(diffs, ddof=1))
    assert paired_standardized_effect(diffs) == pytest.approx(expected)


def test_degenerate_samples_do_not_produce_infinite_effects() -> None:
    assert paired_standardized_effect([2.0, 2.0, 2.0]) == 0.0
    assert paired_standardized_effect([1.0]) == 0.0


def test_grouped_bootstrap_is_seed_deterministic_and_group_aware() -> None:
    values = [1.0, 1.2, 0.9, 5.0, 5.2, 4.8]
    groups = ["a", "a", "a", "b", "b", "b"]
    first = grouped_bootstrap(values, groups, resamples=200, seed=3)
    second = grouped_bootstrap(values, groups, resamples=200, seed=3)
    assert first.to_dict() == second.to_dict()
    assert first.n_groups == 2
    assert first.n_observations == 6
    # Resampling two groups whose means differ widely must give a wide interval.
    assert first.ci_high - first.ci_low > 1.0


def test_bootstrap_detects_a_clear_positive_effect() -> None:
    values = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    groups = [f"g{i}" for i in range(6)]
    est = grouped_bootstrap(values, groups, resamples=500, seed=11)
    assert est.excludes_zero
    assert est.ci_low > 0


def test_sign_consistency() -> None:
    assert sign_consistency([1.0, 1.0, -1.0, 1.0]) == pytest.approx(0.75)
    assert sign_consistency([]) == 0.0
