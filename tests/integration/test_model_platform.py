"""Integration tests against real checkpoints.

These download models. The tiny GPT-NeoX fixture runs on every CI push; the
Pythia tests are marked ``slow`` and run locally and in the reproducibility
workflow.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from virtual_interoception.activations.capture import CaptureSpec, capture_for_text
from virtual_interoception.config import ModelConfig
from virtual_interoception.determinism import seed_everything
from virtual_interoception.models.adapter import load_hf_model, logits_for
from virtual_interoception.models.parity import ParityTolerance, compare_logits
from virtual_interoception.scoring.sequence import contrast, score_continuation

REPO = Path(__file__).resolve().parents[2]
TOLERANCES = REPO / "configs" / "gates" / "tolerances.yaml"
PROMPT = "The quick brown fox jumps over the lazy"
PARITY_TEXTS = (
    PROMPT,
    "She heard footsteps behind her in the empty parking garage and her heart",
    "The capital of France is",
)


def _model_config(name: str) -> ModelConfig:
    with open(REPO / "configs" / "models" / f"{name}.yaml", encoding="utf-8") as handle:
        return ModelConfig.model_validate(yaml.safe_load(handle))


@pytest.fixture(scope="module")
def tiny():
    seed_everything(1729)
    return load_hf_model(_model_config("tiny-fixture"))


# --- determinism and the CPU reference path ---------------------------------


def test_repeated_cpu_runs_are_bit_identical(tiny) -> None:
    """G01: repeated runs from the same commit must produce identical outputs."""
    first = logits_for(tiny, PROMPT)
    second = logits_for(tiny, PROMPT)
    assert torch.equal(first, second)


def test_tokenization_is_stable(tiny) -> None:
    ids_a = tiny.tokenizer(PROMPT)["input_ids"]
    ids_b = tiny.tokenizer(PROMPT)["input_ids"]
    assert ids_a == ids_b
    assert len(ids_a) > 0


def test_reference_path_is_cpu_float32(tiny) -> None:
    assert tiny.device == "cpu"
    assert tiny.dtype == "float32"
    assert logits_for(tiny, PROMPT).dtype is torch.float32


# --- scoring ----------------------------------------------------------------


def test_continuation_scoring_is_a_valid_log_probability(tiny) -> None:
    score = score_continuation(tiny, PROMPT, "dog")
    assert score.n_tokens >= 1
    assert score.logprob_sum < 0.0  # a log probability of a non-certain event
    assert math.isfinite(score.logprob_sum)


def test_score_matches_manual_teacher_forced_computation(tiny) -> None:
    """Guards the off-by-one in the logits/target alignment."""
    prompt, cont = PROMPT, "dog"
    scored = score_continuation(tiny, prompt, cont)

    prompt_ids = tiny.tokenizer(prompt, return_tensors="pt")["input_ids"]
    full_ids = tiny.tokenizer(prompt + " " + cont, return_tensors="pt")["input_ids"]
    n_prompt = prompt_ids.shape[1]
    with torch.no_grad():
        logits = tiny.model(input_ids=full_ids).logits.to(torch.float32)
    total = 0.0
    for pos in range(n_prompt, full_ids.shape[1]):
        lp = torch.log_softmax(logits[0, pos - 1], dim=-1)
        total += float(lp[int(full_ids[0, pos])])
    assert scored.logprob_sum == pytest.approx(total, abs=1e-5)


def test_contrast_is_antisymmetric(tiny) -> None:
    forward = contrast(tiny, PROMPT, "dog", "cat")
    backward = contrast(tiny, PROMPT, "cat", "dog")
    assert forward == pytest.approx(-backward, abs=1e-6)


def test_empty_continuation_is_rejected(tiny) -> None:
    with pytest.raises(ValueError, match="empty"):
        score_continuation(tiny, PROMPT, "")


# --- selective activation capture -------------------------------------------


def test_capture_is_selective_by_layer_and_position(tiny) -> None:
    spec = CaptureSpec(layers=[0], positions=[0, 1])
    store, logits = capture_for_text(tiny, PROMPT, spec)
    assert store.layers() == [0]
    captured = store.get("resid_post", 0)
    assert captured.shape[1] == 2
    assert captured.shape[-1] == tiny.d_model
    assert captured.dtype is torch.float32
    assert logits.shape[0] == 1


def test_capture_removes_hooks_even_on_failure(tiny) -> None:
    with pytest.raises(IndexError):
        capture_for_text(tiny, PROMPT, CaptureSpec(layers=[9999]))
    # A leaked hook would corrupt this subsequent capture.
    store, _ = capture_for_text(tiny, PROMPT, CaptureSpec(layers=[0]))
    assert store.layers() == [0]


def test_capturing_all_positions_costs_more_than_selecting_one(tiny) -> None:
    """Section 5.1: selective capture must actually reduce retained memory."""
    everything, _ = capture_for_text(tiny, PROMPT, CaptureSpec(layers=[0]))
    selective, _ = capture_for_text(tiny, PROMPT, CaptureSpec(layers=[0], positions=[-1]))
    assert selective.nbytes() < everything.nbytes()


# --- MPS parity -------------------------------------------------------------


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_mps_parity_against_cpu_reference(tiny) -> None:
    """Records the parity gap that gates whether MPS may be used at all."""
    tol = ParityTolerance.load("mps_parity", TOLERANCES)
    mps_model = load_hf_model(_model_config("tiny-fixture"), device="mps")
    for text in PARITY_TEXTS:
        result = compare_logits(logits_for(tiny, text), logits_for(mps_model, text))
        assert result.passes(tol), f"MPS parity failed on {text!r}: {result.to_dict()}"


# --- Pythia and the TransformerLens bridge ----------------------------------


@pytest.mark.slow
def test_pythia70m_loads_and_scores() -> None:
    model = load_hf_model(_model_config("pythia-70m"))
    assert model.n_layers == 6
    score = score_continuation(model, "The capital of France is", "Paris")
    assert math.isfinite(score.logprob_sum)


@pytest.mark.slow
def test_transformerlens_logits_match_hugging_face() -> None:
    """The reference test: both adapters must describe the same computation."""
    from virtual_interoception.models.adapter import load_tlens_model

    config = _model_config("pythia-70m")
    hf = load_hf_model(config)
    tl = load_tlens_model(config)

    tol = ParityTolerance.load("adapter_parity", TOLERANCES)
    for text in PARITY_TEXTS:
        ids = hf.tokenizer(text, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            tl_logits = tl(ids).to("cpu", torch.float32)
        result = compare_logits(logits_for(hf, text), tl_logits)
        # The two adapters must rank the vocabulary identically; the residual
        # difference is float32 accumulation order, not a different model.
        assert result.argmax_agreement == 1.0, result.to_dict()
        assert result.passes(tol), f"adapter parity failed on {text!r}: {result.to_dict()}"
