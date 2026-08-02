"""Model adapters.

A Hugging Face adapter is the reference implementation; a TransformerLens
bridge is available for interpretability work from Milestone 3 onward. The
logits reference test in ``tests/integration`` pins the two together so that a
mechanistic result obtained through TransformerLens describes the same
computation the behavioral result was measured on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import ModelConfig
from ..determinism import torch_dtype


@dataclass
class LoadedModel:
    """A pinned model plus the metadata the manifest needs."""

    model: Any
    tokenizer: Any
    model_id: str
    model_revision: str
    tokenizer_revision: str
    device: str
    dtype: str

    @property
    def n_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def d_model(self) -> int:
        return int(self.model.config.hidden_size)


def load_hf_model(config: ModelConfig, *, device: str | None = None) -> LoadedModel:
    """Load a pinned Hugging Face causal LM in eval mode.

    Revisions are passed explicitly rather than defaulting to ``main`` so the
    manifest's recorded revision is the one that actually produced the numbers.
    """
    resolved_device = device or config.device
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.tokenizer_revision)
    # Annotated Any: transformers' decorated `.to()` confuses the type checker.
    model: Any = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        dtype=torch_dtype(config.dtype),
    )
    model.eval()
    model.to(resolved_device)
    for param in model.parameters():
        param.requires_grad_(False)
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_id=config.model_id,
        model_revision=config.model_revision,
        tokenizer_revision=config.tokenizer_revision,
        device=resolved_device,
        dtype=config.dtype,
    )


def load_tlens_model(config: ModelConfig, *, device: str | None = None) -> Any:
    """Load the TransformerLens view of the same pinned checkpoint."""
    from transformer_lens import HookedTransformer

    resolved_device = device or config.device
    return HookedTransformer.from_pretrained_no_processing(
        config.model_id,
        device=resolved_device,
        dtype=torch_dtype(config.dtype),
    )


@torch.no_grad()
def logits_for(loaded: LoadedModel, text: str) -> torch.Tensor:
    """Full-sequence logits for one string, on CPU float32 for comparison."""
    enc = loaded.tokenizer(text, return_tensors="pt")
    ids = enc["input_ids"].to(loaded.device)
    out = loaded.model(input_ids=ids)
    return out.logits.detach().to("cpu", torch.float32)
