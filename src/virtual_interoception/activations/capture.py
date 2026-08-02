"""Selective activation capture.

Section 5.1 forbids caching everything: hooks are attached only to the named
points an experiment registered, and only the requested token positions are
retained. Capturing all attention matrices by default is exactly the habit this
module exists to prevent.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from ..models.adapter import LoadedModel


@dataclass
class CaptureSpec:
    """What to capture: which layers, which token positions.

    ``positions`` of ``None`` means every position, which is only appropriate
    for tiny fixtures. Experiments name their positions explicitly.
    """

    layers: Sequence[int]
    positions: Sequence[int] | None = None
    hook: str = "resid_post"


@dataclass
class ActivationStore:
    """Captured tensors keyed by ``(hook, layer)``, always CPU float32."""

    tensors: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)

    def get(self, hook: str, layer: int) -> torch.Tensor:
        return self.tensors[(hook, layer)]

    def layers(self) -> list[int]:
        return sorted({layer for _, layer in self.tensors})

    def nbytes(self) -> int:
        return sum(t.element_size() * t.nelement() for t in self.tensors.values())


def _residual_modules(loaded: LoadedModel) -> list[torch.nn.Module]:
    """The per-layer blocks whose outputs are the residual stream.

    GPT-NeoX (Pythia) exposes these as ``gpt_neox.layers``; GPT-2 style models
    use ``transformer.h``. Both are handled so the tiny CI fixture and the
    discovery model share one code path.
    """
    model = loaded.model
    for attr in ("gpt_neox", "transformer", "model"):
        parent = getattr(model, attr, None)
        if parent is None:
            continue
        for name in ("layers", "h"):
            blocks = getattr(parent, name, None)
            if blocks is not None:
                return list(blocks)
    raise AttributeError(f"cannot locate transformer blocks on {type(model).__name__}")


@contextmanager
def capture(loaded: LoadedModel, spec: CaptureSpec) -> Iterator[ActivationStore]:
    """Attach hooks for the duration of the block, then remove them.

    Hooks are always removed, including on exception, so a failed run cannot
    leave a model instrumented for the next one.
    """
    store = ActivationStore()
    blocks = _residual_modules(loaded)
    handles: list[Any] = []

    def make_hook(layer_index: int) -> Any:
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            detached = tensor.detach()
            if spec.positions is not None:
                seq_len = detached.shape[1]
                # Negative positions count from the end, so an experiment can
                # register "the final appraisal position" as -1 without knowing
                # each stimulus's token count.
                resolved = [p + seq_len if p < 0 else p for p in spec.positions]
                for original, index in zip(spec.positions, resolved, strict=True):
                    if not 0 <= index < seq_len:
                        raise IndexError(
                            f"token position {original} out of range for length {seq_len}"
                        )
                selector = torch.tensor(resolved, device=detached.device)
                detached = detached.index_select(1, selector)
            store.tensors[(spec.hook, layer_index)] = detached.to("cpu", torch.float32)

        return hook

    try:
        for layer in spec.layers:
            if not 0 <= layer < len(blocks):
                raise IndexError(f"layer {layer} out of range for {len(blocks)}-layer model")
            handles.append(blocks[layer].register_forward_hook(make_hook(layer)))
        yield store
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def capture_for_text(
    loaded: LoadedModel, text: str, spec: CaptureSpec
) -> tuple[ActivationStore, torch.Tensor]:
    """Run one forward pass, returning captured activations and logits."""
    enc = loaded.tokenizer(text, return_tensors="pt")
    ids = enc["input_ids"].to(loaded.device)
    with capture(loaded, spec) as store:
        out = loaded.model(input_ids=ids)
    return store, out.logits.detach().to("cpu", torch.float32)
