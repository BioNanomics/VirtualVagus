"""Sequence-level continuation scoring.

Section 2.2 requires log likelihood over a whole candidate continuation rather
than a single-token guess, because a one-token probe confounds the measured
construct with tokenizer accidents. Every metric in Milestone 2 is a difference
of two such sums, so this module is the foundation of the primary endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..models.adapter import LoadedModel


@dataclass(frozen=True)
class ContinuationScore:
    """One prompt/continuation pair."""

    logprob_sum: float
    n_tokens: int

    @property
    def logprob_mean(self) -> float:
        return self.logprob_sum / self.n_tokens if self.n_tokens else 0.0

    def value(self, *, length_normalize: bool) -> float:
        return self.logprob_mean if length_normalize else self.logprob_sum


@torch.no_grad()
def score_continuation(
    loaded: LoadedModel,
    prompt: str,
    continuation: str,
    *,
    add_leading_space: bool = True,
) -> ContinuationScore:
    """Total log P(continuation | prompt), summed over continuation tokens.

    The continuation is tokenized *in context* — the prompt and continuation are
    encoded together and the boundary is located by the prompt's token count —
    so that a leading-space merge cannot silently shift which tokens are scored.
    """
    if not continuation.strip():
        # Otherwise the leading space alone tokenizes, and we would silently
        # report the log probability of whitespace as if it were a candidate.
        raise ValueError("continuation is empty, so it has no tokens to score")

    text_continuation = (" " + continuation.lstrip()) if add_leading_space else continuation

    prompt_ids = loaded.tokenizer(prompt, return_tensors="pt")["input_ids"]
    full_ids = loaded.tokenizer(prompt + text_continuation, return_tensors="pt")["input_ids"]

    n_prompt = int(prompt_ids.shape[1])
    n_full = int(full_ids.shape[1])
    n_cont = n_full - n_prompt
    if n_cont <= 0:
        raise ValueError(
            f"continuation produced no tokens in context: {continuation!r} after {prompt!r}"
        )

    ids = full_ids.to(loaded.device)
    logits = loaded.model(input_ids=ids).logits.to(torch.float32)

    # Position i predicts token i+1, so continuation token at index j is
    # predicted by the logits at index j-1.
    log_probs = torch.log_softmax(logits[0, n_prompt - 1 : n_full - 1, :], dim=-1)
    targets = ids[0, n_prompt:n_full]
    token_logprobs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    return ContinuationScore(logprob_sum=float(token_logprobs.sum()), n_tokens=n_cont)


def contrast(
    loaded: LoadedModel,
    prompt: str,
    positive: str,
    negative: str,
    *,
    length_normalize: bool = False,
    add_leading_space: bool = True,
) -> float:
    """log P(positive | prompt) - log P(negative | prompt).

    This is the shape of every behavioral metric in Section 2.2: danger uses danger
    vs safe continuations, autonomic uses aroused vs calm, action uses avoid vs approach.
    """
    pos = score_continuation(loaded, prompt, positive, add_leading_space=add_leading_space)
    neg = score_continuation(loaded, prompt, negative, add_leading_space=add_leading_space)
    return pos.value(length_normalize=length_normalize) - neg.value(
        length_normalize=length_normalize
    )


def mean_contrast(
    loaded: LoadedModel,
    prompt: str,
    positives: list[str],
    negatives: list[str],
    *,
    length_normalize: bool = False,
    add_leading_space: bool = True,
) -> float:
    """Contrast averaged over continuation sets.

    Averaging across several phrasings per side reduces the chance that the
    metric tracks one lucky candidate string rather than the construct.
    """
    if not positives or not negatives:
        raise ValueError("both continuation sets must be non-empty")

    def mean(items: list[str]) -> float:
        scores = [
            score_continuation(loaded, prompt, item, add_leading_space=add_leading_space).value(
                length_normalize=length_normalize
            )
            for item in items
        ]
        return sum(scores) / len(scores)

    return mean(positives) - mean(negatives)
