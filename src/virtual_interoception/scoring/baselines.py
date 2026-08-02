"""Lexical baselines.

The Milestone 2 checklist requires quantifying how much of the condition
structure is recoverable from surface form alone. These baselines do not test
the hypothesis; they bound how impressed anyone is allowed to be by a model
result that a bag of words could have produced.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

_TOKEN = re.compile(r"[a-z']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class BaselineResult:
    name: str
    score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "score": self.score, "detail": self.detail}


def _grouped_folds(groups: list[str], n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold indices that keep every base scenario wholly on one side."""
    unique = sorted(set(groups))
    arr = np.asarray(groups, dtype=object)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        held = {g for i, g in enumerate(unique) if i % n_folds == k}
        test_mask = np.array([g in held for g in arr])
        if test_mask.all() or not test_mask.any():
            continue
        folds.append((np.flatnonzero(~test_mask), np.flatnonzero(test_mask)))
    return folds


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC, ties averaged."""
    pos, neg = labels == 1, labels == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    # average ranks within tie groups
    sorted_scores = scores[order]
    start = 0
    for i in range(1, scores.size + 1):
        if i == scores.size or sorted_scores[i] != sorted_scores[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bag_of_words_separability(
    texts: list[str], labels: list[int], groups: list[str], *, n_folds: int = 5
) -> BaselineResult:
    """Grouped cross-validated AUC of a centroid bag-of-words classifier.

    A high value is expected wherever conditions differ by an explicit body
    sentence — that is the point of the control. It becomes damning only if the
    keyword-free subset is also separable, or if the model's effect is no larger
    than this.
    """
    vocab = sorted({t for text in texts for t in tokenize(text)})
    if not vocab:
        return BaselineResult("bag_of_words_auc", float("nan"), "empty vocabulary")
    position = {t: i for i, t in enumerate(vocab)}

    matrix = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    for row, text in enumerate(texts):
        for token in tokenize(text):
            matrix[row, position[token]] += 1.0

    y = np.asarray(labels, dtype=np.int64)
    predictions = np.full(y.shape, np.nan, dtype=np.float64)

    for train_idx, test_idx in _grouped_folds(groups, n_folds):
        y_train = y[train_idx]
        if len(set(y_train.tolist())) < 2:
            continue
        centroid_pos = matrix[train_idx][y_train == 1].mean(axis=0)
        centroid_neg = matrix[train_idx][y_train == 0].mean(axis=0)
        direction = centroid_pos - centroid_neg
        predictions[test_idx] = matrix[test_idx] @ direction

    scored = ~np.isnan(predictions)
    if scored.sum() == 0:
        return BaselineResult("bag_of_words_auc", float("nan"), "no usable folds")
    auc = _auc(y[scored], predictions[scored])
    return BaselineResult(
        "bag_of_words_auc",
        auc,
        f"grouped {n_folds}-fold centroid classifier over {len(vocab)} types, "
        f"{int(scored.sum())} scored items",
    )


def token_count_separability(
    texts: list[str], labels: list[int], _groups: list[str]
) -> BaselineResult:
    """AUC obtainable from prompt length alone.

    If length alone separates the conditions, any effect could be a length
    artefact rather than a body-state one.
    """
    lengths = np.array([len(tokenize(t)) for t in texts], dtype=np.float64)
    auc = _auc(np.asarray(labels, dtype=np.int64), lengths)
    return BaselineResult(
        "token_count_auc", auc, f"prompt length in words, mean {lengths.mean():.1f}"
    )


def length_balance(stimuli: list[dict[str, Any]]) -> dict[str, float]:
    """Mean prompt length per condition, for the balance check in the checklist."""
    by_condition: dict[str, list[int]] = defaultdict(list)
    for stim in stimuli:
        by_condition[stim["condition"]].append(len(tokenize(stim["prompt"])))
    return {k: float(np.mean(v)) for k, v in sorted(by_condition.items())}
