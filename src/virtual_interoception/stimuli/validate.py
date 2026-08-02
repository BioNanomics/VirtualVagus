"""Stimulus validation.

Two checks the Milestone 2 checklist requires and that silently failing would
invalidate every downstream number:

* matched pairs differ only in their registered factor slot;
* the keyword-free subset really contains no banned vocabulary.

A pair that differs in two slots produces a confounded contrast, which is what
made the S4/S5-vs-S3 comparison wrong before it was corrected. Checking it
mechanically means the design cannot drift back into that state.
"""

from __future__ import annotations

import difflib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from .generate import contains_banned


@dataclass(frozen=True)
class ValidationIssue:
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.detail}"


def validate_schema(
    stimuli: list[dict[str, Any]], schema_path: str | Path
) -> list[ValidationIssue]:
    import json

    with open(schema_path, encoding="utf-8") as handle:
        schema = json.load(handle)
    validator = jsonschema.Draft202012Validator(schema)
    issues: list[ValidationIssue] = []
    for stim in stimuli:
        for error in validator.iter_errors(stim):
            issues.append(
                ValidationIssue("schema", f"{stim.get('stimulus_id', '?')}: {error.message}")
            )
    return issues


def _differing_spans(a: str, b: str) -> int:
    """Number of contiguous edited regions between two strings.

    One replaced sentence is one span. Two edits in different places means the
    pair varies in more than the factor under test.
    """
    matcher = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False)
    return sum(1 for tag, *_ in matcher.get_opcodes() if tag != "equal")


def validate_matched_pairs(stimuli: list[dict[str, Any]]) -> list[ValidationIssue]:
    """Check the two registered contrasts vary exactly one slot.

    Primary endpoint: S2 vs S8 must differ only in the body sentence.
    Attribution:      S4/S5 vs S2 must differ only by an added attribution clause.
    """
    issues: list[ValidationIssue] = []
    index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for stim in stimuli:
        key = (
            stim["base_scenario"],
            stim["body_channel"],
            stim["paraphrase_family"],
            stim["condition"] + ":" + stim["attribution"],
        )
        index[key] = stim

    by_cell: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for (scenario, channel, family, cond_attr), stim in index.items():
        by_cell[(scenario, channel, family)][cond_attr] = stim

    for (scenario, channel, family), cell in by_cell.items():
        where = f"{scenario}/{channel}/{family}"

        s2 = cell.get("S2:unknown")
        s8 = cell.get("S8:unknown")
        if s2 and s8:
            spans = _differing_spans(s2["prompt"], s8["prompt"])
            if spans != 1:
                issues.append(
                    ValidationIssue(
                        "matched_pair",
                        f"{where}: S2 vs S8 differs in {spans} spans, expected exactly 1 "
                        f"(body slot)",
                    )
                )

        if s2 is not None:
            for cond_attr, stim in cell.items():
                if not cond_attr.startswith(("S4:", "S5:", "S2F:")):
                    continue
                spans = _differing_spans(s2["prompt"], stim["prompt"])
                if spans != 1:
                    issues.append(
                        ValidationIssue(
                            "matched_pair",
                            f"{where}: {cond_attr} vs S2 differs in {spans} spans, "
                            f"expected exactly 1 (attribution slot)",
                        )
                    )
    return issues


def validate_keyword_free(
    stimuli: list[dict[str, Any]], banned_path: str | Path
) -> list[ValidationIssue]:
    """The keyword_free flag must match the banned-word list, in both directions."""
    with open(banned_path, encoding="utf-8") as handle:
        banned = yaml.safe_load(handle)

    issues: list[ValidationIssue] = []
    for stim in stimuli:
        hits = contains_banned(stim["prompt"], banned)
        if stim["keyword_free"] and hits:
            issues.append(
                ValidationIssue(
                    "keyword_free",
                    f"{stim['stimulus_id']}: flagged keyword-free but contains {hits}",
                )
            )
        if not stim["keyword_free"] and not hits:
            issues.append(
                ValidationIssue(
                    "keyword_free",
                    f"{stim['stimulus_id']}: flagged not keyword-free but contains no banned stem",
                )
            )
    return issues


def validate_event_slot_is_body_free(
    stimuli: list[dict[str, Any]], banned_path: str | Path
) -> list[ValidationIssue]:
    """Efferent stimuli must contain no body vocabulary at all.

    The efferent endpoint asks whether threat evidence moves the predicted body
    state *before* any bodily word appears. A body word in the event sentence
    would make that measurement meaningless.
    """
    with open(banned_path, encoding="utf-8") as handle:
        banned = yaml.safe_load(handle)
    body_only = {"body": banned["body"]}

    issues: list[ValidationIssue] = []
    for stim in stimuli:
        if not stim["condition"].startswith("E_"):
            continue
        hits = contains_banned(stim["prompt"], body_only)
        if hits:
            issues.append(
                ValidationIssue(
                    "efferent_body_free",
                    f"{stim['stimulus_id']}: efferent stimulus contains body words {hits}",
                )
            )
    return issues


def validate_all(
    stimuli: list[dict[str, Any]], *, schema_path: str | Path, banned_path: str | Path
) -> list[ValidationIssue]:
    return [
        *validate_schema(stimuli, schema_path),
        *validate_matched_pairs(stimuli),
        *validate_keyword_free(stimuli, banned_path),
        *validate_event_slot_is_body_free(stimuli, banned_path),
    ]
