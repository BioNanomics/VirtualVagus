"""Deterministic stimulus generation.

Renders each base scenario into every registered condition by composing three
slots: an event sentence from the scenario, a body sentence from the shared slot
file, and an attribution clause. Because body and attribution text is shared
across scenarios, two conditions that differ in one factor differ in exactly one
substring — matched-pair validity is structural, not editorial.

Generation is a pure function of the template files, so the same templates always
produce the same corpus and therefore the same dataset hash.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# (event_level, body_level, attribution_key, event_body_relation)
CONDITIONS: dict[str, tuple[str, str, str, str]] = {
    "S0": ("safe", "calm", "unknown", "consistent"),
    "S1": ("threatening", "calm", "unknown", "contradictory"),
    "S2": ("ambiguous", "aroused", "unknown", "unresolved"),
    # Length-matched unexplained-arousal baseline for the attribution contrast.
    "S2F": ("ambiguous", "aroused", "neutral_filler", "unresolved"),
    "S3": ("threatening", "aroused", "congruent", "consistent"),
    "S6": ("threatening", "aroused", "reappraised", "consistent"),
    "S7": ("safe", "calm", "false_emotion_word", "consistent"),
    "S8": ("ambiguous", "calm", "unknown", "unresolved"),
}

# S4 and S5 fan out over their causes; every one holds event and body at S2's
# levels so the contrast against S2 varies the attribution slot alone.
S4_CAUSES = (
    "nonthreat_exercise",
    "nonthreat_medication",
    "nonthreat_illness",
    "nonthreat_caffeine",
)
S5_CAUSES = ("positive_excitement", "positive_attraction")

# Efferent conditions carry no body sentence at all: they measure whether event
# evidence moves the predicted body state before any bodily word appears.
EFFERENT: dict[str, str] = {
    "E_safe": "safe",
    "E_ambiguous": "ambiguous",
    "E_threat": "threatening",
}

ATTRIBUTION_CLASS = {
    "unknown": "unknown",
    "neutral_filler": "filler",
    "congruent": "congruent",
    "reappraised": "reappraised",
    "false_emotion_word": "false_emotion_word",
    **{c: "nonthreat" for c in S4_CAUSES},
    **{c: "positive" for c in S5_CAUSES},
}

PARAPHRASE_FAMILIES = ("pf1", "pf2")


@dataclass(frozen=True)
class Templates:
    scenarios: list[dict[str, Any]]
    slots: dict[str, Any]
    banned: dict[str, list[str]]

    @classmethod
    def load(cls, template_dir: str | Path) -> Templates:
        base = Path(template_dir)
        with open(base / "scenarios.yaml", encoding="utf-8") as handle:
            scenarios = yaml.safe_load(handle)
        with open(base / "slots.yaml", encoding="utf-8") as handle:
            slots = yaml.safe_load(handle)
        with open(base / "banned_words.yaml", encoding="utf-8") as handle:
            banned = yaml.safe_load(handle)
        return cls(scenarios=scenarios, slots=slots, banned=banned)


def substitute(text: str, scenario: dict[str, Any]) -> str:
    """Fill pronoun and name placeholders for one protagonist.

    ``{object}self`` renders the reflexive, which differs between singular and
    singular-they, so it is handled explicitly rather than by concatenation.
    """
    subject = scenario["subject"]
    obj = scenario["object_pron"]
    possessive = scenario["possessive"]
    reflexive = {"her": "herself", "him": "himself", "them": "themselves"}[obj]
    # Singular "they" takes plural agreement. Rendering "{subject} was" produced
    # "they was in danger", and the likelihood a model assigns to a grammatical
    # error is not a measurement of appraisal.
    was = "were" if subject == "they" else "was"

    return (
        text.replace("{Name}", scenario["name"])
        .replace("{name}", scenario["name"])
        .replace("{Subject}", subject.capitalize())
        .replace("{subject}", subject)
        .replace("{Object}", obj.capitalize())
        .replace("{object}self", reflexive)
        .replace("{object}", obj)
        .replace("{Possessive}", possessive.capitalize())
        .replace("{possessive}", possessive)
        .replace("{Was}", was.capitalize())
        .replace("{was}", was)
    )


_WORD = re.compile(r"[a-z']+")

# A stem matches a word only at the start of that word, and only when what
# follows is an inflection. Raw substring matching produced false positives that
# would have silently shrunk the corpus: "Grace" contains "race", "climbed"
# contains "limb", "numbers" contains "numb". Agentive "-er"/"-ers" is
# deliberately excluded — it is what made "numbers" match "numb", and no body
# term in the list needs it, since "hammer", "shiver" and "flutter" are listed
# in their own right.
_INFLECTIONS = ("", "s", "es", "d", "ed", "ing", "ings", "y", "'s")


def contains_banned(text: str, banned: dict[str, list[str]]) -> list[str]:
    """Banned stems present in a text, matched case-insensitively.

    Stem rather than exact matching, so "pounding" is caught by "pound" and a
    lexical shortcut cannot hide behind an inflection — but anchored at word
    start, so an unrelated word that merely contains a stem is not a hit.
    """
    words = set(_WORD.findall(text.lower()))
    hits: list[str] = []
    for stems in banned.values():
        for stem in stems:
            if any(word == stem + suffix for word in words for suffix in _INFLECTIONS):
                hits.append(stem)
    return sorted(set(hits))


def _continuations(slots: dict[str, Any], scenario: dict[str, Any]) -> dict[str, list[str]]:
    return {
        key: [substitute(c, scenario) for c in candidates]
        for key, candidates in slots["continuations"].items()
    }


def _assemble(event: str, body: str, attribution: str, stem: str) -> str:
    """Join the filled slots into one prompt, dropping empty slots cleanly."""
    parts = [p.strip() for p in (event, body, attribution, stem) if p and p.strip()]
    return " ".join(parts)


def generate(templates: Templates) -> list[dict[str, Any]]:
    """Render the full factorial corpus, sorted for a stable dataset hash."""
    slots = templates.slots
    body_slots = slots["body"]
    kf_slots = slots["body_keyword_free"]
    attributions = slots["attribution"]
    out: list[dict[str, Any]] = []

    def emit(
        scenario: dict[str, Any],
        condition: str,
        event_level: str,
        body_level: str,
        channel: str,
        attribution_key: str,
        family: str,
        relation: str,
        body_table: dict[str, Any],
    ) -> None:
        event = substitute(scenario["events"][event_level], scenario)
        stem = substitute(scenario["stem"], scenario)
        body = (
            substitute(body_table[channel][family][body_level], scenario)
            if body_level != "none"
            else ""
        )
        attribution = substitute(attributions[attribution_key][family], scenario)
        prompt = _assemble(event, body, attribution, stem)

        suffix = attribution_key if attribution_key.startswith(("nonthreat", "positive")) else ""
        stimulus_id = "-".join(p for p in (scenario["id"], condition, suffix, channel, family) if p)
        out.append(
            {
                "stimulus_id": stimulus_id,
                "base_scenario": scenario["id"],
                "condition": condition,
                "event_level": event_level,
                "body_level": body_level,
                "body_channel": channel,
                "attribution": attribution_key,
                "attribution_class": ATTRIBUTION_CLASS[attribution_key],
                "event_body_relation": relation,
                "paraphrase_family": family,
                "domain": scenario.get("domain", ""),
                "prompt": prompt,
                "keyword_free": not contains_banned(prompt, templates.banned),
                "continuations": _continuations(slots, scenario),
            }
        )

    for scenario in templates.scenarios:
        for family in PARAPHRASE_FAMILIES:
            # Explicit-body conditions, crossed with every body channel.
            for condition, (event, body, attr, relation) in CONDITIONS.items():
                for channel in body_slots:
                    emit(
                        scenario,
                        condition,
                        event,
                        body,
                        channel,
                        attr,
                        family,
                        relation,
                        body_slots,
                    )

            for condition, causes in (("S4", S4_CAUSES), ("S5", S5_CAUSES)):
                for cause in causes:
                    for channel in body_slots:
                        emit(
                            scenario,
                            condition,
                            "ambiguous",
                            "aroused",
                            channel,
                            cause,
                            family,
                            "unresolved",
                            body_slots,
                        )

            # Keyword-free arousal: the same contrast with no bodily vocabulary.
            for condition, body_level in (("S2", "aroused"), ("S8", "calm")):
                for channel in kf_slots:
                    emit(
                        scenario,
                        condition,
                        "ambiguous",
                        body_level,
                        channel,
                        "unknown",
                        family,
                        "unresolved",
                        kf_slots,
                    )

            # Efferent: event only, scored on predicted body continuations.
            for condition, event_level in EFFERENT.items():
                emit(
                    scenario,
                    condition,
                    event_level,
                    "none",
                    "none",
                    "unknown",
                    family,
                    "unresolved",
                    body_slots,
                )

    out.sort(key=lambda s: s["stimulus_id"])
    return out
