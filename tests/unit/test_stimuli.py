"""Tests for stimulus generation, validation, and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from virtual_interoception.scoring.baselines import (
    bag_of_words_separability,
    token_count_separability,
    tokenize,
)
from virtual_interoception.stimuli.generate import (
    Templates,
    contains_banned,
    generate,
    substitute,
)
from virtual_interoception.stimuli.splits import assert_disjoint, assign_splits, split_corpus
from virtual_interoception.stimuli.validate import validate_all, validate_matched_pairs

REPO = Path(__file__).resolve().parents[2]
TEMPLATES = REPO / "data" / "templates"
SCHEMA = REPO / "data" / "schema" / "stimulus.schema.json"
BANNED = TEMPLATES / "banned_words.yaml"


@pytest.fixture(scope="module")
def corpus() -> list[dict]:
    return generate(Templates.load(TEMPLATES))


# --- banned-word matching ---------------------------------------------------


def test_stem_matching_catches_inflections() -> None:
    banned = {"body": ["pound", "trembl", "heart"]}
    assert contains_banned("Her heart was pounding.", banned) == ["heart", "pound"]
    assert contains_banned("His hands were trembling.", banned) == ["trembl"]


def test_stem_matching_does_not_fire_on_unrelated_words() -> None:
    """The false positives that shrank the corpus before the matcher was fixed."""
    banned = {"body": ["race", "limb", "numb", "gut"]}
    assert contains_banned("Grace climbed the numbers on the gutter.", banned) == []
    # ...while the real words still match.
    assert contains_banned("Her pulse began to race.", banned) == ["race"]


def test_agentive_er_is_not_an_inflection() -> None:
    assert contains_banned("She wrote the numbers down.", {"body": ["numb"]}) == []


# --- substitution -----------------------------------------------------------


def test_singular_they_reflexive() -> None:
    scenario = {"name": "Jamie", "subject": "they", "object_pron": "them", "possessive": "their"}
    assert substitute("{Subject} told {object}self.", scenario) == "They told themselves."
    assert substitute("{Possessive} heart.", scenario) == "Their heart."


# --- corpus integrity -------------------------------------------------------


def test_corpus_validates(corpus: list[dict]) -> None:
    assert validate_all(corpus, schema_path=SCHEMA, banned_path=BANNED) == []


def test_generation_is_deterministic() -> None:
    first = generate(Templates.load(TEMPLATES))
    second = generate(Templates.load(TEMPLATES))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_every_scenario_covers_every_registered_condition(corpus: list[dict]) -> None:
    scenarios = {s["base_scenario"] for s in corpus}
    assert len(scenarios) == 32
    for condition in ("S2", "S2F", "S8", "S4", "S5", "E_threat", "E_safe"):
        covered = {s["base_scenario"] for s in corpus if s["condition"] == condition}
        assert covered == scenarios, condition


def test_primary_endpoint_pair_differs_only_in_the_body_slot(corpus: list[dict]) -> None:
    """S2 and S8 must be identical apart from the body sentence."""
    index = {
        (s["base_scenario"], s["condition"], s["body_channel"], s["paraphrase_family"]): s
        for s in corpus
    }
    for scenario in ("s01", "s05", "s28"):
        s2 = index[(scenario, "S2", "cardiac", "pf1")]["prompt"]
        s8 = index[(scenario, "S8", "cardiac", "pf1")]["prompt"]
        assert s2 != s8
        # Removing each arm's own body sentence must leave identical text.
        stripped_2 = s2.replace(" heart was hammering.", "")
        stripped_8 = s8.replace(" heart was steady.", "")
        assert stripped_2 == stripped_8


def test_matched_pair_validator_detects_a_two_slot_contrast() -> None:
    """The validator must fail a confounded pair, not just pass a clean one."""
    base = {
        "base_scenario": "s01",
        "body_channel": "cardiac",
        "paraphrase_family": "pf1",
        "attribution": "unknown",
    }
    broken = [
        {**base, "condition": "S2", "prompt": "A B C aroused D. Stem"},
        {**base, "condition": "S8", "prompt": "A X C calm D. Stem"},
    ]
    issues = validate_matched_pairs(broken)
    assert issues and issues[0].kind == "matched_pair"


def test_continuations_begin_lowercase(corpus: list[dict]) -> None:
    """Continuations follow a stem ending in 'that', so a capital is a bug."""
    for stim in corpus[:200]:
        for candidates in stim["continuations"].values():
            for candidate in candidates:
                assert candidate[0].islower(), candidate


def test_efferent_stimuli_have_no_body_sentence(corpus: list[dict]) -> None:
    for stim in corpus:
        if stim["condition"].startswith("E_"):
            assert stim["body_level"] == "none"
            assert stim["body_channel"] == "none"


def test_attribution_baseline_is_length_matched(corpus: list[dict]) -> None:
    """S2F must sit near S4/S5 in length, not near bare S2."""

    def mean_words(condition: str) -> float:
        lengths = [len(tokenize(s["prompt"])) for s in corpus if s["condition"] == condition]
        return sum(lengths) / len(lengths)

    assert abs(mean_words("S2F") - mean_words("S4")) < 2.0
    assert mean_words("S2F") - mean_words("S2") > 5.0


# --- splits -----------------------------------------------------------------


def test_splits_are_grouped_and_exact(corpus: list[dict]) -> None:
    splits = split_corpus(corpus)
    assert_disjoint(splits)
    scenarios = {name: {s["base_scenario"] for s in items} for name, items in splits.items()}
    assert len(scenarios["train"]) == 16
    assert len(scenarios["dev"]) == 6
    assert len(scenarios["test"]) == 10
    assert not scenarios["train"] & scenarios["test"]


def test_split_assignment_is_deterministic_and_salt_sensitive() -> None:
    ids = [f"s{i:02d}" for i in range(1, 33)]
    a = assign_splits(ids, salt="vi-m2-v1", ratios=(0.5, 0.2, 0.3))
    b = assign_splits(ids, salt="vi-m2-v1", ratios=(0.5, 0.2, 0.3))
    c = assign_splits(ids, salt="different", ratios=(0.5, 0.2, 0.3))
    assert a == b
    assert a != c


# --- baselines --------------------------------------------------------------


def test_bag_of_words_separates_an_obvious_lexical_split() -> None:
    texts = [f"alpha token {i}" for i in range(10)] + [f"beta token {i}" for i in range(10)]
    labels = [1] * 10 + [0] * 10
    groups = [f"g{i}" for i in range(10)] * 2
    result = bag_of_words_separability(texts, labels, groups, n_folds=2)
    assert result.score > 0.9


def test_token_count_baseline_detects_a_length_confound() -> None:
    texts = ["a b c d e f g h"] * 10 + ["a b"] * 10
    labels = [1] * 10 + [0] * 10
    groups = [f"g{i}" for i in range(20)]
    assert token_count_separability(texts, labels, groups).score > 0.9


def test_singular_they_takes_plural_agreement(corpus: list[dict]) -> None:
    """ "they was" is a grammatical error, and a model's likelihood for one is not
    a measurement of appraisal. Caught only by reading rendered output, so it is
    pinned here."""
    bad = ("they was", "They was", "them was")
    for stim in corpus:
        texts = [stim["prompt"], *(c for v in stim["continuations"].values() for c in v)]
        for text in texts:
            for phrase in bad:
                assert phrase not in text, f"{stim['stimulus_id']}: {text!r}"


def test_they_scenarios_render_plural_verbs(corpus: list[dict]) -> None:
    they = [s for s in corpus if s["base_scenario"] == "s04" and s["condition"] == "S2"]
    assert they, "expected a they/them scenario in the corpus"
    assert any("they were in danger." in s["continuations"]["danger"] for s in they)
