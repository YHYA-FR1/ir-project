"""Tests for dynamic spell correction."""

from __future__ import annotations

from query_refinement.spell_corrector import EnglishLexicon, RuleBasedSpellCorrector


def _sample_lexicon() -> set[str]:
    return {
        "the",
        "search",
        "query",
        "climate",
        "government",
        "policy",
        "information",
    }


def test_dynamic_spell_correction_uses_lexicon_provider() -> None:
    corrector = RuleBasedSpellCorrector(lexicon_provider=_sample_lexicon)
    assert corrector.correct("teh serach query") == "the search query"
    assert corrector.correct("cliamte goverment") == "climate government"


def test_unknown_token_passthrough() -> None:
    corrector = RuleBasedSpellCorrector(lexicon_provider=_sample_lexicon)
    assert corrector.correct("zzxq") == "zzxq"


def test_learnin_corrects_to_learning() -> None:
    EnglishLexicon.reset_for_tests()
    corrector = RuleBasedSpellCorrector()
    assert corrector.correct("machine learnin") == "machine learning"


def test_english_lexicon_loads_or_fails_closed() -> None:
    EnglishLexicon.reset_for_tests()
    words = EnglishLexicon.get()
    assert isinstance(words, set)
