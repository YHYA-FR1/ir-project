"""Lightweight verification helpers for Level-2 query refinement."""

from __future__ import annotations

import re
import warnings

from query_refinement.query_refiner import RefinementConfig, create_query_refiner
from query_refinement.synonym_expansion import Level2SynonymExpander, StaticSynonymExpander
from utils.schemas import Query


def _count_appended_terms(original: str, expanded: str) -> int:
    if expanded == original:
        return 0
    original_tokens = re.findall(r"\w+(?:'\w+)?", original.lower())
    expanded_tokens = re.findall(r"\w+(?:'\w+)?", expanded.lower())
    return max(0, len(expanded_tokens) - len(original_tokens))


def validate_level2_synonym_expansion() -> None:
    """Verify static, WordNet, and fallback behavior for Level-2 expansion."""
    static_expander = StaticSynonymExpander()
    static_result = static_expander.expand("search documents", max_expansions=2)
    if "retrieval" not in static_result and "lookup" not in static_result:
        raise ValueError("Static synonym expansion should append curated synonyms")

    max_expansions = 2
    bounded = static_expander.expand("search document query", max_expansions=max_expansions)
    appended = _count_appended_terms("search document query", bounded)
    if appended > max_expansions:
        raise ValueError("Expansion must respect max_expansions")

    empty = static_expander.expand("   ", max_expansions=2)
    if empty.strip():
        raise ValueError("Empty query expansion must remain safe")

    wordnet_expander = Level2SynonymExpander(source="wordnet")
    wordnet_result = wordnet_expander.expand("search", max_expansions=1)
    if not wordnet_result.strip():
        raise ValueError("WordNet mode must not crash on short queries")
    if wordnet_expander.last_mode == "wordnet":
        if wordnet_result == "search":
            raise ValueError("WordNet expansion should append terms when corpus is available")

    both_expander = Level2SynonymExpander(source="both")
    both_result = both_expander.expand("search document", max_expansions=2)
    if both_result == "search document":
        raise ValueError("Combined synonym expansion should append at least one term")

    refiner = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            synonym_source="static",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
        )
    )
    refined = refiner.refine(Query(query_id="q_level2", text="search"))
    if refined.original.text != "search":
        raise ValueError("Refinement must preserve the original query text")
    if "retrieval" not in refined.query.text and "lookup" not in refined.query.text:
        raise ValueError("Level-2 static synonym expansion should be active when enabled")

    wordnet_refiner = create_query_refiner(
        refinement_config=RefinementConfig(
            enable_spell_correction=False,
            enable_synonym_expansion=True,
            synonym_source="wordnet",
            enable_rewriting=False,
            lowercase=True,
            max_expansions=1,
        )
    )
    wordnet_refined = wordnet_refiner.refine(Query(query_id="q_wordnet", text="search"))
    if wordnet_refined.original.text != "search":
        raise ValueError("WordNet refinement must preserve original query text")

    fallback_expander = Level2SynonymExpander(source="wordnet")
    fallback_expander._wordnet._wordnet_available = False  # noqa: SLF001
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fallback_text = fallback_expander.expand("search", max_expansions=1)
    if "retrieval" not in fallback_text and "lookup" not in fallback_text:
        raise ValueError("WordNet fallback should use static synonyms when unavailable")
