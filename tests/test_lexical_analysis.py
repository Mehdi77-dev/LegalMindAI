"""Tests unitaires pour ``src.analysis.lexical_analysis``."""

from __future__ import annotations

import pandas as pd

from src.analysis.lexical_analysis import run_lexical_analysis, tokenize_french_legal


def test_tokenize_french_legal_preserves_negations_and_filters_stopwords() -> None:
    tokens = tokenize_french_legal(
        "Le salarié ne peut pas être licencié sans motif valable.",
        stopwords={"le", "peut", "être"},
        min_length=2,
    )
    assert "ne" in tokens
    assert "pas" in tokens
    assert "sans" in tokens
    assert "salarié" in tokens
    assert "le" not in tokens


def test_run_lexical_analysis_scopes() -> None:
    df = pd.DataFrame(
        [
            {
                "legal_domain": "labor_law",
                "eligible_for_reliable_retrieval": True,
                "cleaned_article_text": "Le contrat de travail est conclu pour une durée déterminée.",
            },
            {
                "legal_domain": "consumer_protection",
                "eligible_for_reliable_retrieval": False,
                "cleaned_article_text": "Le consommateur dispose d'un délai de rétractation.",
            },
        ]
    )
    res = run_lexical_analysis(df, stopwords={"le", "de", "est", "pour", "une"}, top_n=5)
    assert res["full_corpus"]["total_tokens"] > res["eligible_corpus"]["total_tokens"]
    assert res["full_corpus"]["vocabulary_size"] > 0
    assert "labor_law" in res["by_domain"]
    assert "consumer_protection" in res["by_domain"]
    assert len(res["full_corpus"]["top_unigrams"]) > 0
