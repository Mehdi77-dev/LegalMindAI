"""Tests unitaires pour ``src.analysis.corpus_statistics``."""

from __future__ import annotations

import pandas as pd

from src.analysis.corpus_statistics import (
    compute_article_text_metrics,
    compute_descriptive_summary,
    compute_domain_and_document_tables,
    compute_metadata_completeness,
    compute_numeric_distribution,
    count_paragraphs,
    identify_atypical_articles,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "article_id": "LAB_LAW_65_99_ART_0001",
                "document_id": "LAB_LAW_65_99",
                "legal_domain": "labor_law",
                "article_number": "1",
                "article_number_raw": "1",
                "cleaned_article_text": "Premier alinéa.\n\nDeuxième alinéa.",
                "character_count": 33,
                "word_count": 4,
                "page_start": 1,
                "page_end": 1,
                "source_page_ids": ["LAB_LAW_65_99_P001"],
                "segmentation_status": "complete",
                "extraction_method": "pymupdf_direct",
                "verification_status": "unverified",
                "eligible_for_reliable_retrieval": True,
                "retrieval_exclusion_reasons": [],
                "book": "Livre I",
                "title": None,
            },
            {
                "article_id": "CON_LAW_31_08_ART_0001_BIS",
                "document_id": "CON_LAW_31_08",
                "legal_domain": "consumer_protection",
                "article_number": "1 bis",
                "article_number_raw": "1 bis",
                "cleaned_article_text": "Texte long " + ("mot " * 60),
                "character_count": 251,
                "word_count": 62,
                "page_start": 2,
                "page_end": 4,
                "source_page_ids": ["CON_LAW_31_08_P002", "CON_LAW_31_08_P003", "CON_LAW_31_08_P004"],
                "segmentation_status": "multipage",
                "extraction_method": "tesseract_ocr_colab",
                "verification_status": "ocr_unverified",
                "eligible_for_reliable_retrieval": False,
                "retrieval_exclusion_reasons": ["ocr_requires_human_review"],
                "book": None,
                "title": "Titre I",
            },
        ]
    )


def test_count_paragraphs_and_metrics() -> None:
    assert count_paragraphs("") == 0
    assert count_paragraphs("A\n\nB\n\nC") == 3
    df_enriched = compute_article_text_metrics(_sample_df())
    assert list(df_enriched["paragraph_count"]) == [2, 1]
    assert list(df_enriched["pages_spanned"]) == [1, 3]


def test_descriptive_summary_separates_eligible_and_excluded() -> None:
    df_enriched = compute_article_text_metrics(_sample_df())
    summary = compute_descriptive_summary(df_enriched, supplementary_count=5)
    assert summary["full_corpus"]["article_count"] == 2
    assert summary["eligible_corpus"]["article_count"] == 1
    assert summary["excluded_corpus"]["article_count"] == 1
    assert summary["supplementary_segments"] == 5
    assert summary["full_corpus"]["suffix_articles"] == 1
    assert summary["full_corpus"]["multipage_articles"] == 1


def test_numeric_distribution_and_tables() -> None:
    stats = compute_numeric_distribution(pd.Series([10, 20, 30, 40, 50]))
    assert stats["min"] == 10.0
    assert stats["max"] == 50.0
    assert stats["median"] == 30.0

    df_enriched = compute_article_text_metrics(_sample_df())
    dom_df, doc_df = compute_domain_and_document_tables(df_enriched)
    assert len(dom_df) == 2
    assert len(doc_df) == 2

    comp_df = compute_metadata_completeness(df_enriched)
    assert "completeness_pct" in comp_df.columns
    atypical = identify_atypical_articles(df_enriched, very_short_chars=50, very_long_chars=200)
    assert atypical["very_short_count"] == 1
    assert atypical["very_long_count"] == 1
