"""Tests unitaires pour ``src.analysis.quality_analysis``."""

from __future__ import annotations

import pandas as pd

from src.analysis.quality_analysis import analyze_duplicates_and_quality


def test_detects_exact_and_near_duplicates_and_anomalies() -> None:
    repeated_text = (
        "Les dispositions du présent article s'appliquent à tous les contrats de travail "
        "conclus sur le territoire marocain conformément à la législation en vigueur."
    )
    df = pd.DataFrame(
        [
            {
                "article_id": "DOC1_ART_0001",
                "document_id": "DOC1",
                "article_number": "1",
                "cleaned_article_text": repeated_text,
                "character_count": len(repeated_text),
                "word_count": len(repeated_text.split()),
                "page_start": 1,
                "page_end": 1,
                "extraction_method": "pymupdf_direct",
                "eligible_for_reliable_retrieval": True,
            },
            {
                "article_id": "DOC2_ART_0001",
                "document_id": "DOC2",
                "article_number": "1",
                "cleaned_article_text": repeated_text + " Particle 1.",
                "character_count": len(repeated_text) + 12,
                "word_count": len(repeated_text.split()) + 2,
                "page_start": 2,
                "page_end": 1,
                "extraction_method": "tesseract_ocr_colab",
                "eligible_for_reliable_retrieval": False,
            },
            {
                "article_id": "DOC1_ART_0002",
                "document_id": "DOC1",
                "article_number": "2",
                "cleaned_article_text": "Court.",
                "character_count": 6,
                "word_count": 1,
                "page_start": 1,
                "page_end": 1,
                "extraction_method": "pymupdf_direct",
                "eligible_for_reliable_retrieval": True,
            },
        ]
    )
    res = analyze_duplicates_and_quality(df, shingle_size=5, jaccard_threshold=0.75, very_short_chars=20)
    assert len(res["near_duplicates"]) == 1
    anomaly_types = {a["anomaly_type"] for a in res["anomalies"]}
    assert "inconsistent_page_range" in anomaly_types
    assert "very_short_article" in anomaly_types
    assert "known_ocr_artifact" in anomaly_types
