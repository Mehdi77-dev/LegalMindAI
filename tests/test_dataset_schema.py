"""Tests unitaires hors réseau pour le schéma Pydantic du dataset (Phase 3D)."""

from __future__ import annotations

import pytest

from src.preprocessing.dataset_schema import LegalArticleRecord


def _valid_base_payload() -> dict:
    return {
        "article_id": "LAB_LAW_65_99_ART_0001",
        "document_id": "LAB_LAW_65_99",
        "legal_reference": "Dahir n° 1-03-194",
        "document_type": "consolidated_text",
        "document_title": "Loi n° 65-99 relative au Code du travail",
        "legal_domain": "labor_law",
        "country": "Maroc",
        "language": "fr",
        "corpus_scope": "initial_fr_corpus",
        "article_number": "1",
        "article_number_raw": "Article premier",
        "article_title": None,
        "book": "Livre préliminaire",
        "part": None,
        "title": None,
        "chapter": None,
        "section": None,
        "subsection": None,
        "raw_article_text": "Article premier : texte test.",
        "cleaned_article_text": "Article premier : texte test.",
        "character_count": 29,
        "word_count": 5,
        "source_url": "https://example.org/doc.pdf",
        "source_sha256": "a" * 64,
        "source_relative_path": "data/raw/labor_law/LAB_LAW_65_99.pdf",
        "page_start": 11,
        "page_end": 11,
        "source_page_ids": ["LAB_LAW_65_99_PAGE_0011"],
        "source_fragments": [{"page_id": "LAB_LAW_65_99_PAGE_0011", "page_number": 11, "line_count": 1}],
        "publication_date": "2004-05-06",
        "consolidation_date": None,
        "version_status": "consolidated_unverified_latest",
        "extraction_method": "pymupdf_text_dict",
        "segmentation_status": "single_page",
        "verification_status": "native_text",
        "human_review_required": False,
        "ocr_quality_flags": [],
        "quality_flags": [],
        "eligible_for_reliable_retrieval": True,
        "retrieval_exclusion_reasons": [],
        "legal_currency_status": "consolidated_2011_10_26_unverified_later_amendments",
        "segmentation_pipeline_version": "1.2.1",
        "dataset_schema_version": "1.0.0",
        "dataset_version": "1.0.0",
        "processed_at_utc": "2026-12-14T18:40:00+00:00",
        "documentary_corrections": [],
    }


def test_schema_validates_null_dates_and_optional_fields() -> None:
    """Vérifie la validation avec valeurs nulles et dates inconnues."""
    rec = LegalArticleRecord(**_valid_base_payload())
    assert rec.consolidation_date is None
    assert rec.article_title is None


def test_schema_rejects_invalid_date_and_ocr_eligible_leak() -> None:
    """Vérifie le rejet d'une date non ISO et d'un article OCR éligible."""
    bad_date = _valid_base_payload()
    bad_date["publication_date"] = "06/05/2004"
    with pytest.raises(ValueError, match="Date ISO invalide"):
        LegalArticleRecord(**bad_date)

    bad_ocr = _valid_base_payload()
    bad_ocr["verification_status"] = "ocr_review_required"
    bad_ocr["eligible_for_reliable_retrieval"] = True
    with pytest.raises(ValueError, match="article OCR non validé"):
        LegalArticleRecord(**bad_ocr)
