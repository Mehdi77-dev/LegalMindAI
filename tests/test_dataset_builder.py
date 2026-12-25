"""Tests unitaires hors réseau pour le builder du dataset (Phase 3D)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from src.ingestion.pdf_validator import compute_sha256
from src.preprocessing.dataset_builder import build_legal_dataset


def _setup_builder_fixture(tmp_path: Path, duplicate_id: bool = False) -> Path:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw" / "metadata").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "interim" / "metadata").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "interim" / "segmented_articles" / "labor_law").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "interim" / "segmented_articles" / "consumer_protection").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "interim" / "unassigned_text").mkdir(parents=True, exist_ok=True)

    (tmp_path / "configs" / "legal_sources.yaml").write_text(
        yaml.safe_dump(
            {
                "documents": [
                    {"document_id": "LAB_TECH", "title": "Loi tech travail", "legal_domain": "labor_law", "publication_date": "2004-05-06"},
                    {"document_id": "CON_TECH", "title": "Loi tech conso", "legal_domain": "consumer_protection", "publication_date": "2011-04-07"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "configs" / "segmentation_corrections.yaml").write_text(
        yaml.safe_dump({"version": "1.0.0", "corrections": []}),
        encoding="utf-8",
    )
    (tmp_path / "data" / "raw" / "metadata" / "raw_manifest.json").write_text(
        json.dumps(
            {
                "documents": [
                    {"document_id": "LAB_TECH", "title": "Loi tech travail", "legal_domain": "labor_law", "relative_file_path": "data/raw/labor_law/LAB_TECH.pdf", "sha256": "a" * 64},
                    {"document_id": "CON_TECH", "title": "Loi tech conso", "legal_domain": "consumer_protection", "relative_file_path": "data/raw/consumer_protection/CON_TECH.pdf", "sha256": "b" * 64},
                ]
            }
        ),
        encoding="utf-8",
    )

    lab_art = {
        "article_id": "LAB_TECH_ART_0001",
        "document_id": "LAB_TECH",
        "legal_domain": "labor_law",
        "legal_reference": "Loi 1",
        "document_type": "original_text",
        "country": "Maroc",
        "language": "fr",
        "corpus_scope": "initial_fr_corpus",
        "article_number": "1",
        "article_number_raw": "Article 1",
        "raw_article_text": "Article 1 : Texte natif.",
        "cleaned_article_text": "Article 1 : Texte natif.",
        "page_start": 1,
        "page_end": 1,
        "source_page_ids": ["LAB_TECH_PAGE_0001"],
        "source_fragments": [{"page_id": "LAB_TECH_PAGE_0001", "page_number": 1, "line_count": 1}],
        "source_url": "https://example.org/lab.pdf",
        "source_sha256": "a" * 64,
        "version_status": "original_published",
        "extraction_method": "pymupdf_text_dict",
        "segmentation_status": "single_page",
        "verification_status": "native_text",
        "human_review_required": False,
        "ocr_quality_flags": [],
        "quality_flags": [],
        "eligible_for_reliable_retrieval": True,
        "pipeline_version": "1.2.1",
        "processed_at_utc": "2026-12-14T18:40:00+00:00",
    }
    con_art = {
        **lab_art,
        "article_id": "LAB_TECH_ART_0001" if duplicate_id else "CON_TECH_ART_0001",
        "document_id": "CON_TECH",
        "legal_domain": "consumer_protection",
        "source_sha256": "b" * 64,
        "extraction_method": "tesseract_ocr_colab",
        "verification_status": "ocr_review_required",
        "human_review_required": False,
        "eligible_for_reliable_retrieval": False,
    }

    lab_p = tmp_path / "data" / "interim" / "segmented_articles" / "labor_law" / "LAB_TECH.jsonl"
    con_p = tmp_path / "data" / "interim" / "segmented_articles" / "consumer_protection" / "CON_TECH.jsonl"
    lab_u = tmp_path / "data" / "interim" / "unassigned_text" / "LAB_TECH.jsonl"
    con_u = tmp_path / "data" / "interim" / "unassigned_text" / "CON_TECH.jsonl"

    lab_p.write_text(json.dumps(lab_art) + "\n", encoding="utf-8")
    con_p.write_text(json.dumps(con_art) + "\n", encoding="utf-8")
    lab_u.write_text("", encoding="utf-8")
    con_u.write_text("", encoding="utf-8")

    (tmp_path / "data" / "interim" / "metadata" / "segmentation_manifest.json").write_text(
        json.dumps(
            {
                "pipeline_version": "1.2.1",
                "documents": [
                    {"document_id": "LAB_TECH", "articles_jsonl": "data/interim/segmented_articles/labor_law/LAB_TECH.jsonl", "unassigned_jsonl": "data/interim/unassigned_text/LAB_TECH.jsonl"},
                    {"document_id": "CON_TECH", "articles_jsonl": "data/interim/segmented_articles/consumer_protection/CON_TECH.jsonl", "unassigned_jsonl": "data/interim/unassigned_text/CON_TECH.jsonl"},
                ],
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_builder_creates_consistent_jsonl_parquet_and_idempotence(tmp_path: Path) -> None:
    """Vérifie la construction JSONL/Parquet, les sous-corpus et l'idempotence."""
    root = _setup_builder_fixture(tmp_path, duplicate_id=False)
    m1 = build_legal_dataset(root)
    assert m1["build_status"] == "built"
    assert m1["total_articles"] == 2
    assert m1["eligible_articles"] == 1
    assert m1["excluded_articles"] == 1

    elig = pq.read_table(root / "data" / "processed" / "subsets" / "retrieval_eligible.parquet").to_pylist()
    rev = pq.read_table(root / "data" / "processed" / "subsets" / "review_required.parquet").to_pylist()
    assert [r["article_id"] for r in elig] == ["LAB_TECH_ART_0001"]
    assert [r["article_id"] for r in rev] == ["CON_TECH_ART_0001"]
    assert rev[0]["retrieval_exclusion_reasons"] == ["no_human_validation", "ocr_unverified_source"]

    m2 = build_legal_dataset(root)
    assert m2["build_status"] == "skipped_idempotent"


def test_builder_rejects_duplicate_article_ids(tmp_path: Path) -> None:
    """Vérifie le rejet d'identifiants dupliqués."""
    root = _setup_builder_fixture(tmp_path, duplicate_id=True)
    with pytest.raises(ValueError, match="dupliqué"):
        build_legal_dataset(root)
