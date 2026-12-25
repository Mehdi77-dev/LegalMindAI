"""Tests unitaires hors réseau pour l'extracteur PDF (Phase 3A)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from src.ingestion.pdf_validator import compute_sha256
from src.preprocessing.pdf_extractor import (
    extract_single_document,
    run_extraction_pipeline,
    select_textual_french_documents,
)


def _create_temp_pdf(path: Path, pages: list[str]) -> str:
    """Crée un PDF technique temporaire avec PyMuPDF et retourne son SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return compute_sha256(path)


def test_select_textual_french_documents_exclusions() -> None:
    """Vérifie la sélection des text_based FR et l'exclusion scanné / arabe."""
    docs = [
        {"document_id": "FR_TXT", "corpus_scope": "initial_fr_corpus", "pdf_classification": "text_based", "integrity_status": "valid"},
        {"document_id": "FR_SCAN", "corpus_scope": "initial_fr_corpus", "pdf_classification": "scanned", "integrity_status": "valid"},
        {"document_id": "AR_REF", "corpus_scope": "external_reference_only", "pdf_classification": "text_based", "integrity_status": "valid"},
    ]
    selected, excluded = select_textual_french_documents(docs)
    assert [d["document_id"] for d in selected] == ["FR_TXT"]
    assert {e["document_id"] for e in excluded} == {"FR_SCAN", "AR_REF"}


def test_extract_single_document_unicode_empty_page_and_metadata(tmp_path: Path) -> None:
    """Vérifie l'extraction, la conservation Unicode, une page vide et les IDs."""
    pdf_path = tmp_path / "data" / "raw" / "labor_law" / "TECH_PDF_1.pdf"
    sha = _create_temp_pdf(
        pdf_path,
        [
            "Article 1 - Texte technique accentué : é, à, è, ê, ç, ù, î, ô.",
            "",
        ],
    )

    doc_meta = {
        "document_id": "TECH_PDF_1",
        "legal_domain": "labor_law",
        "legal_reference": "REF-TECH-1",
        "document_type": "original_text",
        "language": "fr",
        "corpus_scope": "initial_fr_corpus",
        "final_download_url": "https://example.org/tech.pdf",
        "sha256": sha,
        "relative_file_path": "data/raw/labor_law/TECH_PDF_1.pdf",
        "consolidation_date": None,
        "version_status": "original_published",
    }

    entry = extract_single_document(doc_meta, tmp_path)
    assert entry["pages_processed"] == 2
    assert entry["pages_succeeded"] == 1
    assert entry["pages_empty"] == 1
    assert entry["pages_error"] == 0

    pages_file = tmp_path / entry["output_files"]["extracted_pages_jsonl"]["relative_path"]
    records = [json.loads(line) for line in pages_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["page_id"] == "TECH_PDF_1_PAGE_0001"
    assert records[0]["page_index"] == 0
    assert records[0]["page_number"] == 1
    assert "é, à, è, ê, ç, ù, î, ô" in records[0]["raw_text"]
    assert records[0]["source_sha256"] == sha

    assert records[1]["page_id"] == "TECH_PDF_1_PAGE_0002"
    assert records[1]["extraction_status"] == "empty"
    assert "empty_page" in records[1]["quality_flags"]


def test_extract_invalid_pdf_raises(tmp_path: Path) -> None:
    """Vérifie le rejet d'un PDF corrompu ou invalide."""
    bad_pdf = tmp_path / "data" / "raw" / "labor_law" / "BAD.pdf"
    bad_pdf.parent.mkdir(parents=True, exist_ok=True)
    bad_pdf.write_bytes(b"INVALID_PDF_CONTENT")

    doc_meta = {
        "document_id": "BAD",
        "legal_domain": "labor_law",
        "relative_file_path": "data/raw/labor_law/BAD.pdf",
        "sha256": compute_sha256(bad_pdf),
    }
    with pytest.raises(Exception):
        extract_single_document(doc_meta, tmp_path)


def test_extraction_idempotence(tmp_path: Path) -> None:
    """Vérifie qu'une deuxième exécution sans changement ignore la réextraction."""
    pdf_path = tmp_path / "data" / "raw" / "labor_law" / "IDEM_1.pdf"
    sha = _create_temp_pdf(pdf_path, ["Contenu technique de test pour idempotence."])

    raw_manifest_path = tmp_path / "data" / "raw" / "metadata" / "raw_manifest.json"
    raw_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    raw_manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "document_id": "IDEM_1",
                        "legal_domain": "labor_law",
                        "legal_reference": "REF-IDEM",
                        "document_type": "original_text",
                        "language": "fr",
                        "corpus_scope": "initial_fr_corpus",
                        "pdf_classification": "text_based",
                        "integrity_status": "valid",
                        "final_download_url": "https://example.org/idem.pdf",
                        "sha256": sha,
                        "relative_file_path": "data/raw/labor_law/IDEM_1.pdf",
                        "consolidation_date": None,
                        "version_status": "original_published",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    m1 = run_extraction_pipeline(tmp_path, raw_manifest_path)
    assert m1["documents"][0]["extraction_status"] == "extracted"

    m2 = run_extraction_pipeline(tmp_path, raw_manifest_path)
    assert m2["documents"][0]["extraction_status"] == "skipped_idempotent"
