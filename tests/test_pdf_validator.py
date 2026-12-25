"""Tests unitaires hors réseau pour le validateur PDF (Phase 2B)."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from src.ingestion.pdf_validator import (
    classify_pdf_extractability,
    compute_sha256,
    detect_binary_duplicates,
    detect_reference_duplicates,
    validate_pdf_file,
)


def _write_text_pdf(path: Path, pages: list[str]) -> None:
    """Crée un PDF technique temporaire avec du texte sur certaines pages."""
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    doc.save(path)
    doc.close()


def test_validate_valid_text_pdf_and_sha256(tmp_path: Path) -> None:
    """Vérifie la validation complète et le calcul SHA-256 d'un PDF textuel."""
    pdf_path = tmp_path / "valid.pdf"
    _write_text_pdf(pdf_path, ["Page 1 contenant suffisamment de texte extractible pour le test."])

    result = validate_pdf_file(pdf_path)
    assert result.exists is True
    assert result.has_pdf_signature is True
    assert result.is_corrupted is False
    assert result.integrity_status == "valid"
    assert result.page_count == 1
    assert result.text_page_count == 1
    assert result.pdf_classification == "text_based"
    assert result.ocr_required is False
    assert result.sha256 == compute_sha256(pdf_path)


def test_reject_invalid_and_empty_files(tmp_path: Path) -> None:
    """Vérifie le rejet des fichiers absents, vides ou sans signature %PDF-."""
    missing = validate_pdf_file(tmp_path / "missing.pdf")
    assert missing.integrity_status == "missing_file"

    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")
    assert validate_pdf_file(empty_path).integrity_status == "empty_file"

    fake_path = tmp_path / "fake.pdf"
    fake_path.write_bytes(b"NOT_A_PDF_HEADER")
    assert validate_pdf_file(fake_path).integrity_status == "invalid_signature"


def test_classification_heuristics() -> None:
    """Vérifie les classes text_based, scanned, mixed et uncertain."""
    assert classify_pdf_extractability(10, 10, 5000, False, False) == ("text_based", False)
    assert classify_pdf_extractability(10, 0, 0, False, False) == ("scanned", True)
    assert classify_pdf_extractability(10, 5, 1000, False, False) == ("mixed", True)
    assert classify_pdf_extractability(0, 0, 0, True, False) == ("uncertain", True)


def test_duplicate_detection() -> None:
    """Vérifie la détection de doublons binaires (SHA-256) et par référence."""
    records = [
        {"document_id": "DOC_1", "sha256": "abc123", "legal_reference": "Loi n° 65-99"},
        {"document_id": "DOC_2", "sha256": "abc123", "legal_reference": "Loi n° 31-08"},
        {"document_id": "DOC_3", "sha256": "def456", "legal_reference": "loi  n° 65-99"},
    ]
    bin_dups = detect_binary_duplicates(records)
    ref_dups = detect_reference_duplicates(records)

    assert bin_dups == {"abc123": ["DOC_1", "DOC_2"]}
    assert ref_dups == {"loi n° 65-99": ["DOC_1", "DOC_3"]}
