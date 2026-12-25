"""Tests unitaires hors réseau pour le pipeline de téléchargement (Phase 2B)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
import requests
import yaml

from src.ingestion.downloader import (
    DownloadValidationError,
    _stream_download_to_part,
    resolve_target_path,
    run_download_pipeline,
    select_authorized_documents,
)


def _create_temp_pdf_bytes(text: str = "Document technique de test Phase 2B.") -> bytes:
    """Crée un PDF technique minimal en mémoire via PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _mock_session_with_bytes(payload: bytes, content_type: str = "application/pdf", final_url: str = "https://example.org/doc.pdf") -> MagicMock:
    """Construit une session requests simulée sans accès réseau."""
    response = MagicMock()
    response.status_code = 200
    response.url = final_url
    response.headers = {"Content-Type": content_type}
    response.iter_content.return_value = [payload]
    response.__enter__ = MagicMock(return_value=response)
    response.__exit__ = MagicMock(return_value=False)

    session = MagicMock(spec=requests.Session)
    session.get.return_value = response
    return session


def test_select_authorized_documents_excludes_identified_only() -> None:
    """Vérifie l'inclusion des verified_pdf et l'exclusion des identified_only."""
    docs = [
        {"document_id": "A", "access_status": "verified_pdf", "download_url": "https://ex.org/a.pdf"},
        {"document_id": "B", "access_status": "identified_only", "download_url": None},
        {"document_id": "C", "access_status": "portal_only_unverified_pdf", "download_url": None},
    ]
    selected = select_authorized_documents(docs)
    assert [d["document_id"] for d in selected] == ["A"]


def test_resolve_target_path_separates_fr_and_ar(tmp_path: Path) -> None:
    """Vérifie la séparation entre corpus français et références externes arabes."""
    fr_doc = {"document_id": "LAB_LAW_65_99", "legal_domain": "labor_law", "corpus_scope": "initial_fr_corpus", "language": "fr"}
    ar_doc = {"document_id": "CON_LAW_31_08_AR_REF", "legal_domain": "consumer_protection", "corpus_scope": "external_reference_only", "language": "ar"}

    assert resolve_target_path(tmp_path, fr_doc) == tmp_path / "data" / "raw" / "labor_law" / "LAB_LAW_65_99.pdf"
    assert resolve_target_path(tmp_path, ar_doc) == tmp_path / "data" / "raw" / "references" / "ar" / "CON_LAW_31_08_AR_REF.pdf"


def test_rejects_html_response_and_cleans_part(tmp_path: Path) -> None:
    """Vérifie le rejet d'une réponse HTML déguisée et le nettoyage du .part."""
    part_path = tmp_path / "test.pdf.part"
    session = _mock_session_with_bytes(b"<html><body>404</body></html>", content_type="text/html")

    with pytest.raises(DownloadValidationError):
        _stream_download_to_part("https://example.org/fake.pdf", part_path, session=session)

    assert not part_path.exists()


def test_interrupted_download_leaves_no_part_file(tmp_path: Path) -> None:
    """Vérifie qu'une erreur réseau interrompue ne laisse aucun fichier .part."""
    part_path = tmp_path / "broken.pdf.part"
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.ConnectionError("Connexion interrompue")

    with pytest.raises(RuntimeError):
        _stream_download_to_part("https://example.org/broken.pdf", part_path, session=session)

    assert not part_path.exists()


def test_pipeline_idempotence_and_modified_file_conflict(tmp_path: Path) -> None:
    """Vérifie l'idempotence et le refus d'écrasement si un fichier local est modifié."""
    catalog_path = tmp_path / "legal_sources.yaml"
    catalog = {
        "documents": [
            {
                "document_id": "TECH_DOC_1",
                "title": "Document technique 1",
                "legal_reference": "REF-1",
                "legal_domain": "labor_law",
                "document_type": "original_text",
                "language": "fr",
                "corpus_scope": "initial_fr_corpus",
                "source_page_url": "https://example.org",
                "download_url": "https://example.org/doc1.pdf",
                "access_status": "verified_pdf",
            }
        ]
    }
    catalog_path.write_text(yaml.safe_dump(catalog), encoding="utf-8")

    pdf_bytes = _create_temp_pdf_bytes()
    session = _mock_session_with_bytes(pdf_bytes)

    # 1er passage : téléchargement
    records1, failures1 = run_download_pipeline(tmp_path, catalog_path, session=session)
    assert failures1 == []
    assert records1[0]["download_status"] == "downloaded"
    assert session.get.call_count == 1

    # 2e passage : idempotence (aucun nouvel appel HTTP)
    records2, failures2 = run_download_pipeline(tmp_path, catalog_path, session=session)
    assert failures2 == []
    assert records2[0]["download_status"] == "skipped_existing_unchanged"
    assert session.get.call_count == 1

    # Modification locale du fichier : détection de conflit SHA-256 sans écrasement
    target_pdf = tmp_path / "data" / "raw" / "labor_law" / "TECH_DOC_1.pdf"
    target_pdf.write_bytes(_create_temp_pdf_bytes("Contenu local modifié manuellement."))
    records3, failures3 = run_download_pipeline(tmp_path, catalog_path, session=session)
    assert len(failures3) == 1
    assert records3[0]["download_status"] == "conflict_sha256_mismatch"
