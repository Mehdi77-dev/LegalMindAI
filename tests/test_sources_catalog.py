"""Tests unitaires hors ligne pour le catalogue des sources (Phase 2A — LegalMind AI)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_PATH = PROJECT_ROOT / "scripts" / "01_validate_sources_catalog.py"
CATALOG_PATH = PROJECT_ROOT / "configs" / "legal_sources.yaml"
PROJECT_CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"


def _load_validator():
    """Charge dynamiquement le module 01_validate_sources_catalog."""
    spec = importlib.util.spec_from_file_location("validate_sources_catalog", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_file_exists() -> None:
    """Vérifie l'existence de configs/legal_sources.yaml et docs/legal_sources_catalog.md."""
    assert CATALOG_PATH.is_file()
    assert (PROJECT_ROOT / "docs" / "legal_sources_catalog.md").is_file()


def test_catalog_passes_all_quality_checks() -> None:
    """Vérifie que le catalogue respecte toutes les règles de validation sans erreur."""
    validator = _load_validator()
    catalog = validator.load_yaml(CATALOG_PATH)
    project_config = validator.load_yaml(PROJECT_CONFIG_PATH)

    errors = validator.validate_catalog(catalog, project_config)
    assert errors == [], f"Erreurs de validation : {errors}"


def test_all_documents_pending_human_validation() -> None:
    """Vérifie qu'aucun document n'est pré-approuvé pour téléchargement automatique."""
    validator = _load_validator()
    catalog = validator.load_yaml(CATALOG_PATH)
    for doc in catalog["documents"]:
        assert doc["approval_status"] == "pending_human_validation"


def test_no_pdfs_downloaded_in_data_raw() -> None:
    """Vérifie qu'aucun PDF définitif n'a été stocké dans data/raw/ en Phase 2A."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    pdf_files = list(raw_dir.glob("*.pdf"))
    assert pdf_files == [], f"Des fichiers PDF ne doivent pas être dans data/raw en Phase 2A : {pdf_files}"


def test_document_types_distinction() -> None:
    """Vérifie que le catalogue distingue textes originaux, consolidés, modificatifs et décrets."""
    validator = _load_validator()
    catalog = validator.load_yaml(CATALOG_PATH)
    types = {doc["document_type"] for doc in catalog["documents"]}
    assert "original_text" in types
    assert "consolidated_text" in types
    assert "amending_text" in types
    assert "implementing_decree" in types


def test_fundamental_texts_verified_and_reference_separated() -> None:
    """Vérifie les 3 textes fondamentaux FR et la séparation de la référence arabe."""
    validator = _load_validator()
    catalog = validator.load_yaml(CATALOG_PATH)
    docs_by_id = {doc["document_id"]: doc for doc in catalog["documents"]}

    for core_id in ("LAB_LAW_65_99", "OBL_DOC_1913", "CON_LAW_31_08"):
        assert core_id in docs_by_id
        assert docs_by_id[core_id]["corpus_scope"] == "initial_fr_corpus"
        assert docs_by_id[core_id]["language"] == "fr"
        assert docs_by_id[core_id]["access_status"] == "verified_pdf"
        assert docs_by_id[core_id]["download_url"] is not None

    ref_doc = docs_by_id["CON_LAW_31_08_AR_REF"]
    assert ref_doc["corpus_scope"] == "external_reference_only"
    assert ref_doc["language"] == "ar"
    assert ref_doc["access_status"] == "verified_pdf"

