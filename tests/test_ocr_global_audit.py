"""Tests hors réseau de validation des résultats OCR importés et de l'audit global (Phase 3B)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GLOBAL_AUDIT_SCRIPT = PROJECT_ROOT / "scripts" / "08_audit_global_corpus.py"


def _load_global_audit():
    spec = importlib.util.spec_from_file_location("audit_global", GLOBAL_AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_imported_ocr_files_present_and_valid() -> None:
    """Vérifie la présence des 7 fichiers importés de Colab."""
    expected_files = [
        PROJECT_ROOT / "data" / "interim" / "extracted_pages" / "consumer_protection" / "CON_LAW_31_08.jsonl",
        PROJECT_ROOT / "data" / "interim" / "raw_text" / "consumer_protection" / "CON_LAW_31_08.txt",
        PROJECT_ROOT / "data" / "interim" / "layout" / "consumer_protection" / "CON_LAW_31_08.jsonl",
        PROJECT_ROOT / "data" / "interim" / "metadata" / "ocr_manifest.json",
        PROJECT_ROOT / "data" / "interim" / "metadata" / "ocr_quality_report.json",
        PROJECT_ROOT / "data" / "interim" / "metadata" / "ocr_review_queue.jsonl",
        PROJECT_ROOT / "reports" / "ocr_configuration_comparison.md",
    ]
    for fp in expected_files:
        assert fp.is_file(), f"Fichier manquant : {fp}"

    manifest = json.loads((PROJECT_ROOT / "data" / "interim" / "metadata" / "ocr_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == "139a6b3b13853d522107cc8f4e291a67bcbc70114ba2b3a4ba2f9a84b8f630b0"
    assert manifest["pages_processed"] == 25


def test_global_french_corpus_totals_and_integrity() -> None:
    """Vérifie les totaux exacts (11 docs, 560 pages) et l'intégrité 3A + 3B."""
    mod = _load_global_audit()
    audit = mod.run_global_corpus_audit(PROJECT_ROOT)

    assert audit["direct_extraction"]["documents"] == 10
    assert audit["direct_extraction"]["pages"] == 535
    assert audit["direct_extraction"]["characters"] == 953405
    assert audit["direct_extraction"]["words"] == 151405

    assert audit["ocr_extraction"]["documents"] == 1
    assert audit["ocr_extraction"]["pages"] == 25
    assert audit["ocr_extraction"]["characters"] == 128703
    assert audit["ocr_extraction"]["words"] == 20547

    assert audit["total_french_corpus"]["documents"] == 11
    assert audit["total_french_corpus"]["pages"] == 560
    assert audit["total_french_corpus"]["characters"] == 1082108
    assert audit["total_french_corpus"]["words"] == 171952
    assert audit["total_french_corpus"]["unique_page_ids"] == 560

    assert audit["duplicate_page_ids"] == []
    assert audit["raw_pdf_integrity_errors"] == []
    assert audit["phase3a_integrity_errors"] == []
    assert audit["ocr_integrity_errors"] == []
    assert audit["arabic_reference_excluded"] is True
