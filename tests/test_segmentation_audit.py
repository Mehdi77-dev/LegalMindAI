"""Tests hors réseau de cohérence globale de la segmentation (Phase 3C)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "11_audit_legal_segmentation.py"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_seg", AUDIT_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_segmentation_manifests_and_arabic_exclusion() -> None:
    """Vérifie les manifestes 3C et l'exclusion de la référence arabe."""
    meta_dir = PROJECT_ROOT / "data" / "interim" / "metadata"
    clean_m = json.loads((meta_dir / "cleaning_manifest.json").read_text(encoding="utf-8"))
    seg_m = json.loads((meta_dir / "segmentation_manifest.json").read_text(encoding="utf-8"))

    assert clean_m["total_documents"] == 11
    assert clean_m["total_pages"] == 560
    assert seg_m["total_documents"] == 11
    assert not any("AR_REF" in d["document_id"] for d in seg_m["documents"])


def test_segmentation_audit_report_consistency() -> None:
    """Vérifie l'absence de doublons, d'articles vides et la couverture >= 99%."""
    mod = _load_audit_module()
    report = mod.audit_segmentation(PROJECT_ROOT)

    assert report["documents_processed"] == 11
    assert report["pages_processed"] == 560
    assert report["total_articles"] == 2150
    assert report["articles_by_domain"] == {
        "consumer_protection": 206,
        "labor_law": 628,
        "obligations_contracts": 1316,
    }
    assert report["article_id_collisions"] == 0
    assert report["duplicate_article_ids"] == []
    assert report["empty_articles"] == 0
    assert report["overall_coverage_ratio_vs_cleaned"] >= 0.99
    assert report["review_required_articles"] == 203
