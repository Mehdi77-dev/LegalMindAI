"""Tests hors réseau de validation du dataset juridique final réel (Phase 3D)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_PATH = PROJECT_ROOT / "scripts" / "13_validate_legal_dataset.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_dataset", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_real_dataset_passes_all_integrity_checks() -> None:
    """Vérifie les 2 150 articles, sous-corpus disjoints, 65/70/79 et exclusion arabe."""
    mod = _load_validator()
    report = mod.validate_legal_dataset(PROJECT_ROOT)

    assert report["validation_status"] == "valid"
    assert report["errors"] == []
    assert report["total_documents"] == 11
    assert report["total_articles_jsonl"] == 2150
    assert report["total_articles_parquet"] == 2150
    assert report["eligible_articles"] == 1944
    assert report["review_required_articles"] == 206
    assert report["ocr_leaks_count"] == 0
    assert report["arabic_reference_excluded"] is True
    assert report["articles_by_domain"] == {
        "labor_law": 628,
        "obligations_contracts": 1316,
        "consumer_protection": 206,
    }


def test_dataset_manifest_and_review_queue_complete() -> None:
    """Vérifie la présence et le contenu du manifeste et de la file de révision."""
    meta_dir = PROJECT_ROOT / "data" / "processed" / "metadata"
    manifest = json.loads((meta_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_articles"] == 2150
    assert manifest["eligible_articles"] == 1944
    assert manifest["excluded_articles"] == 206
    assert "configs/segmentation_corrections.yaml" in manifest["input_sha256"]

    queue_lines = (meta_dir / "dataset_review_queue.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(queue_lines) == 206
