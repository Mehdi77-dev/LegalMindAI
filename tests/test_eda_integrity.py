"""Tests de régression pour la vérification d'intégrité SHA-256 de l'EDA (Phase 4)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _load_eda_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "14_analyze_legal_corpus.py"
    spec = importlib.util.spec_from_file_location("analyze_legal_corpus_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_processed_integrity_valid_and_rejects_empty_or_mismatch(tmp_path: Path) -> None:
    mod = _load_eda_script_module()

    data_file = tmp_path / "data" / "processed" / "sample.parquet"
    data_file.parent.mkdir(parents=True, exist_ok=True)
    content = b"legalmind-sample-bytes"
    data_file.write_bytes(content)
    expected_sha = hashlib.sha256(content).hexdigest()

    manifest_path = tmp_path / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_version": "1.0.0",
                "output_sha256": {"data/processed/sample.parquet": expected_sha},
            }
        ),
        encoding="utf-8",
    )

    res = mod._verify_processed_integrity(manifest_path, project_root=tmp_path)
    assert "data/processed/sample.parquet" in res["verified_files"]
    assert res["verified_files"]["data/processed/sample.parquet"]["verified"] is True

    # Empty output_sha256 must not be accepted silently
    manifest_path.write_text(json.dumps({"dataset_version": "1.0.0", "output_sha256": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="output_sha256"):
        mod._verify_processed_integrity(manifest_path, project_root=tmp_path)

    # Hash mismatch must raise ValueError
    manifest_path.write_text(
        json.dumps({"dataset_version": "1.0.0", "output_sha256": {"data/processed/sample.parquet": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incohérence SHA-256"):
        mod._verify_processed_integrity(manifest_path, project_root=tmp_path)
