"""Tests hors réseau de cohérence du manifeste brut (Phase 2B)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

from src.ingestion.downloader import MANIFEST_FIELDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_JSON_PATH = PROJECT_ROOT / "data" / "raw" / "metadata" / "raw_manifest.json"
MANIFEST_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "metadata" / "raw_manifest.csv"
CATALOG_PATH = PROJECT_ROOT / "configs" / "legal_sources.yaml"


def test_manifest_files_exist_and_consistent_counts() -> None:
    """Vérifie l'existence des manifestes JSON et CSV et leur concordance."""
    assert MANIFEST_JSON_PATH.is_file()
    assert MANIFEST_CSV_PATH.is_file()

    with MANIFEST_JSON_PATH.open("r", encoding="utf-8") as jf:
        manifest = json.load(jf)

    with MANIFEST_CSV_PATH.open("r", encoding="utf-8", newline="") as cf:
        csv_rows = list(csv.DictReader(cf))

    docs = manifest["documents"]
    assert len(docs) == 12
    assert len(csv_rows) == 12
    assert set(csv_rows[0].keys()) == set(MANIFEST_FIELDS)


def test_manifest_matches_authorized_catalog_and_files_exist() -> None:
    """Vérifie la cohérence entre legal_sources.yaml, le manifeste et le disque."""
    with CATALOG_PATH.open("r", encoding="utf-8") as cf:
        catalog = yaml.safe_load(cf)
    with MANIFEST_JSON_PATH.open("r", encoding="utf-8") as jf:
        manifest = json.load(jf)

    expected_ids = {
        d["document_id"]
        for d in catalog["documents"]
        if d.get("access_status") == "verified_pdf" and d.get("download_url")
    }
    manifest_docs = {d["document_id"]: d for d in manifest["documents"]}
    assert set(manifest_docs.keys()) == expected_ids

    for doc_id, rec in manifest_docs.items():
        rel_path = Path(rec["relative_file_path"])
        assert not rel_path.is_absolute(), f"Chemin absolu interdit : {rel_path}"
        assert (PROJECT_ROOT / rel_path).is_file(), f"PDF manquant sur disque : {rel_path}"
        assert rec["integrity_status"] == "valid", f"Intégrité invalide pour {doc_id}"
        assert rec["sha256"] and len(rec["sha256"]) == 64

    # Séparation stricte de la référence arabe
    assert manifest_docs["CON_LAW_31_08_AR_REF"]["relative_file_path"] == "data/raw/references/ar/CON_LAW_31_08_AR_REF.pdf"
