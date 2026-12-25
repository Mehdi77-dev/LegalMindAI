"""Tests hors réseau de cohérence du manifeste d'extraction (Phase 3A)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_MANIFEST_PATH = PROJECT_ROOT / "data" / "interim" / "metadata" / "extraction_manifest.json"


def test_extraction_manifest_covers_10_textual_docs_and_exclusions() -> None:
    """Vérifie les 10 documents extraits, les 2 exclusions et les 535 pages."""
    assert EXTRACTION_MANIFEST_PATH.is_file()
    with EXTRACTION_MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    docs = manifest["documents"]
    assert len(docs) == 10
    doc_ids = {d["document_id"] for d in docs}
    assert "CON_LAW_31_08" not in doc_ids
    assert "CON_LAW_31_08_AR_REF" not in doc_ids

    excluded_ids = {e["document_id"] for e in manifest["excluded_documents"]}
    assert excluded_ids == {"CON_LAW_31_08", "CON_LAW_31_08_AR_REF"}

    assert sum(d["pages_processed"] for d in docs) == 535
    assert sum(d["pages_error"] for d in docs) == 0


def test_extraction_jsonl_files_and_unique_page_ids() -> None:
    """Vérifie l'existence des fichiers générés et l'unicité des page_id."""
    with EXTRACTION_MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    seen_page_ids: set[str] = set()
    for doc_entry in manifest["documents"]:
        out_files = doc_entry["output_files"]
        for info in out_files.values():
            assert (PROJECT_ROOT / info["relative_path"]).is_file()

        pages_path = PROJECT_ROOT / out_files["extracted_pages_jsonl"]["relative_path"]
        with pages_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                rec = json.loads(line)
                assert rec["page_index"] == idx
                assert rec["page_number"] == idx + 1
                pid = rec["page_id"]
                assert pid not in seen_page_ids, f"page_id dupliqué : {pid}"
                seen_page_ids.add(pid)

    assert len(seen_page_ids) == 535
