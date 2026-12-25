"""Tests unitaires pour ``src.retrieval.index_metadata``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.retrieval.index_metadata import (
    build_index_row_mapping,
    check_existing_indexes_idempotent,
    load_index_row_mapping,
    sha256_file,
)


def test_build_mapping_rejects_ocr_and_checks_idempotence(tmp_path: Path) -> None:
    canon = tmp_path / "canonical_chunks.jsonl"
    row_map = tmp_path / "embedding_row_mapping.jsonl"
    out_map = tmp_path / "index_row_mapping.jsonl"

    rec = {
        "chunk_id": "LAB_LAW_65_99_ART_0001__canonical_512__C000",
        "parent_article_id": "LAB_LAW_65_99_ART_0001",
        "document_id": "LAB_LAW_65_99",
        "article_number": "1",
        "legal_domain": "labor_law",
        "source_page_ids": ["LAB_LAW_65_99_PAGE_0011"],
        "source_sha256": "abc",
    }
    canon.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    row_map.write_text(json.dumps({"row_index": 0, "chunk_id": rec["chunk_id"]}) + "\n", encoding="utf-8")

    rows = build_index_row_mapping(canon, row_map, {"LAB_LAW_65_99_ART_0001"}, out_map)
    assert len(rows) == 1
    assert rows[0]["faiss_row_id"] == 0
    loaded = load_index_row_mapping(out_map, expected_ntotal=1)
    assert loaded[0]["chunk_id"] == rec["chunk_id"]

    # Rejet OCR
    ocr_rec = {**rec, "parent_article_id": "CON_LAW_31_08_ART_0001", "legal_domain": "consumer_protection"}
    canon.write_text(json.dumps(ocr_rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non éligible"):
        build_index_row_mapping(canon, row_map, {"LAB_LAW_65_99_ART_0001"}, out_map)

    # Idempotence
    idx_file = tmp_path / "dummy.faiss"
    idx_file.write_bytes(b"faiss")
    manifest_p = tmp_path / "faiss_index_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "config_signature": "cfg1",
                "input_sha256": {"a": "h1"},
                "outputs": {"dummy.faiss": {"sha256": sha256_file(idx_file)}},
            }
        ),
        encoding="utf-8",
    )
    assert check_existing_indexes_idempotent(manifest_p, {"a": "h1"}, "cfg1", tmp_path) is True
    assert check_existing_indexes_idempotent(manifest_p, {"a": "h2"}, "cfg1", tmp_path) is False
