"""Tests unitaires hors-ligne pour la préparation Phase 5B.1 (bundle, notebook, import)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.retrieval.chunking_utils import (
    REQUIRED_CHUNK_FIELDS,
    chunk_article_text,
    count_tokens_exact,
    format_article_header,
    make_chunk_id,
)

ROOT = Path(__file__).resolve().parents[1]


class _OfflineWhitespaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        tokens = text.split()
        extra = 2 if add_special_tokens else 0
        return list(range(len(tokens) + extra))


def test_chunking_utils_no_silent_truncation_and_offsets() -> None:
    tok = _OfflineWhitespaceTokenizer()
    text = ("Premier paragraphe juridique avec plusieurs mots.\n\n" * 6).strip()
    header = format_article_header("LAB_LAW_65_99", "labor_law", "1")
    total_tok, exceeds = count_tokens_exact(tok, text, max_limit=20)
    assert total_tok > 20
    assert exceeds is True

    chunks = chunk_article_text(
        text,
        tok,
        max_tokens=30,
        overlap_tokens=6,
        strategy="legal_structure_aware",
        prefix="passage: ",
        header=header,
    )
    assert len(chunks) >= 2
    assert all(c["token_count"] <= 30 for c in chunks)
    assert chunks[0]["start_offset"] == 0
    assert chunks[-1]["end_offset"] == len(text)
    assert make_chunk_id("LAB_LAW_65_99_ART_0001", "legal_structure_aware", 0).endswith("__c000") or "C000" in make_chunk_id("LAB_LAW_65_99_ART_0001", "legal_structure_aware", 0)


def test_colab_chunking_input_bundle_contents_and_scope() -> None:
    bundle_zip = ROOT / "artifacts" / "colab" / "chunking_input_bundle.zip"
    assert bundle_zip.exists()
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
        assert "data/processed/subsets/retrieval_eligible.parquet" in names
        assert "configs/embedding_candidates.yaml" in names
        assert "bundle_manifest.json" in names
        assert not any(n.endswith(".pdf") or ".env" in n for n in names)
        b_manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        assert b_manifest["eligible_articles_count"] == 1944
        assert b_manifest["excluded_ocr_verified"] is True


def test_colab_notebook_structure_syntax_and_no_model_weights() -> None:
    nb_path = ROOT / "notebooks" / "03_tokenization_chunking_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 12
    full_code = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src)
            full_code.append(src)
    joined = "\n".join(full_code)
    assert "AutoTokenizer" in joined
    assert "AutoModel" not in joined


def test_import_colab_chunking_results_security_and_idempotence(tmp_path: Path) -> None:
    script_path = ROOT / "scripts" / "16_import_colab_chunking_results.py"
    spec = importlib.util.spec_from_file_location("import_colab_chunking", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    eligible_pq = tmp_path / "retrieval_eligible.parquet"
    pd.DataFrame([{"article_id": "LAB_LAW_65_99_ART_0001"}]).to_parquet(eligible_pq, index=False)

    # 1. Rejet path traversal
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "oops")
    with pytest.raises(ValueError, match="Chemin dangereux"):
        mod.import_colab_chunking_results(bad_zip, eligible_pq, tmp_path / "interim", tmp_path / "reports")

    # 2. Importation valide + idempotence
    good_zip = tmp_path / "good.zip"
    chunk_rec = {f: "val" for f in REQUIRED_CHUNK_FIELDS}
    chunk_rec.update(
        {
            "chunk_id": "LAB_LAW_65_99_ART_0001__test__C000",
            "parent_article_id": "LAB_LAW_65_99_ART_0001",
            "document_id": "LAB_LAW_65_99",
            "legal_domain": "labor_law",
            "chunk_index": 0,
            "token_count": 12,
            "source_page_ids": ["LAB_LAW_65_99_PAGE_0011"],
            "source_fragments": ["frag1"],
            "start_offset": 0,
            "end_offset": 20,
        }
    )
    files_payload = {
        "article_token_statistics.csv": b"article_id,real_tokens\nLAB_LAW_65_99_ART_0001,12\n",
        "tokenization_summary.json": b"{}",
        "chunking_comparison.csv": b"model_key,total_chunks\nbge_m3,1\n",
        "chunks/bge_m3__legal_structure_aware__512.jsonl": (json.dumps(chunk_rec) + "\n").encode("utf-8"),
    }
    manifest = {
        "files": {
            k: {"size_bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()}
            for k, v in files_payload.items()
        }
    }
    with zipfile.ZipFile(good_zip, "w") as zf:
        for k, v in files_payload.items():
            zf.writestr(k, v)
        zf.writestr("output_manifest.json", json.dumps(manifest))

    res1 = mod.import_colab_chunking_results(good_zip, eligible_pq, tmp_path / "interim", tmp_path / "reports")
    assert res1["files_written"] == 5
    res2 = mod.import_colab_chunking_results(good_zip, eligible_pq, tmp_path / "interim", tmp_path / "reports")
    assert res2["files_written"] == 0
    assert res2["files_skipped_identical"] == 5
