"""Tests unitaires hors-ligne pour la préparation Phase 5C.1 (corpus canonique, bundle, notebook, import)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_canonical_chunks_and_embedding_input_bundle() -> None:
    canon_path = ROOT / "data" / "interim" / "chunking_colab" / "canonical_chunks.jsonl"
    assert canon_path.exists()
    lines = [json.loads(l) for l in canon_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1977
    parents = {r["parent_article_id"] for r in lines}
    assert len(parents) == 1944
    assert all(not r["canonical_text"].startswith("passage: ") for r in lines)
    assert all(int(r["e5_base_token_count"]) <= 512 for r in lines)
    assert all(r["legal_domain"] != "consumer_protection" for r in lines)

    bundle_zip = ROOT / "artifacts" / "colab" / "embedding_input_bundle.zip"
    assert bundle_zip.exists()
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
        assert "metadata/canonical_chunks.jsonl" in names
        assert "configs/embedding_candidates.yaml" in names
        assert "configs/encoding_config.json" in names
        assert "bundle_manifest.json" in names
        assert not any(n.endswith(".pdf") or ".env" in n for n in names)


def test_colab_embeddings_notebook_syntax_and_sequential_loading() -> None:
    nb_path = ROOT / "notebooks" / "04_embeddings_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 10
    code_src = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src)
            code_src.append(src)
    joined = "\n".join(code_src)
    assert "torch.inference_mode()" in joined
    assert "torch.cuda.empty_cache()" in joined
    assert "allow_pickle=False" in joined


def test_import_colab_embedding_results_security_validation_and_idempotence(tmp_path: Path) -> None:
    script_path = ROOT / "scripts" / "18_import_colab_embedding_results.py"
    spec = importlib.util.spec_from_file_location("import_colab_embeddings", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    eligible_pq = tmp_path / "retrieval_eligible.parquet"
    pd.DataFrame([{"article_id": "LAB_LAW_65_99_ART_0001"}]).to_parquet(eligible_pq, index=False)

    # 1. Rejet fichier hors liste blanche
    bad_zip = tmp_path / "bad_wl.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("unexpected.txt", "nope")
    with pytest.raises(ValueError, match="hors liste blanche"):
        mod.import_colab_embedding_results(bad_zip, eligible_pq, tmp_path / "emb", tmp_path / "rep")

    # 2. Importation valide + idempotence
    def _npy_bytes(dim: int) -> bytes:
        arr = np.ones((1, dim), dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return buf.getvalue()

    canon_rec = {
        "chunk_id": "LAB_LAW_65_99_ART_0001__canonical_512__C000",
        "parent_article_id": "LAB_LAW_65_99_ART_0001",
        "document_id": "LAB_LAW_65_99",
        "legal_domain": "labor_law",
    }
    map_rec = {"row_index": 0, **canon_rec}

    payloads = {
        "embeddings/multilingual_e5_small.npy": _npy_bytes(384),
        "embeddings/multilingual_e5_base.npy": _npy_bytes(768),
        "embeddings/bge_m3.npy": _npy_bytes(1024),
        "metadata/canonical_chunks.jsonl": (json.dumps(canon_rec) + "\n").encode("utf-8"),
        "metadata/embedding_row_mapping.jsonl": (json.dumps(map_rec) + "\n").encode("utf-8"),
        "metadata/embedding_validation_report.json": b"{}",
        "metadata/encoding_benchmark.csv": b"model_key,dim\nbge_m3,1024\n",
        "reports/embedding_generation_report.md": b"# Report\n",
    }
    manifest = {
        "files": {
            k: {"size_bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()}
            for k, v in payloads.items()
        }
    }
    good_zip = tmp_path / "good_emb.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        for k, v in payloads.items():
            zf.writestr(k, v)
        zf.writestr("metadata/embedding_manifest.json", json.dumps(manifest))

    res1 = mod.import_colab_embedding_results(good_zip, eligible_pq, tmp_path / "emb", tmp_path / "rep")
    assert res1["files_written"] == 9
    res2 = mod.import_colab_embedding_results(good_zip, eligible_pq, tmp_path / "emb", tmp_path / "rep")
    assert res2["files_written"] == 0
    assert res2["files_skipped_identical"] == 9
