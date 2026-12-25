"""Tests unitaires légers pour la préparation et l'importation Colab Phase 5E."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_search_input_bundle_contents() -> None:
    bundle = ROOT / "artifacts" / "colab" / "search_input_bundle.zip"
    assert bundle.exists()
    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
        assert {
            "exploratory_queries.jsonl",
            "sample_chunks.jsonl",
            "sample_doc_vectors.npy",
            "configs/model_revisions.yaml",
            "bundle_manifest.json",
        }.issubset(names)
        doc_vecs = np.load(io.BytesIO(zf.read("sample_doc_vectors.npy")), allow_pickle=False)
        assert doc_vecs.shape == (10, 384)


def test_colab_search_notebook_syntax_and_pinned_commit() -> None:
    nb_path = ROOT / "notebooks" / "05_semantic_search_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 11
    code_src = []
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            ast.parse(s)
            code_src.append(s)
    joined = "\n".join(code_src)
    assert "614241f622f53c4eeff9890bdc4f31cfecc418b3" in joined


def test_import_colab_search_results_security_and_execution(tmp_path: Path) -> None:
    script_path = ROOT / "scripts" / "23_import_colab_search_results.py"
    spec = importlib.util.spec_from_file_location("import_colab_search", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="Chemin dangereux"):
        mod.import_and_run_colab_search(bad_zip)

    # Test rejet révision incorrecte
    wrong_rev_zip = tmp_path / "wrong_rev.zip"
    q_meta = {"row_index": 0, "query_id": "Q1", "category": "test", "query": "délai préavis", "domain": None}
    q_vec = np.ones((1, 384), dtype=np.float32)
    q_vec /= np.linalg.norm(q_vec, axis=1, keepdims=True)
    buf = io.BytesIO()
    np.save(buf, q_vec, allow_pickle=False)
    payloads = {
        "query_vectors.npy": buf.getvalue(),
        "query_metadata.jsonl": (json.dumps(q_meta) + "\n").encode("utf-8"),
        "compatibility_report.json": b"{}",
    }
    manifest = {
        "model_id": "intfloat/multilingual-e5-small",
        "commit_hash": "0000000000000000000000000000000000000000",
        "files": {k: {"size_bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in payloads.items()},
    }
    with zipfile.ZipFile(wrong_rev_zip, "w") as zf:
        for k, v in payloads.items():
            zf.writestr(k, v)
        zf.writestr("search_output_manifest.json", json.dumps(manifest))

    with pytest.raises(ValueError, match="Révision du modèle invalide"):
        mod.import_and_run_colab_search(wrong_rev_zip)
