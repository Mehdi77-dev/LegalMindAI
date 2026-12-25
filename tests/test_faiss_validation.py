"""Tests de validation FAISS vs NumPy et intégrité des artefacts Phase 5D."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import __path__ as _scripts_pkg  # noqa: F401
from src.retrieval.vector_index import build_flat_ip_index, normalize_l2_vectors, search_faiss_index

ROOT = Path(__file__).resolve().parents[1]


def test_faiss_matches_numpy_exact_search() -> None:
    rng = np.random.default_rng(123)
    corpus = normalize_l2_vectors(rng.normal(size=(50, 32)).astype(np.float32))
    index = build_flat_ip_index(corpus)
    query = normalize_l2_vectors(rng.normal(size=(1, 32)).astype(np.float32))

    f_scores, f_ids = search_faiss_index(index, query, top_k=10)
    np_scores_all = corpus @ query.reshape(-1)
    np_ids = np.argsort(-np_scores_all, kind="mergesort")[:10]
    np_scores = np_scores_all[np_ids]

    assert np.array_equal(f_ids[0], np_ids)
    assert np.allclose(f_scores[0], np_scores, atol=1e-5)


def test_built_faiss_manifest_and_mapping_if_present() -> None:
    manifest_p = ROOT / "artifacts" / "indexes" / "faiss_index_manifest.json"
    if not manifest_p.exists():
        return
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["mapped_rows"] == 1977
    assert set(manifest["indexes"].keys()) == {"multilingual_e5_small", "multilingual_e5_base", "bge_m3"}
    for mkey, info in manifest["indexes"].items():
        assert info["ntotal"] == 1977
        assert info["index_type"] == "IndexFlatIP"
