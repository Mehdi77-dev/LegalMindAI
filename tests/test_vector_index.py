"""Tests unitaires pour ``src.retrieval.vector_index``."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pytest

from src.retrieval.vector_index import (
    build_flat_ip_index,
    compute_cosine_similarity_float64,
    load_and_normalize_vectors,
    load_faiss_index,
    normalize_l2_vectors,
    save_faiss_index,
    search_faiss_index,
)


def test_l2_normalization_and_invalid_inputs(tmp_path: Path) -> None:
    vecs = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    normed = normalize_l2_vectors(vecs)
    assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-5)

    # Original non modifié
    assert vecs[0, 0] == 3.0

    with pytest.raises(ValueError, match="Vecteur nul"):
        normalize_l2_vectors(np.array([[0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="NaN"):
        normalize_l2_vectors(np.array([[np.nan, 1.0]], dtype=np.float32))

    npy_p = tmp_path / "m.npy"
    np.save(npy_p, vecs, allow_pickle=False)
    loaded = load_and_normalize_vectors(npy_p, expected_dim=2, expected_count=2)
    assert loaded.dtype == np.float32 and loaded.flags["C_CONTIGUOUS"]


def test_build_save_reload_and_search_flat_ip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(20, 16)).astype(np.float32)
    index = build_flat_ip_index(vecs)
    assert isinstance(index, faiss.IndexFlatIP)
    assert index.d == 16
    assert index.ntotal == 20
    assert index.is_trained

    out_p = save_faiss_index(index, tmp_path / "test.faiss")
    reloaded = load_faiss_index(out_p, expected_dim=16, expected_ntotal=20)
    scores, ids = search_faiss_index(reloaded, vecs[3], top_k=5)
    assert ids[0, 0] == 3
    assert np.isclose(scores[0, 0], 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="Dimension"):
        search_faiss_index(reloaded, np.ones((1, 8), dtype=np.float32), top_k=3)
    with pytest.raises(ValueError, match="supérieur"):
        search_faiss_index(reloaded, vecs[0], top_k=25)


def test_cosine_similarity_float64_handles_imperfect_fp16_norms() -> None:
    a = np.array([[1.0004, 0.0], [0.6, 0.8]], dtype=np.float32)
    b = np.array([[1.0003, 0.0], [0.6002, 0.8002]], dtype=np.float32)
    raw_dot = np.sum(a * b, axis=1)
    assert raw_dot[0] > 1.0  # Démonstration du dépassement sans division par les normes
    cos = compute_cosine_similarity_float64(a, b)
    assert np.all(cos <= 1.0 + 1e-12)
    assert np.isclose(cos[0], 1.0, atol=1e-12)
