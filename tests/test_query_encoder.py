"""Tests unitaires (avec mocks) pour ``src.retrieval.query_encoder``."""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval.query_encoder import PrecomputedQueryEncoder, resolve_model_key


def test_resolve_model_key_and_precomputed_encoder() -> None:
    assert resolve_model_key("multilingual-e5-small") == "multilingual_e5_small"
    assert resolve_model_key("BAAI/bge-m3") == "bge_m3"
    with pytest.raises(ValueError, match="Modèle inconnu"):
        resolve_model_key("unknown-model")

    vec = np.ones(384, dtype=np.float32)
    enc = PrecomputedQueryEncoder("multilingual-e5-small", {"Quel est le délai de préavis ?": vec})
    res = enc.encode_query("Quel est le délai de préavis ?")
    assert res.dim == 384
    assert res.commit_hash == "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    assert np.isclose(np.linalg.norm(res.vector), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="vide"):
        enc.encode_query("   ")

    bad_enc = PrecomputedQueryEncoder("multilingual-e5-small", {"q": np.ones(128, dtype=np.float32)})
    with pytest.raises(ValueError, match="Dimension invalide"):
        bad_enc.encode_query("q")
