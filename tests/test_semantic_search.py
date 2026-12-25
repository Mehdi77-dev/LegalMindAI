"""Tests unitaires pour ``src.retrieval.semantic_search``."""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval.query_encoder import PrecomputedQueryEncoder
from src.retrieval.semantic_search import SemanticSearchEngine


def test_semantic_search_engine_compatibility_and_scope() -> None:
    engine = SemanticSearchEngine("multilingual-e5-small")
    assert engine.model_revision == "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    assert engine.index.d == 384

    # Incompatibilité de modèle/révision détectée
    wrong_enc = PrecomputedQueryEncoder("bge-m3", {})
    with pytest.raises(ValueError, match="Incompatibilité"):
        engine.verify_encoder_compatibility(wrong_enc)

    # Recherche sur domaine exclu (consumer_protection)
    q = np.ones(384, dtype=np.float32)
    res_excl = engine.search_vector(q, top_k=5, domain="consumer_protection")
    assert res_excl["results"] == []
    assert "consumer_protection" in res_excl["scope_warning"]

    # Recherche filtrée par domaine + regroupement parent
    res_labor = engine.search_vector(q, top_k=5, domain="labor_law", group_by_parent=True)
    assert len(res_labor["results"]) == 5
    assert all(r["legal_domain"] == "labor_law" for r in res_labor["results"])
    parents = [r["parent_article_id"] for r in res_labor["results"]]
    assert len(parents) == len(set(parents))
