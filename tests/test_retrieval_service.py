"""Tests unitaires (avec encodeur simulé) pour ``src.retrieval.retrieval_service``."""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval.query_encoder import PrecomputedQueryEncoder
from src.retrieval.retrieval_service import LegalRetrievalService


def test_retrieval_service_returns_enriched_articles_and_rejects_empty_query() -> None:
    q = "Quel est le délai de préavis ?"
    vec = np.ones(384, dtype=np.float32)
    mock_encoder = PrecomputedQueryEncoder("multilingual-e5-small", {q: vec})

    svc = LegalRetrievalService(model_name="multilingual-e5-small", encoder=mock_encoder)
    try:
        out = svc.search(q, top_k=3, mode="articles")
        assert len(out["results"]) == 3
        first = out["results"][0]
        required_keys = {
            "rank",
            "similarity_score",
            "chunk_id",
            "chunk_text",
            "parent_article_id",
            "article_number",
            "document_id",
            "document_title",
            "legal_domain",
            "page_start",
            "page_end",
            "source_url",
            "consolidation_date",
            "version_status",
            "legal_currency_status",
            "extraction_method",
        }
        assert required_keys.issubset(first.keys())
        assert all(r["legal_domain"] != "consumer_protection" for r in out["results"])

        with pytest.raises(ValueError, match="vide"):
            svc.search("   ", top_k=3)
    finally:
        svc.close()
