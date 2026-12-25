"""Service unifié de recherche sémantique avec enrichissement des métadonnées juridiques (Phase 5E)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.retrieval.query_encoder import BaseQueryEncoder, SubprocessQueryEncoder, resolve_model_key
from src.retrieval.semantic_search import SemanticSearchEngine


class LegalRetrievalService:
    """Orchestre validation, encodage de question, recherche FAISS et hydratation des articles parents."""

    def __init__(
        self,
        model_name: str = "multilingual-e5-small",
        project_root: Path | None = None,
        encoder: BaseQueryEncoder | None = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.model_key = resolve_model_key(model_name)
        self.engine = SemanticSearchEngine(model_name=self.model_key, project_root=self.project_root)
        self.encoder: BaseQueryEncoder = encoder or SubprocessQueryEncoder(
            model_name=self.model_key,
            project_root=self.project_root,
        )
        self.engine.verify_encoder_compatibility(self.encoder)

        # Chargement des textes de chunks canoniques et des métadonnées articles éligibles
        canon_path = self.project_root / "artifacts" / "embeddings" / "metadata" / "canonical_chunks.jsonl"
        self._chunk_text_by_id: dict[str, str] = {}
        for line in canon_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self._chunk_text_by_id[str(rec["chunk_id"])] = str(rec["canonical_text"])

        eligible_pq = self.project_root / "data" / "processed" / "subsets" / "retrieval_eligible.parquet"
        df_elig = pd.read_parquet(eligible_pq)
        if (df_elig["legal_domain"] == "consumer_protection").any():
            raise ValueError("Fuite OCR détectée dans retrieval_eligible.parquet.")

        self._article_meta: dict[str, dict[str, Any]] = {}
        for row in df_elig.itertuples(index=False):
            self._article_meta[str(row.article_id)] = {
                "document_title": row.document_title,
                "page_start": int(row.page_start),
                "page_end": int(row.page_end),
                "source_url": row.source_url,
                "consolidation_date": row.consolidation_date,
                "version_status": row.version_status,
                "legal_currency_status": row.legal_currency_status,
                "extraction_method": row.extraction_method,
            }

    def search(
        self,
        query: str,
        top_k: int = 5,
        domain: str | None = None,
        mode: str = "articles",
    ) -> dict[str, Any]:
        """Exécute la recherche sémantique complète.

        ``mode='articles'`` retourne les Top-K articles parents distincts (score maximal
        parmi les chunks d'un même article). ``mode='chunks'`` retourne les Top-K chunks.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("La question juridique ne peut pas être vide.")
        if mode not in ("articles", "chunks"):
            raise ValueError(f"Mode invalide : {mode!r} (attendu 'articles' ou 'chunks').")

        t_total0 = time.perf_counter()
        encoded = self.encoder.encode_query(query)
        search_out = self.engine.search_vector(
            encoded.vector,
            top_k=top_k,
            domain=domain,
            group_by_parent=(mode == "articles"),
        )

        enriched_results: list[dict[str, Any]] = []
        for hit in search_out["results"]:
            pid = hit["parent_article_id"]
            art_meta = self._article_meta[pid]
            enriched_results.append(
                {
                    "rank": hit["rank"],
                    "similarity_score": hit["similarity_score"],
                    "chunk_id": hit["chunk_id"],
                    "chunk_text": self._chunk_text_by_id[hit["chunk_id"]],
                    "parent_article_id": pid,
                    "article_number": hit["article_number"],
                    "document_id": hit["document_id"],
                    "document_title": art_meta["document_title"],
                    "legal_domain": hit["legal_domain"],
                    "page_start": art_meta["page_start"],
                    "page_end": art_meta["page_end"],
                    "source_url": art_meta["source_url"],
                    "consolidation_date": art_meta["consolidation_date"],
                    "version_status": art_meta["version_status"],
                    "legal_currency_status": art_meta["legal_currency_status"],
                    "extraction_method": art_meta["extraction_method"],
                }
            )

        total_time_ms = round((time.perf_counter() - t_total0) * 1000.0, 3)

        return {
            "query": query,
            "model_key": self.model_key,
            "model_id": self.engine.model_id,
            "model_revision": self.engine.model_revision,
            "mode": mode,
            "domain_filter": domain,
            "top_k": top_k,
            "covered_domains": ["labor_law", "obligations_contracts"],
            "scope_warning": search_out["scope_warning"],
            "timings": {
                "model_load_s": encoded.load_time_s,
                "reused_loaded_model": encoded.reused_loaded_model,
                "query_encode_ms": round(encoded.encode_time_s * 1000.0, 3),
                "faiss_search_ms": search_out["faiss_latency_ms"],
                "total_search_ms": total_time_ms,
                "worker_rss_mb": encoded.rss_mb,
            },
            "results": enriched_results,
        }

    def close(self) -> None:
        self.encoder.close()


def search(
    query: str,
    model: str = "multilingual-e5-small",
    top_k: int = 5,
    domain: str | None = None,
    mode: str = "articles",
) -> dict[str, Any]:
    """Point d'entrée fonctionnel ponctuel ``search(query, model, top_k)``."""
    svc = LegalRetrievalService(model_name=model)
    try:
        return svc.search(query=query, top_k=top_k, domain=domain, mode=mode)
    finally:
        svc.close()
