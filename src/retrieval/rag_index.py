"""Dynamic, model-bound FAISS retrieval over the immutable candidate artifacts.

This module deliberately accepts a FAISS-like object by injection, so unit
tests can exercise mapping and parent deduplication without loading a model or
opening FAISS. The Colab runtime supplies the real IndexFlatIP instance.
"""
from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np


class SearchIndex(Protocol):
    d: int
    ntotal: int

    def search(self, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...


class CanonicalFaissRetriever:
    """Validate and query an IndexFlatIP while hydrating canonical passages."""

    def __init__(
        self,
        index: SearchIndex,
        mapping_rows: list[dict[str, Any]],
        chunk_rows: list[dict[str, Any]],
        article_rows: list[dict[str, Any]],
        *,
        model_id: str,
        model_revision: str,
        dimension: int,
        dataset_version: str,
        max_parent_articles: int = 5,
        max_passages_per_parent: int = 2,
    ) -> None:
        self.index = index
        self.model_id = model_id
        self.model_revision = model_revision
        self.dimension = int(dimension)
        self.dataset_version = dataset_version
        self.max_parent_articles = int(max_parent_articles)
        self.max_passages_per_parent = int(max_passages_per_parent)
        if self.dimension < 1 or int(index.d) != self.dimension:
            raise ValueError(f"FAISS dimension mismatch: {getattr(index, 'd', None)} != {dimension}")
        if self.max_parent_articles < 1 or self.max_passages_per_parent < 1:
            raise ValueError("Retrieval limits must be positive")
        if int(index.ntotal) != len(mapping_rows) or not mapping_rows:
            raise ValueError("Index ntotal and row mapping length differ")

        self._chunks: dict[str, dict[str, Any]] = {}
        for chunk in chunk_rows:
            cid = str(chunk.get("chunk_id", ""))
            if not cid or cid in self._chunks:
                raise ValueError(f"Missing or duplicate canonical chunk_id: {cid!r}")
            self._chunks[cid] = chunk
        self._articles: dict[str, dict[str, Any]] = {}
        for article in article_rows:
            aid = str(article.get("article_id", ""))
            if not aid or aid in self._articles:
                raise ValueError(f"Missing or duplicate eligible article_id: {aid!r}")
            if article.get("eligible_for_reliable_retrieval") is not True:
                raise ValueError(f"Ineligible article supplied to RAG: {aid}")
            if article.get("legal_domain") == "consumer_protection" or article.get("document_id") == "CON_LAW_31_08":
                raise ValueError(f"OCR-excluded article supplied to RAG: {aid}")
            self._articles[aid] = article

        self._mapping: list[dict[str, Any]] = []
        seen_chunks: set[str] = set()
        for expected_row, raw in enumerate(mapping_rows):
            row_id = raw.get("row_index", raw.get("faiss_row_id"))
            if row_id is None or int(row_id) != expected_row:
                raise ValueError(f"Mapping row discontinuity at {expected_row}: {row_id!r}")
            cid = str(raw.get("chunk_id", ""))
            pid = str(raw.get("parent_article_id", ""))
            chunk = self._chunks.get(cid)
            if chunk is None or cid in seen_chunks:
                raise ValueError(f"Missing or duplicate mapped chunk: {cid!r}")
            if str(chunk.get("parent_article_id")) != pid:
                raise ValueError(f"Parent article mismatch for chunk {cid}")
            article = self._articles.get(pid)
            if article is None:
                raise ValueError(f"Mapped parent is absent from eligible articles: {pid}")
            chunk_document = str(chunk.get("document_id", ""))
            article_document = str(article.get("document_id", ""))
            chunk_domain = str(chunk.get("legal_domain", ""))
            article_domain = str(article.get("legal_domain", ""))
            chunk_version = str(chunk.get("dataset_version", ""))
            article_version = str(article.get("dataset_version", ""))
            if not chunk_document or chunk_document != article_document:
                raise ValueError(f"Document mismatch between chunk and parent article for {cid}")
            if not chunk_domain or chunk_domain != article_domain:
                raise ValueError(f"Legal domain mismatch between chunk and parent article for {cid}")
            if chunk_version != self.dataset_version or article_version != self.dataset_version:
                raise ValueError(f"Dataset version mismatch between chunk/article and configured corpus for {cid}")
            # The canonical FAISS mapping intentionally has only row_index,
            # chunk_id, and parent_article_id. Hydrate the remaining values
            # from independently checked chunk and article records. If a
            # future mapping adds optional fields, require them to agree.
            for field, source_value in (
                ("document_id", chunk_document),
                ("legal_domain", chunk_domain),
                ("dataset_version", chunk_version),
            ):
                if field in raw and str(raw[field]) != source_value:
                    raise ValueError(f"Mapping {field} mismatch for chunk {cid}")
            if chunk_domain == "consumer_protection" or article_document == "CON_LAW_31_08":
                raise ValueError(f"OCR-excluded domain in FAISS mapping: {cid}")
            seen_chunks.add(cid)
            enriched = dict(raw)
            enriched.update(
                {
                    "document_id": chunk_document,
                    "legal_domain": chunk_domain,
                    "dataset_version": chunk_version,
                }
            )
            self._mapping.append(enriched)
        if seen_chunks != set(self._chunks):
            raise ValueError("Canonical chunk inventory and FAISS mapping differ")

    def verify_encoder(self, encoder: Any) -> None:
        """Reject model, revision, or dimension mismatches before querying FAISS."""
        if getattr(encoder, "model_id", None) != self.model_id:
            raise ValueError("Query encoder model_id does not match the FAISS index")
        revision = getattr(encoder, "revision", getattr(encoder, "commit_hash", None))
        if revision != self.model_revision:
            raise ValueError("Query encoder revision does not match the FAISS index")
        if int(getattr(encoder, "dimension", getattr(encoder, "dim", -1))) != self.dimension:
            raise ValueError("Query encoder dimension does not match the FAISS index")

    @staticmethod
    def _page_numbers(page_ids: Any, article: dict[str, Any]) -> list[int]:
        numbers: set[int] = set()
        for page_id in page_ids or []:
            match = re.search(r"(\d+)$", str(page_id))
            if match:
                numbers.add(int(match.group(1)))
        if numbers:
            return sorted(numbers)
        start, end = article.get("page_start"), article.get("page_end")
        if isinstance(start, int) and isinstance(end, int) and end >= start:
            return list(range(start, end + 1))
        return []

    def search(self, vector: np.ndarray, top_k: int = 5) -> dict[str, Any]:
        if not 1 <= int(top_k) <= self.max_parent_articles:
            raise ValueError(f"top_k must be in [1, {self.max_parent_articles}]")
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.size != self.dimension:
            raise ValueError(f"Query vector dimension {query.size} != {self.dimension}")
        if not np.isfinite(query).all():
            raise ValueError("Query vector contains NaN or Inf")
        norm = float(np.linalg.norm(query.astype(np.float64)))
        if norm <= 1e-12:
            raise ValueError("Query vector is zero")
        query = np.ascontiguousarray((query / norm).reshape(1, -1), dtype=np.float32)

        scores, row_ids = self.index.search(query, int(self.index.ntotal))
        parents: list[dict[str, Any]] = []
        by_parent: dict[str, dict[str, Any]] = {}
        for score, row_id in zip(scores[0], row_ids[0]):
            idx = int(row_id)
            if idx < 0:
                continue
            mapped = self._mapping[idx]
            pid = str(mapped["parent_article_id"])
            article = self._articles[pid]
            if pid not in by_parent:
                if len(parents) >= int(top_k):
                    continue
                parent = {
                    "article_id": pid,
                    "parent_article_id": pid,
                    "article_number": str(article.get("article_number", mapped.get("article_number", ""))),
                    "document_id": str(article.get("document_id", mapped.get("document_id", ""))),
                    "document_title": article.get("document_title"),
                    "legal_reference": article.get("legal_reference"),
                    "legal_domain": article.get("legal_domain"),
                    "source_url": article.get("source_url"),
                    "publication_date": article.get("publication_date"),
                    "consolidation_date": article.get("consolidation_date"),
                    "dataset_version": article.get("dataset_version", self.dataset_version),
                    "rank": len(parents) + 1,
                    "similarity_score": float(score),
                    "passages": [],
                }
                by_parent[pid] = parent
                parents.append(parent)
            parent = by_parent[pid]
            if len(parent["passages"]) >= self.max_passages_per_parent:
                continue
            chunk = self._chunks[str(mapped["chunk_id"])]
            parent["passages"].append(
                {
                    "chunk_id": str(chunk["chunk_id"]),
                    "article_id": pid,
                    "article_number": parent["article_number"],
                    "document_id": parent["document_id"],
                    "document_title": parent["document_title"],
                    "text": str(chunk.get("canonical_text", "")),
                    "source_pages": self._page_numbers(chunk.get("source_page_ids"), article),
                    "source_page_ids": list(chunk.get("source_page_ids") or []),
                    "source_url": parent["source_url"],
                    "dataset_version": parent["dataset_version"],
                    "publication_date": parent["publication_date"],
                    "consolidation_date": parent["consolidation_date"],
                    "similarity_score": float(score),
                    "retrieval_rank": parent["rank"],
                }
            )
        return {"results": parents, "faiss_search_ms": None}
