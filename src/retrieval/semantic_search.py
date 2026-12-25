"""Moteur de recherche sémantique FAISS avec contrôle de compatibilité et de périmètre (Phase 5E)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.retrieval.index_metadata import load_index_row_mapping
from src.retrieval.query_encoder import BaseQueryEncoder, resolve_model_key
from src.retrieval.vector_index import configure_faiss_threads, load_faiss_index, search_faiss_index

COVERED_DOMAINS = {"labor_law", "obligations_contracts"}
EXCLUDED_DOMAINS = {"consumer_protection"}


class SemanticSearchEngine:
    """Encapsule un index FAISS v2, son mapping et la vérification stricte modèle/révision."""

    def __init__(
        self,
        model_name: str = "multilingual-e5-small",
        project_root: Path | None = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.model_key = resolve_model_key(model_name)

        cfg = yaml.safe_load(
            (self.project_root / "configs" / "vector_index.yaml").read_text(encoding="utf-8")
        )["vector_index"]
        configure_faiss_threads(int(cfg.get("omp_num_threads", 4)))

        indexes_dir = self.project_root / cfg["paths"]["indexes_dir"]
        manifest_path = self.project_root / cfg["paths"]["faiss_index_manifest"]
        mapping_path = self.project_root / cfg["paths"]["index_row_mapping"]

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.model_key not in manifest["indexes"]:
            raise ValueError(f"Index introuvable dans faiss_index_manifest.json : {self.model_key}")

        idx_meta = manifest["indexes"][self.model_key]
        self.model_id: str = str(idx_meta["model_id"])
        self.model_revision: str | None = idx_meta.get("model_revision")
        if not self.model_revision:
            raise ValueError(
                f"Révision de modèle nulle dans faiss_index_manifest.json pour {self.model_key}."
            )

        self.expected_dim = int(idx_meta["dim"])
        self.expected_ntotal = int(idx_meta["ntotal"])
        self.index = load_faiss_index(
            indexes_dir / idx_meta["faiss_file"],
            expected_dim=self.expected_dim,
            expected_ntotal=self.expected_ntotal,
        )
        self.mapping_rows = load_index_row_mapping(mapping_path, expected_ntotal=self.expected_ntotal)

        # Contrôle strict : aucun article OCR dans le mapping actif
        for row in self.mapping_rows:
            if row["legal_domain"] in EXCLUDED_DOMAINS or row["document_id"] == "CON_LAW_31_08":
                raise ValueError(f"Article OCR interdit présent dans le mapping FAISS : {row['chunk_id']}")

    def verify_encoder_compatibility(self, encoder: BaseQueryEncoder) -> None:
        """Empêche tout mélange d'espace vectoriel ou de révision entre requête et index."""
        if encoder.model_key != self.model_key:
            raise ValueError(
                f"Incompatibilité modèle : encodeur={encoder.model_key} vs index={self.model_key}."
            )
        if encoder.dim != self.index.d:
            raise ValueError(
                f"Incompatibilité dimension : encodeur={encoder.dim} vs index={self.index.d}."
            )
        if encoder.commit_hash != self.model_revision:
            raise ValueError(
                f"Incompatibilité révision : encodeur={encoder.commit_hash} vs index={self.model_revision}."
            )

    def search_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        domain: str | None = None,
        group_by_parent: bool = False,
    ) -> dict[str, Any]:
        """Recherche les Top-K chunks ou articles parents distincts dans l'index FAISS."""
        if top_k < 1:
            raise ValueError(f"top_k doit être >= 1 (reçu {top_k}).")

        if domain is not None:
            if domain in EXCLUDED_DOMAINS:
                return {
                    "results": [],
                    "faiss_latency_ms": 0.0,
                    "scope_warning": (
                        "Le domaine 'consumer_protection' (206 articles OCR de CON_LAW_31_08) est exclu "
                        "du retrieval fiable tant qu'il n'est pas validé humainement."
                    ),
                }
            if domain not in COVERED_DOMAINS:
                raise ValueError(
                    f"Domaine juridique inconnu : {domain!r}. Domaines couverts : {sorted(COVERED_DOMAINS)}"
                )

        # Sur-échantillonnage adaptatif pour garantir le vrai Top-K après filtrage ou regroupement parent
        if domain is not None or group_by_parent:
            candidate_k = self.index.ntotal
        else:
            candidate_k = min(top_k, self.index.ntotal)

        t0 = time.perf_counter()
        scores, row_ids = search_faiss_index(self.index, query_vector, top_k=candidate_k)
        faiss_latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        selected: list[dict[str, Any]] = []
        seen_parents: set[str] = set()

        for score, rid in zip(scores[0], row_ids[0]):
            if int(rid) < 0:
                continue
            meta = self.mapping_rows[int(rid)]
            if meta["legal_domain"] in EXCLUDED_DOMAINS:
                continue
            if domain is not None and meta["legal_domain"] != domain:
                continue

            pid = meta["parent_article_id"]
            if group_by_parent:
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)

            selected.append(
                {
                    "rank": len(selected) + 1,
                    "similarity_score": round(float(score), 6),
                    "faiss_row_id": int(rid),
                    "chunk_id": meta["chunk_id"],
                    "parent_article_id": pid,
                    "article_number": meta["article_number"],
                    "document_id": meta["document_id"],
                    "legal_domain": meta["legal_domain"],
                    "source_page_ids": meta["source_page_ids"],
                    "source_sha256": meta["source_sha256"],
                }
            )
            if len(selected) >= top_k:
                break

        return {
            "results": selected,
            "faiss_latency_ms": faiss_latency_ms,
            "scope_warning": None,
        }
