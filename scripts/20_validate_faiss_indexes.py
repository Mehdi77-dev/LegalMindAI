"""Validation technique et benchmark de latence des index FAISS vs NumPy (Phase 5D)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.index_metadata import load_index_row_mapping
from src.retrieval.vector_index import (
    configure_faiss_threads,
    load_and_normalize_vectors,
    load_faiss_index,
    search_faiss_index,
)


def _numpy_exact_topk(corpus_vecs: np.ndarray, query_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Recherche exhaustive NumPy par produit scalaire sur vecteurs normalisés."""
    q = query_vec.reshape(-1)
    scores = corpus_vecs @ q
    # Tri décroissant stable (indice le plus petit en cas d'ex aequo strict)
    order = np.argsort(-scores, kind="mergesort")[:top_k]
    return scores[order], order


def validate_and_benchmark_indexes(project_root: Path | None = None) -> dict[str, Any]:
    """Valide les 3 index FAISS contre NumPy, teste les cas d'erreur et mesure les latences."""
    root = project_root or PROJECT_ROOT
    cfg = yaml.safe_load((root / "configs" / "vector_index.yaml").read_text(encoding="utf-8"))["vector_index"]
    paths = cfg["paths"]
    bench_cfg = cfg["benchmark"]

    threads = configure_faiss_threads(int(cfg.get("omp_num_threads", 4)))
    emb_dir = root / paths["embeddings_dir"]
    indexes_dir = root / paths["indexes_dir"]
    mapping_path = root / paths["index_row_mapping"]

    mapping_rows = load_index_row_mapping(mapping_path)
    rng = np.random.default_rng(int(bench_cfg["seed"]))
    num_queries = int(bench_cfg["num_queries"])
    warmup_queries = int(bench_cfg["warmup_queries"])
    top_k_values = [int(k) for k in bench_cfg["top_k_values"]]
    tol = float(cfg["score_tolerance_vs_numpy"])

    results: dict[str, Any] = {
        "faiss_version": faiss.__version__,
        "omp_num_threads": threads,
        "num_queries": num_queries,
        "results_by_model": {},
        "edge_cases_verified": {},
    }

    for mkey, icfg in cfg["indexes"].items():
        exp_dim = int(icfg["expected_dim"])
        exp_n = int(icfg["expected_vectors"])
        faiss_path = indexes_dir / icfg["faiss_file"]
        npy_path = emb_dir / icfg["npy_file"]

        t_load0 = time.perf_counter()
        index = load_faiss_index(faiss_path, expected_dim=exp_dim, expected_ntotal=exp_n)
        load_time_ms = round((time.perf_counter() - t_load0) * 1000.0, 3)

        corpus_vecs = load_and_normalize_vectors(npy_path, expected_dim=exp_dim, expected_count=exp_n)
        if len(mapping_rows) != index.ntotal:
            raise ValueError(f"Incohérence mapping ({len(mapping_rows)}) != index.ntotal ({index.ntotal})")

        # Sélection de requêtes : moitié issues du corpus, moitié aléatoires normalisées
        sample_indices = rng.choice(exp_n, size=num_queries // 2, replace=False)
        rand_vecs = rng.normal(size=(num_queries - len(sample_indices), exp_dim)).astype(np.float32)
        rand_vecs /= np.linalg.norm(rand_vecs, axis=1, keepdims=True)
        queries = np.vstack([corpus_vecs[sample_indices], rand_vecs])

        # Comparaison exacte FAISS vs NumPy pour K = 1, 3, 5, 10
        max_score_diff = 0.0
        exact_id_matches = 0
        total_comparisons = 0

        for k in top_k_values:
            f_scores, f_ids = search_faiss_index(index, queries, top_k=k)
            for qi in range(len(queries)):
                n_scores, n_ids = _numpy_exact_topk(corpus_vecs, queries[qi], k)
                diff = float(np.max(np.abs(f_scores[qi] - n_scores)))
                max_score_diff = max(max_score_diff, diff)
                if diff > tol:
                    raise AssertionError(f"{mkey} K={k} q={qi}: écart score {diff} > {tol}")
                if np.array_equal(f_ids[qi], n_ids):
                    exact_id_matches += 1
                else:
                    # En cas d'ex aequo numérique quasi-identique, vérifier que les scores correspondent
                    assert np.allclose(f_scores[qi], n_scores, atol=tol), f"{mkey}: désaccord Top-K non expliqué"
                total_comparisons += 1

        # Échauffement + mesure latence technique (K=10)
        for qi in range(min(warmup_queries, len(queries))):
            _ = search_faiss_index(index, queries[qi], top_k=10)

        latencies_ms: list[float] = []
        for qi in range(len(queries)):
            t0 = time.perf_counter()
            _ = search_faiss_index(index, queries[qi], top_k=10)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat_arr = np.array(latencies_ms)
        results["results_by_model"][mkey] = {
            "dim": exp_dim,
            "ntotal": index.ntotal,
            "size_bytes": faiss_path.stat().st_size,
            "load_time_ms": load_time_ms,
            "max_score_diff_vs_numpy": max_score_diff,
            "exact_id_matches": f"{exact_id_matches}/{total_comparisons}",
            "latency_k10_mean_ms": round(float(lat_arr.mean()), 4),
            "latency_k10_median_ms": round(float(np.median(lat_arr)), 4),
            "latency_k10_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        }

        # Tests des cas d'erreur sur le premier modèle
        if not results["edge_cases_verified"]:
            edge_ok: dict[str, bool] = {}
            for name, fn in [
                ("wrong_dim", lambda: search_faiss_index(index, np.ones((1, exp_dim + 1), dtype=np.float32), top_k=5)),
                ("zero_vector", lambda: search_faiss_index(index, np.zeros((1, exp_dim), dtype=np.float32), top_k=5)),
                ("nan_vector", lambda: search_faiss_index(index, np.full((1, exp_dim), np.nan, dtype=np.float32), top_k=5)),
                ("inf_vector", lambda: search_faiss_index(index, np.full((1, exp_dim), np.inf, dtype=np.float32), top_k=5)),
                ("k_gt_ntotal", lambda: search_faiss_index(index, queries[0], top_k=index.ntotal + 1)),
            ]:
                try:
                    fn()
                    edge_ok[name] = False
                except ValueError:
                    edge_ok[name] = True

            # Test index corrompu
            with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as tmp:
                tmp.write(b"not-a-valid-faiss-index")
                bad_path = Path(tmp.name)
            try:
                load_faiss_index(bad_path)
                edge_ok["invalid_index_file"] = False
            except ValueError:
                edge_ok["invalid_index_file"] = True
            finally:
                bad_path.unlink(missing_ok=True)

            results["edge_cases_verified"] = edge_ok
            if not all(edge_ok.values()):
                raise RuntimeError(f"Échec sur un cas limite : {edge_ok}")

    out_report = root / "reports" / "phase05D_validation_results.json"
    out_report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> int:
    res = validate_and_benchmark_indexes()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
