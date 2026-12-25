"""Future step only: build isolated FAISS indexes after corrected Colab import.

Do not run during Phase 5F.1 bis; no embedding or benchmark is computed here.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIMS = {"multilingual_e5_small": 384, "multilingual_e5_base": 768, "bge_m3": 1024}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path = ROOT) -> dict:
    source = root / "artifacts" / "versions" / "embeddings_v1.1.0_candidate"
    output = root / "artifacts" / "versions" / "indexes_v1.1.0_candidate"
    if output.exists():
        existing = output / "faiss_index_manifest.json"
        if not existing.exists():
            raise FileExistsError(f"Index candidat incomplet : {output}")
        old = json.loads(existing.read_text(encoding="utf-8"))
        if set(old.get("indexes", {})) != set(DIMS):
            raise FileExistsError(f"Index candidat incomplet : {output}")
        if old.get("chunk_count") != len((source / "canonical_chunks.jsonl").read_text(encoding="utf-8").splitlines()):
            raise FileExistsError(f"Index candidat incompatible : {output}")
        for key, info in old.get("indexes", {}).items():
            path = output / f"{key}.faiss"
            if not path.exists() or sha(path) != info["sha256"]:
                raise FileExistsError(f"Index candidat corrompu : {path}")
        mapping = output / "index_row_mapping.jsonl"
        if not mapping.exists() or sha(mapping) != old.get("mapping_sha256"):
            raise FileExistsError(f"Mapping candidat corrompu : {mapping}")
        return {"status": "already_built", **old}
    manifest = json.loads((source / "embedding_manifest.json").read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in (source / "canonical_chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if manifest["chunk_count"] != len(chunks):
        raise ValueError("Nombre de chunks divergent")
    output.mkdir(parents=True)
    faiss.omp_set_num_threads(4)
    metadata = {"dataset_version": manifest["dataset_version"], "embedding_version": manifest["embedding_version"], "chunk_count": len(chunks), "indexes": {}}
    for key, dim in DIMS.items():
        matrix = np.load(source / f"{key}.npy", allow_pickle=False)
        if matrix.shape != (len(chunks), dim) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError(f"Matrice invalide : {key}")
        norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
        if (norms <= 0).any() or not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(f"Normes invalides : {key}")
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        if index.ntotal != len(chunks):
            raise ValueError(f"Index incomplet : {key}")
        path = output / f"{key}.faiss"
        faiss.write_index(index, str(path))
        rng = np.random.default_rng(42)
        queries = rng.standard_normal((30, dim)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        latencies_ms = []
        comparisons = 0
        for query in queries:
            start = time.perf_counter_ns()
            found_scores, found_ids = index.search(query.reshape(1, -1), 10)
            latencies_ms.append((time.perf_counter_ns() - start) / 1e6)
            exact_scores = matrix @ query
            order = np.argsort(-exact_scores, kind="mergesort")
            for top_k in (1, 3, 5, 10):
                if not np.array_equal(found_ids[0, :top_k], order[:top_k]):
                    raise ValueError(f"Top-{top_k} divergent FAISS/NumPy : {key}")
                if not np.allclose(found_scores[0, :top_k], exact_scores[order[:top_k]], atol=1e-5):
                    raise ValueError(f"Scores divergents FAISS/NumPy : {key}")
                comparisons += 1
        metadata["indexes"][key] = {
            "dimension": dim, "ntotal": index.ntotal, "model_revision": manifest["models"][key]["commit_hash"],
            "sha256": sha(path), "size_bytes": path.stat().st_size,
            "faiss_numpy_topk_checks": comparisons,
            "search_mean_ms": float(np.mean(latencies_ms)), "search_p95_ms": float(np.percentile(latencies_ms, 95)),
            "query_count": len(latencies_ms),
        }
        del matrix, index
    (output / "index_row_mapping.jsonl").write_text(
        "\n".join(json.dumps({"row_index": i, "chunk_id": c["chunk_id"], "parent_article_id": c["parent_article_id"]}, ensure_ascii=False) for i, c in enumerate(chunks)) + "\n",
        encoding="utf-8",
    )
    metadata["mapping_sha256"] = sha(output / "index_row_mapping.jsonl")
    (output / "faiss_index_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
