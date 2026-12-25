"""Construit les 3 index vectoriels FAISS (IndexFlatIP) de façon idempotente (Phase 5D)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.index_metadata import (
    build_index_row_mapping,
    check_existing_indexes_idempotent,
    sha256_file,
)
from src.retrieval.vector_index import (
    build_flat_ip_index,
    configure_faiss_threads,
    load_and_normalize_vectors,
    load_faiss_index,
    save_faiss_index,
)


def build_all_faiss_indexes(project_root: Path | None = None) -> dict[str, Any]:
    """Construit ou réutilise (si idempotent) les 3 index FAISS et leurs métadonnées."""
    root = project_root or PROJECT_ROOT
    cfg_path = root / "configs" / "vector_index.yaml"
    cfg_raw = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_raw)["vector_index"]
    paths = cfg["paths"]

    configure_faiss_threads(int(cfg.get("omp_num_threads", 4)))

    emb_dir = root / paths["embeddings_dir"]
    emb_manifest_path = root / paths["embedding_manifest"]
    canon_path = root / paths["canonical_chunks"]
    row_map_src = root / paths["row_mapping_source"]
    eligible_pq = root / paths["eligible_parquet"]
    indexes_dir = root / paths["indexes_dir"]
    out_mapping_path = root / paths["index_row_mapping"]
    out_manifest_path = root / paths["faiss_index_manifest"]
    dataset_manifest_path = root / "data" / "processed" / "metadata" / "dataset_manifest.json"

    emb_manifest = json.loads(emb_manifest_path.read_text(encoding="utf-8"))
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))

    # Contrôle préalable des empreintes d'entrée
    input_hashes: dict[str, str] = {}
    for mkey, icfg in cfg["indexes"].items():
        npy_path = emb_dir / icfg["npy_file"]
        actual_sha = sha256_file(npy_path)
        exp_sha = emb_manifest.get("files", {}).get(f"embeddings/{icfg['npy_file']}", {}).get("sha256")
        if exp_sha and actual_sha != exp_sha:
            raise ValueError(f"Incohérence SHA-256 pour {npy_path} : {actual_sha} != {exp_sha}")
        input_hashes[f"embeddings/{icfg['npy_file']}"] = actual_sha

    input_hashes["canonical_chunks.jsonl"] = sha256_file(canon_path)
    input_hashes["embedding_row_mapping.jsonl"] = sha256_file(row_map_src)
    input_hashes["retrieval_eligible.parquet"] = sha256_file(eligible_pq)

    config_sig = hashlib.sha256(cfg_raw.encode("utf-8")).hexdigest()

    if check_existing_indexes_idempotent(out_manifest_path, input_hashes, config_sig, indexes_dir):
        existing = json.loads(out_manifest_path.read_text(encoding="utf-8"))
        return {
            "status": "skipped_idempotent",
            "faiss_version": faiss.__version__,
            "manifest_path": str(out_manifest_path),
            "indexes": existing.get("indexes", {}),
        }

    # Construction du mapping vérifié (1 944 articles parents, 0 OCR)
    df_eligible = pd.read_parquet(eligible_pq)
    eligible_parents = set(df_eligible["article_id"].astype(str))
    index_rows = build_index_row_mapping(canon_path, row_map_src, eligible_parents, out_mapping_path)

    indexes_meta: dict[str, Any] = {}
    outputs_meta: dict[str, Any] = {}

    for mkey, icfg in cfg["indexes"].items():
        npy_path = emb_dir / icfg["npy_file"]
        faiss_path = indexes_dir / icfg["faiss_file"]
        exp_dim = int(icfg["expected_dim"])
        exp_n = int(icfg["expected_vectors"])

        t0 = time.perf_counter()
        vectors = load_and_normalize_vectors(
            npy_path,
            expected_dim=exp_dim,
            expected_count=exp_n,
            norm_tolerance=float(cfg["norm_tolerance"]),
        )
        index = build_flat_ip_index(vectors)
        save_faiss_index(index, faiss_path)
        build_time_s = round(time.perf_counter() - t0, 4)

        # Relecture immédiate pour vérification
        reloaded = load_faiss_index(faiss_path, expected_dim=exp_dim, expected_ntotal=exp_n)
        if reloaded.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise RuntimeError(f"Métrique FAISS inattendue pour {mkey} : {reloaded.metric_type}")

        f_sha = sha256_file(faiss_path)
        f_size = faiss_path.stat().st_size
        indexes_meta[mkey] = {
            "model_id": emb_manifest["models"][mkey]["model_id"],
            "model_revision": emb_manifest["models"][mkey].get("revision"),
            "faiss_file": icfg["faiss_file"],
            "index_type": "IndexFlatIP",
            "metric": "METRIC_INNER_PRODUCT",
            "dim": int(reloaded.d),
            "ntotal": int(reloaded.ntotal),
            "is_trained": bool(reloaded.is_trained),
            "build_time_s": build_time_s,
            "size_bytes": f_size,
            "sha256": f_sha,
        }
        outputs_meta[icfg["faiss_file"]] = {"size_bytes": f_size, "sha256": f_sha}

    outputs_meta[out_mapping_path.name] = {
        "size_bytes": out_mapping_path.stat().st_size,
        "sha256": sha256_file(out_mapping_path),
    }

    manifest_payload = {
        "index_pipeline_version": cfg["version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_manifest.get("dataset_version"),
        "chunking_strategy": "canonical_common_512_from_e5_base",
        "faiss_version": faiss.__version__,
        "omp_num_threads": int(cfg.get("omp_num_threads", 4)),
        "normalization": cfg["normalization"],
        "config_signature": config_sig,
        "input_sha256": input_hashes,
        "mapped_rows": len(index_rows),
        "indexes": indexes_meta,
        "outputs": outputs_meta,
    }
    out_manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "built",
        "faiss_version": faiss.__version__,
        "manifest_path": str(out_manifest_path),
        "indexes": indexes_meta,
    }


def main() -> int:
    res = build_all_faiss_indexes()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
