"""Importe les vecteurs de questions encodés sur Colab et exécute les recherches FAISS locales (Phase 5E)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.query_encoder import PrecomputedQueryEncoder
from src.retrieval.retrieval_service import LegalRetrievalService

ALLOWED_ARCHIVE_FILES = {
    "query_vectors.npy",
    "query_metadata.jsonl",
    "compatibility_report.json",
    "search_output_manifest.json",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_safe_member_name(name: str) -> str:
    norm = name.replace("\\", "/")
    if not norm or norm.startswith("/") or ".." in norm.split("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Chemin dangereux détecté dans l'archive ZIP : {name!r}")
    return norm


def import_and_run_colab_search(
    bundle_zip: Path,
    project_root: Path | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Valide ``search_output_bundle.zip`` et exécute les recherches FAISS locales."""
    root = project_root or PROJECT_ROOT
    if not bundle_zip.exists():
        raise FileNotFoundError(f"Archive Colab introuvable : {bundle_zip}")

    rev_cfg = yaml.safe_load((root / "configs" / "model_revisions.yaml").read_text(encoding="utf-8"))[
        "model_revisions"
    ]["models"]["multilingual_e5_small"]
    expected_commit = str(rev_cfg["commit_hash"])
    expected_dim = int(rev_cfg["dimension"])

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        safe_map: dict[str, str] = {}
        for m in zf.namelist():
            if m.endswith("/"):
                continue
            safe_rel = _validate_safe_member_name(m)
            if safe_rel not in ALLOWED_ARCHIVE_FILES:
                raise ValueError(f"Fichier non autorisé dans l'archive : {safe_rel}")
            safe_map[safe_rel] = m

        missing = ALLOWED_ARCHIVE_FILES - set(safe_map.keys())
        if missing:
            raise ValueError(f"Fichiers obligatoires manquants : {sorted(missing)}")

        manifest = json.loads(zf.read(safe_map["search_output_manifest.json"]).decode("utf-8"))
        if manifest.get("commit_hash") != expected_commit:
            raise ValueError(
                f"Révision du modèle invalide : attendu {expected_commit}, obtenu {manifest.get('commit_hash')}"
            )

        files_manifest = manifest.get("files", {})
        if not isinstance(files_manifest, dict) or not files_manifest:
            raise ValueError("search_output_manifest.json ne contient aucune empreinte SHA-256.")
        for rel_name, info in files_manifest.items():
            if rel_name not in safe_map:
                raise ValueError(f"Fichier déclaré absent du ZIP : {rel_name}")
            raw_b = zf.read(safe_map[rel_name])
            if _sha256_bytes(raw_b) != info.get("sha256"):
                raise ValueError(f"Incohérence SHA-256 pour {rel_name}")

        query_meta = [
            json.loads(line)
            for line in zf.read(safe_map["query_metadata.jsonl"]).decode("utf-8").splitlines()
            if line.strip()
        ]
        if not query_meta:
            raise ValueError("query_metadata.jsonl est vide.")

        raw_npy = zf.read(safe_map["query_vectors.npy"])
        q_vecs = np.load(io.BytesIO(raw_npy), allow_pickle=False)
        if q_vecs.ndim != 2 or q_vecs.shape != (len(query_meta), expected_dim):
            raise ValueError(
                f"Forme invalide pour query_vectors.npy : {q_vecs.shape}, attendu ({len(query_meta)}, {expected_dim})"
            )
        if q_vecs.dtype != np.float32 or not np.isfinite(q_vecs).all():
            raise ValueError("Type ou valeurs invalides dans query_vectors.npy.")

        compat_report = json.loads(zf.read(safe_map["compatibility_report.json"]).decode("utf-8"))

    # Sauvegarde locale des vecteurs de requêtes importés
    retrieval_art_dir = root / "artifacts" / "retrieval"
    retrieval_art_dir.mkdir(parents=True, exist_ok=True)
    np.save(retrieval_art_dir / "exploratory_query_vectors.npy", q_vecs, allow_pickle=False)
    (retrieval_art_dir / "exploratory_query_metadata.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in query_meta) + "\n",
        encoding="utf-8",
    )

    precomputed = {str(m["query"]).strip(): q_vecs[int(m["row_index"])] for m in query_meta}
    encoder = PrecomputedQueryEncoder(
        model_name="multilingual-e5-small",
        precomputed_vectors=precomputed,
        revisions_yaml=root / "configs" / "model_revisions.yaml",
    )
    service = LegalRetrievalService(model_name="multilingual-e5-small", project_root=root, encoder=encoder)

    results_out: list[dict[str, Any]] = []
    try:
        for m in query_meta:
            res = service.search(
                query=str(m["query"]),
                top_k=top_k,
                domain=m.get("domain"),
                mode="articles",
            )
            results_out.append(
                {
                    "exploratory_id": m["query_id"],
                    "category": m["category"],
                    "colab_encode_time_s": m.get("encode_time_s"),
                    "colab_token_count": m.get("token_count"),
                    **res,
                }
            )
    finally:
        service.close()

    out_jsonl = root / "reports" / "retrieval" / "exploratory_search_results.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results_out) + "\n",
        encoding="utf-8",
    )

    summary = {
        "source_bundle": str(bundle_zip),
        "model_id": manifest.get("model_id"),
        "commit_hash": manifest.get("commit_hash"),
        "colab_hardware": manifest.get("hardware"),
        "compatibility": compat_report,
        "exploratory_summary": [
            {
                "id": r["exploratory_id"],
                "category": r["category"],
                "domain_filter": r["domain_filter"],
                "faiss_search_ms": r["timings"]["faiss_search_ms"],
                "colab_encode_time_s": r["colab_encode_time_s"],
                "scope_warning": r["scope_warning"],
                "top1_article": r["results"][0]["parent_article_id"] if r["results"] else None,
                "top1_score": r["results"][0]["similarity_score"] if r["results"] else None,
            }
            for r in results_out
        ],
    }
    (root / "reports" / "phase05E_measurements.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Importe search_output_bundle.zip et exécute FAISS en local.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "colab" / "search_output_bundle.zip",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    res = import_and_run_colab_search(args.bundle, top_k=args.top_k)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
