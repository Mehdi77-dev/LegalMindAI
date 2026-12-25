"""Importation locale sécurisée et idempotente des embeddings Colab (Phase 5C)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ALLOWED_ARCHIVE_FILES = {
    "embeddings/multilingual_e5_small.npy",
    "embeddings/multilingual_e5_base.npy",
    "embeddings/bge_m3.npy",
    "metadata/canonical_chunks.jsonl",
    "metadata/embedding_row_mapping.jsonl",
    "metadata/embedding_manifest.json",
    "metadata/embedding_validation_report.json",
    "metadata/encoding_benchmark.csv",
    "reports/embedding_generation_report.md",
}

EXPECTED_DIMENSIONS = {
    "embeddings/multilingual_e5_small.npy": 384,
    "embeddings/multilingual_e5_base.npy": 768,
    "embeddings/bge_m3.npy": 1024,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_safe_member_name(name: str) -> str:
    norm = name.replace("\\", "/")
    if not norm or norm.startswith("/") or ".." in norm.split("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Chemin dangereux détecté dans l'archive ZIP : {name!r}")
    return norm


def import_colab_embedding_results(
    bundle_zip: Path,
    eligible_parquet: Path,
    embeddings_dir: Path,
    reports_dir: Path,
    revisions_yaml: Path | None = None,
) -> dict[str, Any]:
    """Valide ``embedding_output_bundle_v2.zip`` et importe les matrices et métadonnées."""
    if not bundle_zip.exists():
        raise FileNotFoundError(f"Archive Colab introuvable : {bundle_zip}")
    if not eligible_parquet.exists():
        raise FileNotFoundError(f"Corpus éligible introuvable : {eligible_parquet}")

    df_eligible = pd.read_parquet(eligible_parquet)
    expected_parents = set(df_eligible["article_id"].astype(str))

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        safe_map: dict[str, str] = {}
        for m in zf.namelist():
            if m.endswith("/"):
                continue
            safe_rel = _validate_safe_member_name(m)
            if safe_rel not in ALLOWED_ARCHIVE_FILES:
                raise ValueError(f"Fichier non autorisé dans l'archive (hors liste blanche) : {safe_rel}")
            safe_map[safe_rel] = m

        missing = ALLOWED_ARCHIVE_FILES - set(safe_map.keys())
        if missing:
            raise ValueError(f"Fichiers obligatoires manquants dans l'archive : {sorted(missing)}")

        manifest = json.loads(zf.read(safe_map["metadata/embedding_manifest.json"]).decode("utf-8"))
        if revisions_yaml is not None:
            rev_cfg = yaml.safe_load(revisions_yaml.read_text(encoding="utf-8"))["model_revisions"]["models"]
            manifest_models = manifest.get("models", {})
            for mkey, expected_info in rev_cfg.items():
                actual_info = manifest_models.get(mkey, {})
                actual_rev = actual_info.get("revision")
                expected_rev = expected_info["commit_hash"]
                if not actual_rev or actual_rev != expected_rev:
                    raise ValueError(
                        f"Révision invalide pour {mkey} : attendu {expected_rev!r}, obtenu {actual_rev!r}"
                    )

        manifest_files = manifest.get("files", {})
        if not isinstance(manifest_files, dict) or not manifest_files:
            raise ValueError("embedding_manifest.json ne contient aucune empreinte SHA-256.")

        for rel_name, info in manifest_files.items():
            if rel_name not in safe_map:
                raise ValueError(f"Fichier déclaré au manifeste absent du ZIP : {rel_name}")
            raw_bytes = zf.read(safe_map[rel_name])
            actual_sha = _sha256_bytes(raw_bytes)
            expected_sha = info.get("sha256")
            if not expected_sha or actual_sha != expected_sha:
                raise ValueError(f"Incohérence SHA-256 pour {rel_name} : attendu {expected_sha}, obtenu {actual_sha}")

        # Validation alignement canonical_chunks et row_mapping
        canon_lines = [
            json.loads(l)
            for l in zf.read(safe_map["metadata/canonical_chunks.jsonl"]).decode("utf-8").splitlines()
            if l.strip()
        ]
        map_lines = [
            json.loads(l)
            for l in zf.read(safe_map["metadata/embedding_row_mapping.jsonl"]).decode("utf-8").splitlines()
            if l.strip()
        ]
        if len(canon_lines) != len(map_lines) or not canon_lines:
            raise ValueError(f"Incohérence de taille : canonical={len(canon_lines)}, mapping={len(map_lines)}")

        seen_parents: set[str] = set()
        for idx, (c_rec, m_rec) in enumerate(zip(canon_lines, map_lines)):
            if int(m_rec["row_index"]) != idx or str(m_rec["chunk_id"]) != str(c_rec["chunk_id"]):
                raise ValueError(f"Désalignement ligne {idx} entre canonical_chunks et embedding_row_mapping.")
            pid = str(c_rec["parent_article_id"])
            if pid not in expected_parents or str(c_rec["legal_domain"]) == "consumer_protection":
                raise ValueError(f"Article non éligible ou OCR détecté : {pid}")
            seen_parents.add(pid)

        if seen_parents != expected_parents:
            raise ValueError(f"Couverture incomplète des articles parents : {len(expected_parents - seen_parents)} manquants.")

        # Validation des matrices .npy sans pickle
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        skipped_identical = 0
        matrix_summary: dict[str, dict[str, Any]] = {}

        import io

        for npy_rel, expected_dim in EXPECTED_DIMENSIONS.items():
            raw_npy = zf.read(safe_map[npy_rel])
            arr = np.load(io.BytesIO(raw_npy), allow_pickle=False)
            if arr.ndim != 2 or arr.shape != (len(canon_lines), expected_dim):
                raise ValueError(
                    f"Forme invalide pour {npy_rel} : {arr.shape}, attendu ({len(canon_lines)}, {expected_dim})"
                )
            if arr.dtype != np.float32:
                raise ValueError(f"Type invalide pour {npy_rel} : {arr.dtype}, attendu float32")
            if not np.isfinite(arr).all():
                raise ValueError(f"Valeurs NaN ou Inf détectées dans {npy_rel}")
            norms = np.linalg.norm(arr, axis=1)
            if (norms <= 1e-6).any():
                raise ValueError(f"Vecteur nul détecté dans {npy_rel}")
            matrix_summary[npy_rel] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "min_norm": round(float(norms.min()), 6),
                "max_norm": round(float(norms.max()), 6),
            }

        # Copie idempotente
        for safe_rel, orig_member in safe_map.items():
            raw_bytes = zf.read(orig_member)
            if safe_rel.startswith("reports/"):
                dest = reports_dir / Path(safe_rel).name
            else:
                dest = embeddings_dir / safe_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and _sha256_file(dest) == _sha256_bytes(raw_bytes):
                skipped_identical += 1
                continue
            dest.write_bytes(raw_bytes)
            written += 1

    return {
        "status": "imported",
        "chunks_count": len(canon_lines),
        "parent_articles_covered": len(seen_parents),
        "matrices": matrix_summary,
        "files_written": written,
        "files_skipped_identical": skipped_identical,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Importe les embeddings Colab v2 avec vérification des révisions.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "colab" / "embedding_output_bundle_v2.zip",
    )
    args = parser.parse_args()

    eligible_parquet = PROJECT_ROOT / "data" / "processed" / "subsets" / "retrieval_eligible.parquet"
    embeddings_dir = PROJECT_ROOT / "artifacts" / "embeddings"
    reports_dir = PROJECT_ROOT / "reports" / "embeddings"
    revisions_yaml = PROJECT_ROOT / "configs" / "model_revisions.yaml"

    res = import_colab_embedding_results(
        args.bundle,
        eligible_parquet,
        embeddings_dir,
        reports_dir,
        revisions_yaml=revisions_yaml,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
