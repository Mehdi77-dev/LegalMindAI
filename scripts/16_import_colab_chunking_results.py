"""Importation locale sécurisée et idempotente des résultats de chunking Colab (Phase 5B)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.chunking_utils import REQUIRED_CHUNK_FIELDS

REQUIRED_ARCHIVE_FILES = {
    "article_token_statistics.csv",
    "tokenization_summary.json",
    "chunking_comparison.csv",
    "output_manifest.json",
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
    """Rejette tout chemin dangereux (traversée, absolu, lecteur Windows)."""
    norm = name.replace("\\", "/")
    if not norm or norm.startswith("/") or ".." in norm.split("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Chemin dangereux détecté dans l'archive ZIP : {name!r}")
    return norm


def import_colab_chunking_results(
    bundle_zip: Path,
    eligible_parquet: Path,
    interim_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Valide ``chunking_output_bundle.zip`` et importe les résultats de façon idempotente."""
    if not bundle_zip.exists():
        raise FileNotFoundError(f"Archive Colab introuvable : {bundle_zip}")
    if not eligible_parquet.exists():
        raise FileNotFoundError(f"Corpus éligible introuvable : {eligible_parquet}")

    df_eligible = pd.read_parquet(eligible_parquet)
    expected_parent_ids = set(df_eligible["article_id"].astype(str))

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        members = zf.namelist()
        safe_map: dict[str, str] = {}
        for m in members:
            if m.endswith("/"):
                continue
            safe_rel = _validate_safe_member_name(m)
            safe_map[safe_rel] = m

        missing_req = REQUIRED_ARCHIVE_FILES - set(safe_map.keys())
        if missing_req:
            raise ValueError(f"Fichiers obligatoires manquants dans l'archive : {sorted(missing_req)}")

        manifest = json.loads(zf.read(safe_map["output_manifest.json"]).decode("utf-8"))
        manifest_files = manifest.get("files", {})
        if not isinstance(manifest_files, dict) or not manifest_files:
            raise ValueError("output_manifest.json ne contient aucune empreinte SHA-256.")

        # Vérification des empreintes SHA-256 pour tous les fichiers listés
        for rel_name, info in manifest_files.items():
            if rel_name not in safe_map:
                raise ValueError(f"Fichier déclaré dans output_manifest.json absent du ZIP : {rel_name}")
            raw_bytes = zf.read(safe_map[rel_name])
            actual_sha = _sha256_bytes(raw_bytes)
            expected_sha = info.get("sha256")
            if not expected_sha or actual_sha != expected_sha:
                raise ValueError(
                    f"Incohérence SHA-256 pour {rel_name} : attendu {expected_sha}, obtenu {actual_sha}"
                )

        # Validation stricte des fichiers JSONL de chunks candidats
        chunk_jsonl_names = sorted(k for k in safe_map if k.startswith("chunks/") and k.endswith(".jsonl"))
        if not chunk_jsonl_names:
            raise ValueError("Aucun fichier de chunks candidats (chunks/*.jsonl) trouvé dans l'archive.")

        validated_configs: dict[str, int] = {}
        for cname in chunk_jsonl_names:
            lines = zf.read(safe_map[cname]).decode("utf-8").splitlines()
            seen_parents: set[str] = set()
            seen_chunk_ids: set[str] = set()
            chunk_count = 0
            for line in lines:
                if not line.strip():
                    continue
                rec = json.loads(line)
                missing_fields = [f for f in REQUIRED_CHUNK_FIELDS if f not in rec]
                if missing_fields:
                    raise ValueError(f"Champs manquants dans {cname} : {missing_fields}")
                cid = str(rec["chunk_id"])
                if cid in seen_chunk_ids:
                    raise ValueError(f"chunk_id dupliqué dans {cname} : {cid}")
                seen_chunk_ids.add(cid)

                pid = str(rec["parent_article_id"])
                if pid not in expected_parent_ids:
                    raise ValueError(f"parent_article_id inconnu ou exclu (OCR) dans {cname} : {pid}")
                if str(rec["legal_domain"]) == "consumer_protection" or str(rec["document_id"]) == "CON_LAW_31_08":
                    raise ValueError(f"Article OCR interdit détecté dans {cname} : {pid}")
                seen_parents.add(pid)
                chunk_count += 1

            if seen_parents != expected_parent_ids:
                missing_parents = len(expected_parent_ids - seen_parents)
                raise ValueError(
                    f"Couverture parent incomplète dans {cname} : {missing_parents} articles parents manquants."
                )
            validated_configs[cname] = chunk_count

        # Extraction idempotente
        interim_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        skipped_identical = 0

        for safe_rel, orig_member in safe_map.items():
            raw_bytes = zf.read(orig_member)
            if safe_rel.startswith("chunks/") or safe_rel == "output_manifest.json":
                dest = interim_dir / safe_rel
            else:
                dest = reports_dir / safe_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and _sha256_file(dest) == _sha256_bytes(raw_bytes):
                skipped_identical += 1
                continue
            dest.write_bytes(raw_bytes)
            written += 1

    return {
        "status": "imported",
        "validated_chunk_files": validated_configs,
        "files_written": written,
        "files_skipped_identical": skipped_identical,
    }


def main() -> int:
    bundle_zip = PROJECT_ROOT / "artifacts" / "colab" / "chunking_output_bundle.zip"
    eligible_parquet = PROJECT_ROOT / "data" / "processed" / "subsets" / "retrieval_eligible.parquet"
    interim_dir = PROJECT_ROOT / "data" / "interim" / "chunking_colab"
    reports_dir = PROJECT_ROOT / "reports" / "chunking"

    res = import_colab_chunking_results(bundle_zip, eligible_parquet, interim_dir, reports_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
