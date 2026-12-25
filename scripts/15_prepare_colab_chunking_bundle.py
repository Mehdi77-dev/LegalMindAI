"""Prépare l'archive d'entrée pour la tokenisation et le chunking sur Google Colab.

Génère ``artifacts/colab/chunking_input_bundle.zip`` en incluant exclusivement
``retrieval_eligible.parquet`` (1 944 articles), la configuration des modèles
candidats, le manifeste SHA-256 et ``src/retrieval/chunking_utils.py``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_chunking_input_bundle(
    project_root: Path | None = None,
    output_zip: Path | None = None,
) -> dict[str, Any]:
    """Vérifie le sous-corpus éligible et crée ``chunking_input_bundle.zip``."""
    root = project_root or PROJECT_ROOT
    eligible_path = root / "data" / "processed" / "subsets" / "retrieval_eligible.parquet"
    manifest_path = root / "data" / "processed" / "metadata" / "dataset_manifest.json"
    candidates_cfg = root / "configs" / "embedding_candidates.yaml"
    retrieval_init = root / "src" / "retrieval" / "__init__.py"
    chunking_utils = root / "src" / "retrieval" / "chunking_utils.py"

    required_paths = [
        eligible_path,
        manifest_path,
        candidates_cfg,
        retrieval_init,
        chunking_utils,
    ]
    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(f"Fichier requis introuvable : {p}")

    # Vérification SHA-256 par rapport au manifeste Phase 3D
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = manifest.get("output_sha256", {}).get("data/processed/subsets/retrieval_eligible.parquet")
    if not expected_sha:
        raise ValueError("Empreinte SHA-256 de retrieval_eligible.parquet absente de dataset_manifest.json.")
    actual_sha = _sha256_file(eligible_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Incohérence SHA-256 sur retrieval_eligible.parquet : attendu {expected_sha}, obtenu {actual_sha}"
        )

    # Contrôle strict du périmètre (1 944 éligibles, 0 OCR)
    df = pd.read_parquet(eligible_path)
    if len(df) != 1944:
        raise ValueError(f"Nombre d'articles éligibles inattendu : {len(df)} (attendu 1944).")
    if not bool(df["eligible_for_reliable_retrieval"].all()):
        raise ValueError("Des articles non éligibles au retrieval fiable sont présents dans retrieval_eligible.parquet.")
    if (df["legal_domain"] == "consumer_protection").any() or (df["document_id"] == "CON_LAW_31_08").any():
        raise ValueError("Fuite détectée : des articles OCR de CON_LAW_31_08 sont présents.")
    if (df["extraction_method"] == "tesseract_ocr_colab").any():
        raise ValueError("Fuite détectée : extraction_method=tesseract_ocr_colab présent.")

    out_zip = output_zip or (root / "artifacts" / "colab" / "chunking_input_bundle.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    included_files = [
        ("data/processed/subsets/retrieval_eligible.parquet", eligible_path),
        ("configs/embedding_candidates.yaml", candidates_cfg),
        ("data/processed/metadata/dataset_manifest.json", manifest_path),
        ("src/retrieval/__init__.py", retrieval_init),
        ("src/retrieval/chunking_utils.py", chunking_utils),
    ]

    bundle_manifest = {
        "bundle_type": "phase05B_chunking_input",
        "bundle_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": manifest.get("dataset_version"),
        "eligible_articles_count": int(len(df)),
        "excluded_ocr_verified": True,
        "files": {
            arc_name: {
                "size_bytes": src_path.stat().st_size,
                "sha256": _sha256_file(src_path),
            }
            for arc_name, src_path in included_files
        },
    }

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_name, src_path in included_files:
            zf.write(src_path, arcname=arc_name)
        zf.writestr("bundle_manifest.json", json.dumps(bundle_manifest, ensure_ascii=False, indent=2))

    return {
        "output_zip": str(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_sha256": _sha256_file(out_zip),
        "eligible_articles_count": int(len(df)),
        "files_count": len(included_files) + 1,
    }


def main() -> int:
    info = build_chunking_input_bundle()
    print("[Phase 5B.1] Bundle Colab généré :", info["output_zip"])
    print(f"[Phase 5B.1] Taille : {info['zip_size_bytes']} octets | SHA-256 : {info['zip_sha256']}")
    print(f"[Phase 5B.1] Articles éligibles : {info['eligible_articles_count']} | Fichiers : {info['files_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
