"""Script de préparation de l'archive d'entrée pour Google Colab (Phase 3B-COLAB-1).

Empaquette uniquement les fichiers strictement nécessaires à l'OCR de CON_LAW_31_08 :
- data/raw/consumer_protection/CON_LAW_31_08.pdf
- Métadonnées sources isolées de CON_LAW_31_08
- configs/ocr.yaml et configs/project.yaml

Exclut tous les autres documents juridiques, secrets et fichiers .env.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_validator import compute_sha256  # noqa: E402

TARGET_DOC_ID = "CON_LAW_31_08"
DEFAULT_OUTPUT_ZIP = PROJECT_ROOT / "artifacts" / "colab" / "ocr_input_bundle.zip"


def build_ocr_input_bundle(
    project_root: Path = PROJECT_ROOT,
    output_zip_path: Path = DEFAULT_OUTPUT_ZIP,
) -> dict[str, Any]:
    """Construit ocr_input_bundle.zip et retourne le récapitulatif."""
    raw_manifest_path = project_root / "data" / "raw" / "metadata" / "raw_manifest.json"
    legal_sources_path = project_root / "configs" / "legal_sources.yaml"
    ocr_config_path = project_root / "configs" / "ocr.yaml"
    project_config_path = project_root / "configs" / "project.yaml"

    with raw_manifest_path.open("r", encoding="utf-8") as fh:
        raw_manifest = json.load(fh)
    doc_manifest = next(
        (d for d in raw_manifest.get("documents", []) if d.get("document_id") == TARGET_DOC_ID),
        None,
    )
    if doc_manifest is None:
        raise ValueError(f"Document {TARGET_DOC_ID} introuvable dans {raw_manifest_path}")

    with legal_sources_path.open("r", encoding="utf-8") as fh:
        legal_sources = yaml.safe_load(fh)
    doc_catalog = next(
        (d for d in legal_sources.get("documents", []) if d.get("document_id") == TARGET_DOC_ID),
        {},
    )

    pdf_rel_path = doc_manifest["relative_file_path"]
    pdf_abs_path = project_root / pdf_rel_path
    if not pdf_abs_path.is_file():
        raise FileNotFoundError(f"PDF cible introuvable : {pdf_abs_path}")

    actual_sha256 = compute_sha256(pdf_abs_path)
    if actual_sha256 != doc_manifest.get("sha256"):
        raise ValueError(
            f"Incohérence SHA-256 pour {TARGET_DOC_ID}: {actual_sha256} != {doc_manifest.get('sha256')}"
        )

    isolated_meta = {
        "document_id": TARGET_DOC_ID,
        "country": doc_catalog.get("country", "Maroc"),
        "manifest_entry": doc_manifest,
        "expected_sha256": actual_sha256,
    }

    output_zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pdf_abs_path, arcname=pdf_rel_path)
        zf.write(ocr_config_path, arcname="configs/ocr.yaml")
        zf.write(project_config_path, arcname="configs/project.yaml")
        zf.writestr(
            "data/raw/metadata/con_law_31_08_source_meta.json",
            json.dumps(isolated_meta, ensure_ascii=False, indent=2),
        )
        included_files = zf.namelist()

    zip_sha256 = compute_sha256(output_zip_path)
    return {
        "bundle_path": str(output_zip_path),
        "bundle_sha256": zip_sha256,
        "bundle_size_bytes": output_zip_path.stat().st_size,
        "pdf_sha256": actual_sha256,
        "included_files": included_files,
    }


def main() -> int:
    """Point d'entrée CLI pour la préparation du bundle Colab."""
    print("=== Préparation de l'archive Colab OCR (Phase 3B-COLAB-1) ===")
    summary = build_ocr_input_bundle(PROJECT_ROOT, DEFAULT_OUTPUT_ZIP)
    print(f"[OK] Archive créée : {summary['bundle_path']}")
    print(f"[OK] Taille : {summary['bundle_size_bytes']} octets | SHA-256 : {summary['bundle_sha256']}")
    print(f"[OK] SHA-256 PDF source vérifié : {summary['pdf_sha256']}")
    print("[INFO] Fichiers inclus :")
    for name in summary["included_files"]:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
