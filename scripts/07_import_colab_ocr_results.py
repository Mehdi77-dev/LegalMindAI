"""Script d'importation locale sécurisée et idempotente des résultats OCR Colab (Phase 3B).

Vérifie :
- L'absence de chemins dangereux (Zip Slip) dans l'archive ZIP.
- La liste blanche stricte des fichiers autorisés (protection des fichiers Phase 3A).
- La correspondance SHA-256 du PDF source avec raw_manifest.json.
- Les SHA-256 des fichiers générés dans ocr_manifest.json.
- Le schéma et les 25 page_id uniques de CON_LAW_31_08.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_validator import compute_sha256  # noqa: E402

DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "artifacts" / "colab" / "ocr_output_bundle.zip"
TARGET_DOC_ID = "CON_LAW_31_08"
EXPECTED_PAGE_COUNT = 25

ALLOWED_ARCHIVE_FILES = {
    "data/interim/extracted_pages/consumer_protection/CON_LAW_31_08.jsonl",
    "data/interim/raw_text/consumer_protection/CON_LAW_31_08.txt",
    "data/interim/layout/consumer_protection/CON_LAW_31_08.jsonl",
    "data/interim/metadata/ocr_manifest.json",
    "data/interim/metadata/ocr_quality_report.json",
    "data/interim/metadata/ocr_review_queue.jsonl",
    "reports/ocr_configuration_comparison.md",
}

REQUIRED_OCR_PAGE_FIELDS = {
    "page_id",
    "document_id",
    "legal_domain",
    "source_sha256",
    "page_number",
    "page_index",
    "raw_text",
    "character_count",
    "word_count",
    "extraction_method",
    "ocr_engine",
    "ocr_dpi",
    "ocr_psm",
    "ocr_mean_confidence",
    "human_review_required",
}


def validate_zip_members(zf: zipfile.ZipFile, dest_root: Path) -> list[str]:
    """Vérifie qu'aucun membre du ZIP ne sort du dossier cible ou ne touche la Phase 3A."""
    members = zf.namelist()
    resolved_root = dest_root.resolve()
    for name in members:
        if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
            raise ValueError(f"Chemin dangereux rejeté dans l'archive : {name}")
        target = (dest_root / name).resolve()
        if not str(target).startswith(str(resolved_root)):
            raise ValueError(f"Évasion de répertoire détectée : {name}")
        norm_name = Path(name).as_posix()
        if norm_name not in ALLOWED_ARCHIVE_FILES:
            raise ValueError(
                f"Fichier non autorisé dans l'archive (protection Phase 3A) : {norm_name}"
            )
    return members


def _validate_extracted_jsonl(jsonl_path: Path, expected_source_sha256: str) -> None:
    """Vérifie le schéma JSONL et les 25 page_id uniques de CON_LAW_31_08."""
    seen_ids: set[str] = set()
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    if len(lines) != EXPECTED_PAGE_COUNT:
        raise ValueError(
            f"Nombre de pages inattendu dans {jsonl_path.name} : {len(lines)} != {EXPECTED_PAGE_COUNT}"
        )

    for idx, line in enumerate(lines):
        rec = json.loads(line)
        missing = REQUIRED_OCR_PAGE_FIELDS - set(rec.keys())
        if missing:
            raise ValueError(f"Champs manquants à l'index {idx} : {sorted(missing)}")
        if rec["document_id"] != TARGET_DOC_ID:
            raise ValueError(f"document_id inattendu : {rec['document_id']}")
        if rec["source_sha256"] != expected_source_sha256:
            raise ValueError("source_sha256 du JSONL ne correspond pas au PDF brut.")
        if rec["page_index"] != idx or rec["page_number"] != idx + 1:
            raise ValueError(f"Numérotation incohérente à la ligne {idx}")
        expected_pid = f"{TARGET_DOC_ID}_PAGE_{idx + 1:04d}"
        if rec["page_id"] != expected_pid:
            raise ValueError(f"page_id attendu {expected_pid}, trouvé {rec['page_id']}")
        if expected_pid in seen_ids:
            raise ValueError(f"page_id dupliqué : {expected_pid}")
        seen_ids.add(expected_pid)


def import_ocr_bundle(
    bundle_zip_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Valide et importe de manière idempotente ocr_output_bundle.zip."""
    if not bundle_zip_path.is_file():
        raise FileNotFoundError(f"Archive OCR introuvable : {bundle_zip_path}")

    raw_manifest_path = project_root / "data" / "raw" / "metadata" / "raw_manifest.json"
    with raw_manifest_path.open("r", encoding="utf-8") as fh:
        raw_manifest = json.load(fh)
    doc_raw = next(
        (d for d in raw_manifest.get("documents", []) if d.get("document_id") == TARGET_DOC_ID),
        None,
    )
    if doc_raw is None:
        raise ValueError(f"{TARGET_DOC_ID} introuvable dans raw_manifest.json")
    expected_pdf_sha256 = doc_raw["sha256"]

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        with zipfile.ZipFile(bundle_zip_path, "r") as zf:
            members = validate_zip_members(zf, tmp_dir)
            if set(members) != ALLOWED_ARCHIVE_FILES:
                missing_files = sorted(ALLOWED_ARCHIVE_FILES - set(members))
                raise ValueError(f"Fichiers manquants dans l'archive : {missing_files}")
            zf.extractall(tmp_dir)

        manifest_tmp = tmp_dir / "data" / "interim" / "metadata" / "ocr_manifest.json"
        ocr_manifest = json.loads(manifest_tmp.read_text(encoding="utf-8"))

        if ocr_manifest.get("document_id") != TARGET_DOC_ID:
            raise ValueError("document_id invalide dans ocr_manifest.json")
        if ocr_manifest.get("source_sha256") != expected_pdf_sha256:
            raise ValueError("source_sha256 dans ocr_manifest.json ne correspond pas au PDF source.")

        # Vérification des SHA-256 de chaque fichier généré
        output_files = ocr_manifest.get("output_files", {})
        for rel_path, info in output_files.items():
            candidate = tmp_dir / rel_path
            if not candidate.is_file():
                raise ValueError(f"Fichier déclaré manquant dans l'archive : {rel_path}")
            actual_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
            if actual_hash != info.get("sha256"):
                raise ValueError(f"SHA-256 invalide pour {rel_path}")

        # Validation du schéma JSONL des 25 pages
        jsonl_tmp = tmp_dir / "data" / "interim" / "extracted_pages" / "consumer_protection" / "CON_LAW_31_08.jsonl"
        _validate_extracted_jsonl(jsonl_tmp, expected_pdf_sha256)

        # Contrôle d'idempotence locale
        local_manifest_path = project_root / "data" / "interim" / "metadata" / "ocr_manifest.json"
        if local_manifest_path.is_file():
            local_manifest = json.loads(local_manifest_path.read_text(encoding="utf-8"))
            if (
                local_manifest.get("source_sha256") == ocr_manifest.get("source_sha256")
                and local_manifest.get("ocr_config") == ocr_manifest.get("ocr_config")
                and all(
                    (project_root / rel).is_file()
                    and compute_sha256(project_root / rel) == info.get("sha256")
                    for rel, info in output_files.items()
                )
            ):
                return {
                    "status": "skipped_idempotent",
                    "imported_files": sorted(ALLOWED_ARCHIVE_FILES),
                    "pages_verified": EXPECTED_PAGE_COUNT,
                }

        # Copie contrôlée vers les destinations finales
        for rel in sorted(ALLOWED_ARCHIVE_FILES):
            src = tmp_dir / rel
            dst = project_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())

    return {
        "status": "imported",
        "imported_files": sorted(ALLOWED_ARCHIVE_FILES),
        "pages_verified": EXPECTED_PAGE_COUNT,
    }


def main() -> int:
    """Point d'entrée CLI pour l'importation locale des résultats Colab."""
    parser = argparse.ArgumentParser(description="Importe ocr_output_bundle.zip depuis Google Colab.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_BUNDLE_PATH, help="Chemin vers ocr_output_bundle.zip")
    args = parser.parse_args()

    print("=== Importation des résultats OCR Colab (Phase 3B-COLAB-3) ===")
    result = import_ocr_bundle(args.zip, PROJECT_ROOT)
    print(f"[OK] Statut : {result['status']} | Pages vérifiées : {result['pages_verified']}")
    for f in result["imported_files"]:
        print(f"  - {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
