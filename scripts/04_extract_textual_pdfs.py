"""Script CLI d'extraction structurée des PDF textuels français (Phase 3A)."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.pdf_extractor import run_extraction_pipeline  # noqa: E402


def main() -> int:
    """Lance l'extraction séquentielle des 10 PDF textuels français."""
    raw_manifest_path = PROJECT_ROOT / "data" / "raw" / "metadata" / "raw_manifest.json"
    catalog_path = PROJECT_ROOT / "configs" / "legal_sources.yaml"

    with catalog_path.open("r", encoding="utf-8") as handle:
        catalog = yaml.safe_load(handle)
    catalog_by_id = {d["document_id"]: d for d in catalog.get("documents", [])}

    print("=== Extraction structurée des PDF textuels (Phase 3A) ===")
    manifest = run_extraction_pipeline(
        project_root=PROJECT_ROOT,
        raw_manifest_path=raw_manifest_path,
        catalog_by_id=catalog_by_id,
    )

    docs = manifest["documents"]
    extracted_count = sum(1 for d in docs if d["extraction_status"] == "extracted")
    skipped_count = sum(1 for d in docs if d["extraction_status"] == "skipped_idempotent")
    error_pages = sum(d["pages_error"] for d in docs)
    total_pages = sum(d["pages_processed"] for d in docs)
    total_chars = sum(d["character_count"] for d in docs)

    print(f"[INFO] Documents traités : {len(docs)} (extraits={extracted_count}, ignorés_idempotence={skipped_count})")
    print(f"[INFO] Documents exclus : {len(manifest['excluded_documents'])}")
    for excl in manifest["excluded_documents"]:
        print(f"  - {excl['document_id']}: {excl['reason']}")
    print(f"[INFO] Total pages traitées : {total_pages} | Caractères : {total_chars} | Erreurs : {error_pages}")

    if error_pages > 0:
        print("[ERREUR] Des erreurs d'extraction ont été rencontrées.")
        return 1

    print("=== SUCCÈS : Extraction Phase 3A terminée ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
