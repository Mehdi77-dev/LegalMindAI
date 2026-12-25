"""Script CLI d'exécution du pipeline de téléchargement du corpus brut (Phase 2B)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.downloader import run_download_pipeline  # noqa: E402


def main() -> int:
    """Lance le téléchargement séquentiel des documents autorisés."""
    catalog_path = PROJECT_ROOT / "configs" / "legal_sources.yaml"
    print("=== Téléchargement du corpus juridique brut (Phase 2B) ===")
    records, failures = run_download_pipeline(
        project_root=PROJECT_ROOT,
        catalog_path=catalog_path,
    )

    downloaded = sum(1 for r in records if r["download_status"] == "downloaded")
    skipped = sum(1 for r in records if r["download_status"] == "skipped_existing_unchanged")
    conflicts = sum(1 for r in records if r["download_status"].startswith("conflict_"))

    print(f"[INFO] Documents traités dans le manifeste : {len(records)}")
    print(f"[OK]   Téléchargés : {downloaded}")
    print(f"[OK]   Ignorés (idempotence SHA-256) : {skipped}")
    if conflicts:
        print(f"[WARN] Conflits d'intégrité/version : {conflicts}")
    if failures:
        print(f"[ERREUR] Échecs enregistrés : {len(failures)}")
        for fail in failures:
            print(f"  - {fail['document_id']}: {fail['reason']}")
        return 1

    print("=== SUCCÈS : Corpus brut téléchargé et validé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
