"""Script CLI d'exécution du nettoyage non destructif des 11 documents (Phase 3C)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.text_cleaner import run_cleaning_pipeline  # noqa: E402


def main() -> int:
    """Lance le nettoyage séquentiel et idempotent des 560 pages françaises."""
    print("=== Nettoyage non destructif des textes juridiques (Phase 3C) ===")
    manifest = run_cleaning_pipeline(PROJECT_ROOT)
    docs = manifest["documents"]
    cleaned = sum(1 for d in docs if d["cleaning_status"] == "cleaned")
    skipped = sum(1 for d in docs if d["cleaning_status"] == "skipped_idempotent")
    raw_c = sum(d["raw_character_count"] for d in docs)
    clean_c = sum(d["cleaned_character_count"] for d in docs)

    print(f"[INFO] Documents traités : {len(docs)} (nettoyés={cleaned}, ignorés_idempotence={skipped})")
    print(f"[INFO] Pages totales : {manifest['total_pages']}")
    print(f"[INFO] Caractères bruts : {raw_c} -> nettoyés : {clean_c} (delta : {clean_c - raw_c})")
    print("=== SUCCÈS : Nettoyage Phase 3C terminé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
