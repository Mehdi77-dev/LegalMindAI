"""Script CLI de construction du dataset juridique final (Phase 3D)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.dataset_builder import build_legal_dataset  # noqa: E402


def main() -> int:
    """Construit et standardise les fichiers finaux dans data/processed/."""
    print("=== Construction du dataset juridique final (Phase 3D) ===")
    manifest = build_legal_dataset(PROJECT_ROOT)
    print(f"[INFO] Statut : {manifest['build_status']}")
    print(f"[INFO] Documents : {manifest['total_documents']} | Total articles : {manifest['total_articles']}")
    print(f"[INFO] Éligibles retrieval fiable : {manifest['eligible_articles']} | Exclus (OCR/révision) : {manifest['excluded_articles']}")
    print(f"[INFO] Par domaine : {manifest['articles_by_domain']}")
    print(f"[INFO] Passages supplémentaires : {manifest['supplementary_segments']}")
    print("=== SUCCÈS : Dataset Phase 3D construit ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
