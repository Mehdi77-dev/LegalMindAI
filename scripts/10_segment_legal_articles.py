"""Script CLI d'exécution de la segmentation juridique par article (Phase 3C)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.legal_segmenter import run_segmentation_pipeline  # noqa: E402


def main() -> int:
    """Lance la segmentation séquentielle et idempotente des 11 documents."""
    print("=== Segmentation juridique par article (Phase 3C) ===")
    manifest = run_segmentation_pipeline(PROJECT_ROOT)
    docs = manifest["documents"]
    seg = sum(1 for d in docs if d["segmentation_status"] == "segmented")
    skipped = sum(1 for d in docs if d["segmentation_status"] == "skipped_idempotent")

    print(f"[INFO] Documents traités : {len(docs)} (segmentés={seg}, ignorés_idempotence={skipped})")
    print(f"[INFO] Total articles détectés : {manifest['total_articles']}")
    print(f"[INFO] Articles en file de révision OCR : {manifest['total_review_articles']}")
    for d in docs:
        print(f"  - {d['document_id']}: {d['article_count']} articles (multipages={d['multipage_article_count']})")
    print("=== SUCCÈS : Segmentation Phase 3C terminée ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
