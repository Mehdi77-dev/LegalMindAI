"""Script d'audit qualité et de couverture de la segmentation juridique (Phase 3C)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

QUALITY_REPORT_PATH = (
    PROJECT_ROOT / "data" / "interim" / "metadata" / "segmentation_quality_report.json"
)


def audit_segmentation(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Audite la segmentation par article et calcule le bilan de couverture."""
    meta_dir = project_root / "data" / "interim" / "metadata"
    clean_manifest = json.loads((meta_dir / "cleaning_manifest.json").read_text(encoding="utf-8"))
    seg_manifest = json.loads((meta_dir / "segmentation_manifest.json").read_text(encoding="utf-8"))

    clean_by_doc = {d["document_id"]: d for d in clean_manifest.get("documents", [])}

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    by_domain: Counter[str] = Counter()
    per_document: list[dict[str, Any]] = []

    total_articles = 0
    total_multipage = 0
    total_bis_ter = 0
    total_collisions = 0
    total_superscript_stripped = 0
    total_empty = 0
    total_short = 0
    total_long = 0
    total_review = 0
    total_unassigned_segments = 0
    total_article_chars = 0
    total_unassigned_chars = 0
    total_raw_chars = 0
    total_cleaned_chars = 0

    for doc_entry in seg_manifest.get("documents", []):
        doc_id = doc_entry["document_id"]
        domain = doc_entry["legal_domain"]
        c_entry = clean_by_doc.get(doc_id, {})
        raw_c = int(c_entry.get("raw_character_count") or 0)
        clean_c = int(c_entry.get("cleaned_character_count") or 0)
        total_raw_chars += raw_c
        total_cleaned_chars += clean_c

        art_path = project_root / doc_entry["articles_jsonl"]
        unass_path = project_root / doc_entry["unassigned_jsonl"]

        doc_articles = 0
        doc_multi = 0
        doc_bis_ter = 0
        doc_coll = 0
        doc_review = 0
        doc_art_chars = 0

        for line in art_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            art = json.loads(line)
            doc_articles += 1
            total_articles += 1
            by_domain[domain] += 1

            aid = art["article_id"]
            if aid in seen_ids:
                duplicate_ids.append(aid)
            seen_ids.add(aid)

            if art.get("segmentation_status") == "multipage":
                doc_multi += 1
                total_multipage += 1

            num = str(art.get("article_number", "")).lower()
            if any(tok in num for tok in ("bis", "ter", "quater", "quinquies", "sexies")):
                doc_bis_ter += 1
                total_bis_ter += 1

            flags = set(art.get("quality_flags") or [])
            if "article_id_collision" in flags:
                doc_coll += 1
                total_collisions += 1
            if "footnote_superscript_stripped" in flags:
                total_superscript_stripped += 1
            if "empty_article" in flags:
                total_empty += 1
            if "very_short_article" in flags:
                total_short += 1
            if "very_long_article" in flags:
                total_long += 1
            if art.get("human_review_required"):
                doc_review += 1
                total_review += 1

            doc_art_chars += int(art.get("character_count") or 0)

        doc_unass_segs = 0
        doc_unass_chars = 0
        for line in unass_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            seg = json.loads(line)
            doc_unass_segs += 1
            total_unassigned_segments += 1
            doc_unass_chars += len(seg.get("text", ""))

        total_article_chars += doc_art_chars
        total_unassigned_chars += doc_unass_chars

        covered = doc_art_chars + doc_unass_chars
        coverage_ratio = round(covered / clean_c, 4) if clean_c else 0.0

        per_document.append(
            {
                "document_id": doc_id,
                "legal_domain": domain,
                "pages_processed": doc_entry["pages_processed"],
                "article_count": doc_articles,
                "multipage_articles": doc_multi,
                "bis_ter_articles": doc_bis_ter,
                "id_collisions": doc_coll,
                "review_required_articles": doc_review,
                "unassigned_segments": doc_unass_segs,
                "cleaned_chars": clean_c,
                "article_chars": doc_art_chars,
                "unassigned_chars": doc_unass_chars,
                "coverage_ratio_vs_cleaned": coverage_ratio,
            }
        )

    total_covered = total_article_chars + total_unassigned_chars
    report = {
        "documents_processed": len(per_document),
        "pages_processed": clean_manifest.get("total_pages", 0),
        "total_articles": total_articles,
        "articles_by_domain": dict(by_domain),
        "multipage_articles": total_multipage,
        "bis_ter_articles": total_bis_ter,
        "duplicate_article_ids": duplicate_ids,
        "article_id_collisions": total_collisions,
        "superscript_stripped_count": total_superscript_stripped,
        "unassigned_segments": total_unassigned_segments,
        "empty_articles": total_empty,
        "very_short_articles": total_short,
        "very_long_articles": total_long,
        "review_required_articles": total_review,
        "raw_character_count": total_raw_chars,
        "cleaned_character_count": total_cleaned_chars,
        "removed_by_cleaning_chars": total_raw_chars - total_cleaned_chars,
        "attributed_article_chars": total_article_chars,
        "unassigned_chars": total_unassigned_chars,
        "overall_coverage_ratio_vs_cleaned": round(total_covered / total_cleaned_chars, 4)
        if total_cleaned_chars
        else 0.0,
        "per_document": per_document,
    }
    return report


def main() -> int:
    """Point d'entrée CLI pour l'audit de segmentation."""
    print("=== Audit de la segmentation juridique (Phase 3C) ===")
    report = audit_segmentation(PROJECT_ROOT)

    QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] Documents : {report['documents_processed']} | Pages : {report['pages_processed']}")
    print(f"[INFO] Total articles : {report['total_articles']} | Par domaine : {report['articles_by_domain']}")
    print(f"[INFO] Multipages : {report['multipage_articles']} | bis/ter : {report['bis_ter_articles']}")
    print(f"[INFO] Collisions ID (_DUP) : {report['article_id_collisions']} | Exposants détachés : {report['superscript_stripped_count']}")
    print(f"[INFO] Articles à réviser (OCR) : {report['review_required_articles']}")
    print(f"[INFO] Passages non attribués : {report['unassigned_segments']} ({report['unassigned_chars']} car.)")
    print(f"[INFO] Couverture vs nettoyé : {report['overall_coverage_ratio_vs_cleaned']} ({report['attributed_article_chars']} + {report['unassigned_chars']} / {report['cleaned_character_count']})")
    print(f"[INFO] Retiré par nettoyage : {report['removed_by_cleaning_chars']} car.")
    print(f"[INFO] IDs dupliqués : {len(report['duplicate_article_ids'])} | Articles vides : {report['empty_articles']}")

    if report["duplicate_article_ids"] or report["empty_articles"] > 0:
        print("[ERREUR] Anomalies critiques détectées.")
        return 1

    print("=== SUCCÈS : Audit segmentation Phase 3C validé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
