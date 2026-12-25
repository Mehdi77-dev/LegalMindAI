"""Script d'audit qualité de l'extraction textuelle (Phase 3A).

Analyse les fichiers JSONL extraits page par page (sans modifier les textes),
compare les métriques avec l'audit brut de la Phase 2B et produit
data/interim/metadata/extraction_quality_report.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_AUDIT_PATH = PROJECT_ROOT / "data" / "raw" / "metadata" / "raw_audit_summary.json"
EXTRACTION_MANIFEST_PATH = PROJECT_ROOT / "data" / "interim" / "metadata" / "extraction_manifest.json"
QUALITY_REPORT_PATH = PROJECT_ROOT / "data" / "interim" / "metadata" / "extraction_quality_report.json"

ARTICLE_PATTERN = re.compile(r"\bArticle\s+\d+", re.IGNORECASE)
CHAPTER_PATTERN = re.compile(r"\b(?:Chapitre|Titre|Livre|Section)\s+[IVXLCDM\d]+", re.IGNORECASE)
LAW_REF_PATTERN = re.compile(r"\b(?:Dahir|Loi|Décret|Bulletin\s+Officiel)\b", re.IGNORECASE)


def audit_extraction(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Audite l'ensemble des fichiers JSONL extraits et génère le bilan qualité."""
    manifest_path = project_root / "data" / "interim" / "metadata" / "extraction_manifest.json"
    raw_audit_path = project_root / "data" / "raw" / "metadata" / "raw_audit_summary.json"

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    expected_pages = 535
    expected_chars = 953405
    if raw_audit_path.is_file():
        with raw_audit_path.open("r", encoding="utf-8") as handle:
            raw_audit = json.load(handle)
        fr_stats = raw_audit.get("french_corpus", {})
        expected_pages = int(fr_stats.get("text_pages", 535))
        expected_chars = int(fr_stats.get("extracted_characters", 953405))

    seen_page_ids: set[str] = set()
    duplicate_page_ids: list[str] = []
    per_document_stats: list[dict[str, Any]] = []

    total_extracted_pages = 0
    total_empty_pages = 0
    total_short_pages = 0
    total_chars = 0
    total_words = 0
    total_blocks = 0
    total_unicode_replacement_pages = 0
    total_control_char_pages = 0
    total_reading_order_diff_pages = 0
    total_numbering_errors = 0
    total_output_bytes = 0

    for doc_entry in manifest.get("documents", []):
        doc_id = doc_entry["document_id"]
        out_files = doc_entry.get("output_files", {})
        pages_rel = out_files["extracted_pages_jsonl"]["relative_path"]
        pages_path = project_root / pages_rel

        for info in out_files.values():
            total_output_bytes += int(info.get("size_bytes") or 0)

        doc_pages = 0
        doc_empty = 0
        doc_short = 0
        doc_chars = 0
        doc_words = 0
        doc_blocks = 0
        doc_unicode_err = 0
        doc_ctrl_err = 0
        doc_ro_diff = 0
        doc_num_err = 0
        article_pages = 0
        chapter_pages = 0
        law_ref_pages = 0

        with pages_path.open("r", encoding="utf-8") as fh:
            for expected_idx, line in enumerate(fh):
                rec = json.loads(line)
                doc_pages += 1
                page_id = rec.get("page_id", "")
                if page_id in seen_page_ids:
                    duplicate_page_ids.append(page_id)
                seen_page_ids.add(page_id)

                p_idx = rec.get("page_index")
                p_num = rec.get("page_number")
                if p_idx != expected_idx or p_num != expected_idx + 1:
                    doc_num_err += 1

                chars = int(rec.get("character_count") or 0)
                words = int(rec.get("word_count") or 0)
                blocks = int(rec.get("text_block_count") or 0)
                flags = set(rec.get("quality_flags") or [])

                doc_chars += chars
                doc_words += words
                doc_blocks += blocks

                if "empty_page" in flags or rec.get("extraction_status") == "empty":
                    doc_empty += 1
                if "short_page" in flags:
                    doc_short += 1
                if "unicode_replacement_char" in flags:
                    doc_unicode_err += 1
                if "unusual_control_chars" in flags:
                    doc_ctrl_err += 1
                if "reading_order_differs" in flags:
                    doc_ro_diff += 1

                raw_text = rec.get("raw_text", "")
                if ARTICLE_PATTERN.search(raw_text):
                    article_pages += 1
                if CHAPTER_PATTERN.search(raw_text):
                    chapter_pages += 1
                if LAW_REF_PATTERN.search(raw_text):
                    law_ref_pages += 1

        total_extracted_pages += doc_pages
        total_empty_pages += doc_empty
        total_short_pages += doc_short
        total_chars += doc_chars
        total_words += doc_words
        total_blocks += doc_blocks
        total_unicode_replacement_pages += doc_unicode_err
        total_control_char_pages += doc_ctrl_err
        total_reading_order_diff_pages += doc_ro_diff
        total_numbering_errors += doc_num_err

        avg_chars = round(doc_chars / doc_pages, 2) if doc_pages else 0.0
        per_document_stats.append(
            {
                "document_id": doc_id,
                "pages_extracted": doc_pages,
                "empty_pages": doc_empty,
                "short_pages": doc_short,
                "character_count": doc_chars,
                "word_count": doc_words,
                "text_block_count": doc_blocks,
                "avg_chars_per_page": avg_chars,
                "reading_order_diff_pages": doc_ro_diff,
                "unicode_replacement_pages": doc_unicode_err,
                "control_char_pages": doc_ctrl_err,
                "numbering_errors": doc_num_err,
                "exploratory_legal_signals": {
                    "pages_with_articles": article_pages,
                    "pages_with_structure_headings": chapter_pages,
                    "pages_with_law_references": law_ref_pages,
                },
            }
        )

    missing_pages = max(0, expected_pages - total_extracted_pages)
    report = {
        "documents_processed": len(per_document_stats),
        "expected_pages_phase2B": expected_pages,
        "extracted_pages": total_extracted_pages,
        "missing_pages": missing_pages,
        "empty_pages": total_empty_pages,
        "short_pages": total_short_pages,
        "expected_characters_phase2B": expected_chars,
        "extracted_characters": total_chars,
        "character_delta_vs_phase2B": total_chars - expected_chars,
        "total_words": total_words,
        "total_text_blocks": total_blocks,
        "avg_chars_per_page": round(total_chars / total_extracted_pages, 2)
        if total_extracted_pages
        else 0.0,
        "unicode_replacement_pages": total_unicode_replacement_pages,
        "control_char_pages": total_control_char_pages,
        "reading_order_diff_pages": total_reading_order_diff_pages,
        "duplicate_page_ids": duplicate_page_ids,
        "numbering_errors": total_numbering_errors,
        "total_generated_bytes": total_output_bytes,
        "total_generated_mib": round(total_output_bytes / (1024 * 1024), 3),
        "per_document": per_document_stats,
    }
    return report


def main() -> int:
    """Point d'entrée CLI pour le contrôle qualité de l'extraction."""
    print("=== Audit qualité de l'extraction textuelle (Phase 3A) ===")
    report = audit_extraction(PROJECT_ROOT)

    QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with QUALITY_REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"[INFO] Documents traités : {report['documents_processed']}")
    print(f"[INFO] Pages extraites : {report['extracted_pages']} / attendues : {report['expected_pages_phase2B']} (manquantes : {report['missing_pages']}, vides : {report['empty_pages']})")
    print(f"[INFO] Caractères extraits : {report['extracted_characters']} (réf Phase 2B : {report['expected_characters_phase2B']}, delta : {report['character_delta_vs_phase2B']})")
    print(f"[INFO] Mots : {report['total_words']} | Blocs textuels : {report['total_text_blocks']} | Moyenne car/page : {report['avg_chars_per_page']}")
    print(f"[INFO] Volume généré (interim) : {report['total_generated_bytes']} octets ({report['total_generated_mib']} MiB)")
    print(f"[INFO] Pages courtes : {report['short_pages']} | Différence ordre lecture : {report['reading_order_diff_pages']}")
    print(f"[INFO] Caractères de remplacement Unicode : {report['unicode_replacement_pages']} | Contrôle inhabituels : {report['control_char_pages']}")
    print(f"[INFO] IDs dupliqués : {len(report['duplicate_page_ids'])} | Erreurs numérotation : {report['numbering_errors']}")

    if report["missing_pages"] > 0 or report["duplicate_page_ids"] or report["numbering_errors"] > 0:
        print("[ERREUR] Anomalies critiques détectées.")
        return 1

    print("=== SUCCÈS : Contrôle qualité Phase 3A validé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
