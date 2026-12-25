"""Script d'audit global du corpus français extrait (Phases 3A + 3B).

Recalcule les statistiques directement depuis les fichiers JSONL importés,
vérifie l'unicité des 560 page_id, l'intégrité des 12 PDF bruts originaux,
la protection des fichiers de la Phase 3A et l'exclusion de la référence arabe.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_validator import compute_sha256  # noqa: E402

GLOBAL_AUDIT_PATH = PROJECT_ROOT / "data" / "interim" / "metadata" / "global_extraction_audit.json"


def _scan_jsonl_file(jsonl_path: Path) -> tuple[list[str], int, int, int, int]:
    """Lit un JSONL page par page et vérifie numérotation, caractères et mots."""
    page_ids: list[str] = []
    empty_pages = 0
    total_chars = 0
    total_words = 0
    numbering_errors = 0

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for expected_idx, line in enumerate(fh):
            rec = json.loads(line)
            page_ids.append(rec["page_id"])
            if rec.get("page_index") != expected_idx or rec.get("page_number") != expected_idx + 1:
                numbering_errors += 1
            chars = int(rec.get("character_count") or 0)
            words = int(rec.get("word_count") or 0)
            if chars == 0 or rec.get("extraction_status") == "empty":
                empty_pages += 1
            total_chars += chars
            total_words += words

    return page_ids, empty_pages, total_chars, total_words, numbering_errors


def run_global_corpus_audit(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Exécute l'audit global des phases 3A (direct) et 3B (OCR)."""
    raw_manifest_path = project_root / "data" / "raw" / "metadata" / "raw_manifest.json"
    ext_manifest_path = project_root / "data" / "interim" / "metadata" / "extraction_manifest.json"
    ocr_manifest_path = project_root / "data" / "interim" / "metadata" / "ocr_manifest.json"

    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    ext_manifest = json.loads(ext_manifest_path.read_text(encoding="utf-8"))
    ocr_manifest = json.loads(ocr_manifest_path.read_text(encoding="utf-8"))

    # 1. Intégrité des 12 PDF originaux dans data/raw/
    raw_pdf_errors: list[str] = []
    for doc in raw_manifest.get("documents", []):
        pdf_path = project_root / doc["relative_file_path"]
        if not pdf_path.is_file() or compute_sha256(pdf_path) != doc["sha256"]:
            raw_pdf_errors.append(doc["document_id"])

    # 2. Extraction directe (Phase 3A)
    seen_page_ids: set[str] = set()
    duplicate_page_ids: list[str] = []
    phase3a_integrity_errors: list[str] = []

    direct_docs = 0
    direct_pages = 0
    direct_chars = 0
    direct_words = 0
    direct_empty = 0
    direct_num_errors = 0

    for doc_entry in ext_manifest.get("documents", []):
        direct_docs += 1
        out_files = doc_entry.get("output_files", {})
        for info in out_files.values():
            fp = project_root / info["relative_path"]
            if not fp.is_file() or compute_sha256(fp) != info["sha256"]:
                phase3a_integrity_errors.append(info["relative_path"])

        pages_jsonl = project_root / out_files["extracted_pages_jsonl"]["relative_path"]
        pids, empty_c, chars_c, words_c, num_err = _scan_jsonl_file(pages_jsonl)
        for pid in pids:
            if pid in seen_page_ids:
                duplicate_page_ids.append(pid)
            seen_page_ids.add(pid)
        direct_pages += len(pids)
        direct_empty += empty_c
        direct_chars += chars_c
        direct_words += words_c
        direct_num_errors += num_err

    # 3. Extraction OCR (Phase 3B)
    ocr_integrity_errors: list[str] = []
    for rel_path, info in ocr_manifest.get("output_files", {}).items():
        fp = project_root / rel_path
        if not fp.is_file() or compute_sha256(fp) != info["sha256"]:
            ocr_integrity_errors.append(rel_path)

    ocr_jsonl = project_root / "data" / "interim" / "extracted_pages" / "consumer_protection" / "CON_LAW_31_08.jsonl"
    ocr_pids, ocr_empty, ocr_chars, ocr_words, ocr_num_err = _scan_jsonl_file(ocr_jsonl)
    for pid in ocr_pids:
        if pid in seen_page_ids:
            duplicate_page_ids.append(pid)
        seen_page_ids.add(pid)

    # 4. Vérification de l'exclusion de la référence arabe
    interim_ar_files = list((project_root / "data" / "interim").rglob("*AR_REF*"))

    audit = {
        "direct_extraction": {
            "documents": direct_docs,
            "pages": direct_pages,
            "characters": direct_chars,
            "words": direct_words,
            "empty_pages": direct_empty,
            "numbering_errors": direct_num_errors,
        },
        "ocr_extraction": {
            "documents": 1,
            "pages": len(ocr_pids),
            "characters": ocr_chars,
            "words": ocr_words,
            "empty_pages": ocr_empty,
            "numbering_errors": ocr_num_err,
        },
        "total_french_corpus": {
            "documents": direct_docs + 1,
            "pages": direct_pages + len(ocr_pids),
            "characters": direct_chars + ocr_chars,
            "words": direct_words + ocr_words,
            "unique_page_ids": len(seen_page_ids),
        },
        "duplicate_page_ids": duplicate_page_ids,
        "raw_pdf_integrity_errors": raw_pdf_errors,
        "phase3a_integrity_errors": phase3a_integrity_errors,
        "ocr_integrity_errors": ocr_integrity_errors,
        "arabic_reference_excluded": len(interim_ar_files) == 0,
    }
    return audit


def main() -> int:
    """Point d'entrée CLI de l'audit global du corpus français."""
    print("=== Audit global du corpus français (Phases 3A + 3B) ===")
    audit = run_global_corpus_audit(PROJECT_ROOT)

    GLOBAL_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    GLOBAL_AUDIT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    d = audit["direct_extraction"]
    o = audit["ocr_extraction"]
    t = audit["total_french_corpus"]

    print(f"[INFO] Extraction directe (3A) : {d['documents']} docs | {d['pages']} pages | {d['characters']} car. | {d['words']} mots")
    print(f"[INFO] Extraction OCR (3B)     : {o['documents']} doc  | {o['pages']} pages | {o['characters']} car. | {o['words']} mots")
    print(f"[INFO] Total corpus français   : {t['documents']} docs | {t['pages']} pages | {t['characters']} car. | {t['words']} mots")
    print(f"[INFO] page_id uniques         : {t['unique_page_ids']} | Doublons : {len(audit['duplicate_page_ids'])}")
    print(f"[INFO] Erreurs PDF bruts       : {len(audit['raw_pdf_integrity_errors'])}")
    print(f"[INFO] Erreurs intégrité 3A/3B : {len(audit['phase3a_integrity_errors'])} / {len(audit['ocr_integrity_errors'])}")
    print(f"[INFO] Référence arabe exclue  : {audit['arabic_reference_excluded']}")

    has_error = (
        bool(audit["duplicate_page_ids"])
        or bool(audit["raw_pdf_integrity_errors"])
        or bool(audit["phase3a_integrity_errors"])
        or bool(audit["ocr_integrity_errors"])
        or not audit["arabic_reference_excluded"]
        or d["empty_pages"] > 0
        or o["empty_pages"] > 0
        or d["numbering_errors"] > 0
        or o["numbering_errors"] > 0
    )
    if has_error:
        print("[ERREUR] Anomalies détectées lors de l'audit global.")
        return 1

    print("=== SUCCÈS : Audit global Phases 3A + 3B validé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
