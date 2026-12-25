"""Script d'audit complet du corpus juridique brut et du manifeste (Phase 2B).

Calcule séparément les statistiques du corpus français initial et des
références externes, vérifie la cohérence disque/manifeste et signale les
risques d'actualité juridique.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_validator import (  # noqa: E402
    detect_binary_duplicates,
    detect_reference_duplicates,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_JSON_PATH = RAW_DIR / "metadata" / "raw_manifest.json"
AUDIT_JSON_PATH = RAW_DIR / "metadata" / "raw_audit_summary.json"
FUNDAMENTAL_IDS = ("LAB_LAW_65_99", "OBL_DOC_1913", "CON_LAW_31_08")


def _compute_group_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les statistiques agrégées pour un sous-ensemble du manifeste."""
    total_bytes = sum(int(r.get("file_size_bytes") or 0) for r in records)
    by_domain = dict(Counter(r.get("legal_domain") for r in records))
    by_class = dict(Counter(r.get("pdf_classification") for r in records))
    return {
        "document_count": len(records),
        "by_domain": by_domain,
        "total_pages": sum(int(r.get("page_count") or 0) for r in records),
        "text_pages": sum(int(r.get("text_page_count") or 0) for r in records),
        "non_text_pages": sum(int(r.get("non_text_page_count") or 0) for r in records),
        "extracted_characters": sum(int(r.get("extracted_character_count") or 0) for r in records),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "classification_counts": by_class,
        "ocr_required_count": sum(1 for r in records if r.get("ocr_required") is True),
        "invalid_count": sum(1 for r in records if r.get("integrity_status") != "valid"),
    }


def audit_raw_corpus(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Audite data/raw/ par rapport à raw_manifest.json et retourne le bilan."""
    manifest_path = project_root / "data" / "raw" / "metadata" / "raw_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    records: list[dict[str, Any]] = manifest.get("documents", [])
    fr_records = [r for r in records if r.get("corpus_scope") == "initial_fr_corpus"]
    ext_records = [r for r in records if r.get("corpus_scope") == "external_reference_only"]

    raw_root = project_root / "data" / "raw"
    disk_pdfs = {
        p.relative_to(project_root).as_posix()
        for p in raw_root.rglob("*.pdf")
    }
    manifest_paths = {
        r.get("relative_file_path")
        for r in records
        if r.get("relative_file_path")
    }

    files_missing_from_manifest = sorted(disk_pdfs - manifest_paths)
    manifest_missing_on_disk = sorted(
        p for p in manifest_paths if not (project_root / p).is_file()
    )

    binary_duplicates = detect_binary_duplicates(records)
    reference_duplicates = detect_reference_duplicates(records)

    present_ids = {r.get("document_id") for r in records}
    missing_fundamentals = [doc_id for doc_id in FUNDAMENTAL_IDS if doc_id not in present_ids]

    summary = {
        "overall": _compute_group_stats(records),
        "french_corpus": _compute_group_stats(fr_records),
        "external_references": _compute_group_stats(ext_records),
        "disk_pdf_count": len(disk_pdfs),
        "files_missing_from_manifest": files_missing_from_manifest,
        "manifest_missing_on_disk": manifest_missing_on_disk,
        "binary_duplicates_sha256": binary_duplicates,
        "potential_reference_duplicates": reference_duplicates,
        "fundamental_texts_present": len(missing_fundamentals) == 0,
        "missing_fundamental_texts": missing_fundamentals,
        "legal_version_caveats": [
            "Code du travail (LAB_LAW_65_99) : version française consolidée au 26 octobre 2011 (modifications postérieures possibles).",
            "Code des obligations et contrats (OBL_DOC_1913) : date exacte de consolidation interne à vérifier dans son contenu (upload Adala 2024).",
            "Loi 31-08 française (CON_LAW_31_08) : PDF scanné (25 pages) nécessitant un OCR en Phase 3.",
            "Référence arabe (CON_LAW_31_08_AR_REF) : version consolidée SGG datée du 22 mai 2025, conservée hors corpus français.",
            "Incertitudes d'actualité juridique : l'origine officielle d'un PDF ne garantit pas qu'il intègre le dernier amendement en vigueur.",
            "Conditions de réutilisation : aucune licence ouverte explicite identifiée (usage académique uniquement, sans redistribution publique).",
        ],
    }
    return summary


def main() -> int:
    """Point d'entrée CLI pour l'audit du corpus brut."""
    print("=== Audit du corpus juridique brut (Phase 2B) ===")
    summary = audit_raw_corpus(PROJECT_ROOT)

    AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_JSON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    ov = summary["overall"]
    fr = summary["french_corpus"]
    ext = summary["external_references"]

    print(f"[INFO] Total PDFs dans le manifeste : {ov['document_count']} (sur disque : {summary['disk_pdf_count']})")
    print(f"[INFO] Corpus français : {fr['document_count']} PDFs | {fr['total_pages']} pages "
          f"({fr['text_pages']} textuelles, {fr['non_text_pages']} non textuelles) | "
          f"{fr['extracted_characters']} car. | {fr['total_bytes']} octets ({fr['total_mib']} MiB)")
    print(f"[INFO] Répartition FR par domaine : {fr['by_domain']}")
    print(f"[INFO] Classification FR : {fr['classification_counts']} | OCR requis : {fr['ocr_required_count']}")
    print(f"[INFO] Références externes : {ext['document_count']} PDF(s) | {ext['total_pages']} pages "
          f"({ext['text_pages']} textuelles) | {ext['extracted_characters']} car. | "
          f"{ext['total_bytes']} octets ({ext['total_mib']} MiB)")
    print(f"[INFO] Doublons SHA-256 : {len(summary['binary_duplicates_sha256'])}")
    print(f"[INFO] Fichiers invalides : {ov['invalid_count']}")
    print(f"[INFO] Absents du manifeste : {len(summary['files_missing_from_manifest'])}")
    print(f"[INFO] Références manifeste absentes du disque : {len(summary['manifest_missing_on_disk'])}")
    print(f"[INFO] Textes fondamentaux présents : {summary['fundamental_texts_present']}")

    print("\n--- Avertissements juridiques et réutilisation ---")
    for caveat in summary["legal_version_caveats"]:
        print(f"  * {caveat}")

    has_issues = (
        ov["invalid_count"] > 0
        or len(summary["files_missing_from_manifest"]) > 0
        or len(summary["manifest_missing_on_disk"]) > 0
        or len(summary["binary_duplicates_sha256"]) > 0
        or not summary["fundamental_texts_present"]
    )
    if has_issues:
        print("\n[WARN] Anomalies détectées lors de l'audit.")
        return 1

    print("\n=== SUCCÈS : Audit du corpus brut validé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
