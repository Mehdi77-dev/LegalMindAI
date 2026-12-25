"""Script d'audit et de validation intégrale du dataset final (Phase 3D)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_validator import compute_sha256  # noqa: E402
from src.preprocessing.dataset_schema import LegalArticleRecord  # noqa: E402


def validate_legal_dataset(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Valide l'intégrité, le schéma, la cohérence JSONL/Parquet et les sous-corpus."""
    processed_dir = project_root / "data" / "processed"
    meta_dir = processed_dir / "metadata"
    subsets_dir = processed_dir / "subsets"

    main_jsonl = processed_dir / "legal_articles.jsonl"
    main_parquet = processed_dir / "legal_articles.parquet"
    eligible_parquet = subsets_dir / "retrieval_eligible.parquet"
    review_parquet = subsets_dir / "review_required.parquet"
    supp_jsonl = processed_dir / "legal_supplementary_text.jsonl"
    raw_manifest_path = project_root / "data" / "raw" / "metadata" / "raw_manifest.json"
    report_path = meta_dir / "dataset_validation_report.json"

    errors: list[str] = []

    # 1. Relecture JSONL + validation Pydantic
    jsonl_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(main_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        rec = json.loads(line)
        try:
            LegalArticleRecord(**rec)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Ligne {line_no} ({rec.get('article_id')}): schéma invalide ({exc})")
        aid = rec["article_id"]
        if aid in seen_ids:
            errors.append(f"article_id dupliqué dans JSONL : {aid}")
        seen_ids.add(aid)
        jsonl_records.append(rec)

    # 2. Relecture Parquet principal et comparaison JSONL vs Parquet
    pq_records = pq.read_table(main_parquet).to_pylist()
    if len(jsonl_records) != len(pq_records):
        errors.append(f"Incohérence nombre de lignes JSONL ({len(jsonl_records)}) vs Parquet ({len(pq_records)})")
    else:
        for jr, pr in zip(jsonl_records, pq_records):
            if jr["article_id"] != pr["article_id"] or jr["cleaned_article_text"] != pr["cleaned_article_text"]:
                errors.append(f"Divergence JSONL/Parquet sur {jr['article_id']}")
                break

    # 3. Cohérence des sous-corpus
    elig_records = pq.read_table(eligible_parquet).to_pylist()
    rev_records = pq.read_table(review_parquet).to_pylist()

    elig_ids = {r["article_id"] for r in elig_records}
    rev_ids = {r["article_id"] for r in rev_records}
    overlap = elig_ids & rev_ids
    if overlap:
        errors.append(f"Chevauchement entre sous-corpus : {sorted(overlap)[:5]}")
    if elig_ids | rev_ids != seen_ids:
        errors.append("L'union des sous-corpus ne correspond pas au dataset principal.")

    ocr_leaks = [
        r["article_id"]
        for r in elig_records
        if r["extraction_method"] == "tesseract_ocr_colab"
        or r["verification_status"] == "ocr_review_required"
    ]
    if ocr_leaks:
        errors.append(f"Fuite d'articles OCR dans retrieval_eligible : {ocr_leaks[:5]}")

    # 4. Vérification des articles 65, 70, 79 et exclusion arabe
    by_id = {r["article_id"]: r for r in jsonl_records}
    for req_id in ("CON_LAW_31_08_ART_0065", "CON_LAW_31_08_ART_0070", "CON_LAW_31_08_ART_0079"):
        if req_id not in by_id:
            errors.append(f"Article obligatoire manquant : {req_id}")
        elif by_id[req_id]["eligible_for_reliable_retrieval"]:
            errors.append(f"{req_id} ne doit pas être éligible au retrieval fiable.")

    if any("AR_REF" in r["document_id"] for r in jsonl_records):
        errors.append("Référence arabe détectée dans le dataset français.")

    # 5. Intégrité des PDF sources
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    raw_by_id = {d["document_id"]: d["sha256"] for d in raw_manifest.get("documents", [])}
    for r in jsonl_records:
        expected_sha = raw_by_id.get(r["document_id"])
        if expected_sha != r["source_sha256"]:
            errors.append(f"SHA-256 source incohérent pour {r['article_id']}")
            break

    for doc in raw_manifest.get("documents", []):
        pdf_p = project_root / doc["relative_file_path"]
        if not pdf_p.is_file() or compute_sha256(pdf_p) != doc["sha256"]:
            errors.append(f"PDF brut altéré : {doc['document_id']}")

    supp_count = sum(1 for line in supp_jsonl.read_text(encoding="utf-8").splitlines() if line.strip())

    report = {
        "validation_status": "valid" if not errors else "invalid",
        "errors": errors,
        "total_documents": len({r["document_id"] for r in jsonl_records}),
        "total_articles_jsonl": len(jsonl_records),
        "total_articles_parquet": len(pq_records),
        "eligible_articles": len(elig_records),
        "review_required_articles": len(rev_records),
        "supplementary_segments": supp_count,
        "articles_by_domain": dict(Counter(r["legal_domain"] for r in jsonl_records)),
        "articles_by_document": dict(Counter(r["document_id"] for r in jsonl_records)),
        "ocr_leaks_count": len(ocr_leaks),
        "arabic_reference_excluded": not any("AR_REF" in r["document_id"] for r in jsonl_records),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """Point d'entrée CLI pour la validation du dataset final."""
    print("=== Validation intégrale du dataset juridique (Phase 3D) ===")
    report = validate_legal_dataset(PROJECT_ROOT)
    print(f"[INFO] Statut : {report['validation_status']}")
    print(f"[INFO] Documents : {report['total_documents']} | Articles JSONL/Parquet : {report['total_articles_jsonl']} / {report['total_articles_parquet']}")
    print(f"[INFO] Éligibles : {report['eligible_articles']} | Révision : {report['review_required_articles']} | Fuites OCR : {report['ocr_leaks_count']}")
    print(f"[INFO] Par domaine : {report['articles_by_domain']}")
    print(f"[INFO] Passages supplémentaires : {report['supplementary_segments']} | Réf. arabe exclue : {report['arabic_reference_excluded']}")

    if report["errors"]:
        print(f"[ERREUR] {len(report['errors'])} erreur(s) :")
        for err in report["errors"]:
            print(f"  - {err}")
        return 1

    print("=== SUCCÈS : Dataset Phase 3D validé ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
