"""Constructeur déterministe et idempotent du dataset juridique final (Phase 3D).

Standardise les 2 150 articles via Pydantic, génère les formats JSONL et Parquet,
partitionne les sous-corpus (éligible vs révision OCR), conserve les passages
supplémentaires et produit le manifeste et le schéma JSON.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.ingestion.pdf_validator import compute_sha256
from src.preprocessing.dataset_schema import (
    DATASET_SCHEMA_VERSION,
    DocumentaryCorrectionRef,
    LegalArticleRecord,
)

DATASET_VERSION = "1.0.0"
BUILDER_PIPELINE_VERSION = "1.0.0"

# Schéma PyArrow explicite préservant les structures imbriquées
ARROW_SOURCE_FRAGMENT_TYPE = pa.struct(
    [
        pa.field("page_id", pa.string(), nullable=False),
        pa.field("page_number", pa.int64(), nullable=False),
        pa.field("line_count", pa.int64(), nullable=False),
    ]
)

ARROW_CORRECTION_REF_TYPE = pa.struct(
    [
        pa.field("correction_id", pa.string(), nullable=False),
        pa.field("correction_type", pa.string(), nullable=False),
        pa.field("evidence_capture", pa.string(), nullable=False),
        pa.field("validation_date", pa.string(), nullable=False),
        pa.field("verification_scope", pa.string(), nullable=False),
    ]
)

ARROW_ARTICLE_SCHEMA = pa.schema(
    [
        pa.field("article_id", pa.string(), nullable=False),
        pa.field("document_id", pa.string(), nullable=False),
        pa.field("legal_reference", pa.string(), nullable=False),
        pa.field("document_type", pa.string(), nullable=False),
        pa.field("document_title", pa.string(), nullable=False),
        pa.field("legal_domain", pa.string(), nullable=False),
        pa.field("country", pa.string(), nullable=False),
        pa.field("language", pa.string(), nullable=False),
        pa.field("corpus_scope", pa.string(), nullable=False),
        pa.field("article_number", pa.string(), nullable=False),
        pa.field("article_number_raw", pa.string(), nullable=False),
        pa.field("article_title", pa.string(), nullable=True),
        pa.field("book", pa.string(), nullable=True),
        pa.field("part", pa.string(), nullable=True),
        pa.field("title", pa.string(), nullable=True),
        pa.field("chapter", pa.string(), nullable=True),
        pa.field("section", pa.string(), nullable=True),
        pa.field("subsection", pa.string(), nullable=True),
        pa.field("raw_article_text", pa.string(), nullable=False),
        pa.field("cleaned_article_text", pa.string(), nullable=False),
        pa.field("character_count", pa.int64(), nullable=False),
        pa.field("word_count", pa.int64(), nullable=False),
        pa.field("source_url", pa.string(), nullable=False),
        pa.field("source_sha256", pa.string(), nullable=False),
        pa.field("source_relative_path", pa.string(), nullable=False),
        pa.field("page_start", pa.int64(), nullable=False),
        pa.field("page_end", pa.int64(), nullable=False),
        pa.field("source_page_ids", pa.list_(pa.string()), nullable=False),
        pa.field("source_fragments", pa.list_(ARROW_SOURCE_FRAGMENT_TYPE), nullable=False),
        pa.field("publication_date", pa.string(), nullable=True),
        pa.field("consolidation_date", pa.string(), nullable=True),
        pa.field("version_status", pa.string(), nullable=False),
        pa.field("extraction_method", pa.string(), nullable=False),
        pa.field("segmentation_status", pa.string(), nullable=False),
        pa.field("verification_status", pa.string(), nullable=False),
        pa.field("human_review_required", pa.bool_(), nullable=False),
        pa.field("ocr_quality_flags", pa.list_(pa.string()), nullable=False),
        pa.field("quality_flags", pa.list_(pa.string()), nullable=False),
        pa.field("eligible_for_reliable_retrieval", pa.bool_(), nullable=False),
        pa.field("retrieval_exclusion_reasons", pa.list_(pa.string()), nullable=False),
        pa.field("legal_currency_status", pa.string(), nullable=False),
        pa.field("segmentation_pipeline_version", pa.string(), nullable=False),
        pa.field("dataset_schema_version", pa.string(), nullable=False),
        pa.field("dataset_version", pa.string(), nullable=False),
        pa.field("processed_at_utc", pa.string(), nullable=False),
        pa.field("documentary_corrections", pa.list_(ARROW_CORRECTION_REF_TYPE), nullable=False),
    ]
)


def _resolve_legal_currency_and_consolidation(
    doc_id: str,
    catalog_entry: dict[str, Any],
    raw_entry: dict[str, Any],
) -> tuple[str | None, str | None, str]:
    """Détermine les dates officielles et le statut d'actualité juridique sans invention."""
    pub_date = raw_entry.get("publication_date") or catalog_entry.get("publication_date")
    cons_date = raw_entry.get("consolidation_date") or catalog_entry.get("consolidation_date")

    if doc_id == "OBL_DOC_1913":
        # Date de consolidation interne découverte en Phase 3A (page 1 du PDF)
        cons_date = "2021-03-18"
        currency = "consolidated_2021_03_18_unverified_later_amendments"
    elif doc_id == "LAB_LAW_65_99":
        cons_date = cons_date or "2011-10-26"
        currency = "consolidated_2011_10_26_unverified_later_amendments"
    elif doc_id == "CON_LAW_31_08":
        pub_date = pub_date or "2011-04-07"
        cons_date = None
        currency = "original_2011_04_07_unverified_later_amendments"
    else:
        currency = "published_decree_unverified_later_amendments"

    return pub_date, cons_date, currency


def _build_exclusion_reasons(raw_art: dict[str, Any]) -> list[str]:
    """Construit la liste exacte des motifs d'exclusion sans inventer d'anomalie OCR."""
    if raw_art.get("eligible_for_reliable_retrieval", False):
        return []

    reasons: list[str] = []
    if raw_art.get("extraction_method") == "tesseract_ocr_colab":
        reasons.append("ocr_unverified_source")
    if raw_art.get("verification_status") == "ocr_review_required":
        reasons.append("no_human_validation")
    if raw_art.get("human_review_required") and raw_art.get("ocr_quality_flags"):
        reasons.append("ocr_low_confidence_detected")
    if "human_visual_correction_applied" in (raw_art.get("quality_flags") or []):
        reasons.append("ocr_partial_header_number_only_verified")
    if "unresolved_collision_pair" in (raw_art.get("quality_flags") or []):
        reasons.append("unresolved_collision_pair")
    return sorted(set(reasons))


def _compute_input_hashes(project_root: Path, seg_manifest: dict[str, Any]) -> dict[str, str]:
    """Calcule les empreintes SHA-256 de toutes les entrées versionnées."""
    tracked_paths = [
        "configs/legal_sources.yaml",
        "configs/segmentation_corrections.yaml",
        "data/raw/metadata/raw_manifest.json",
        "data/interim/metadata/segmentation_manifest.json",
    ]
    for doc_entry in seg_manifest.get("documents", []):
        tracked_paths.append(doc_entry["articles_jsonl"])
        tracked_paths.append(doc_entry["unassigned_jsonl"])

    return {
        rel: compute_sha256(project_root / rel)
        for rel in sorted(set(tracked_paths))
        if (project_root / rel).is_file()
    }


def _write_parquet(records_dicts: list[dict[str, Any]], output_path: Path) -> None:
    """Écrit une liste de dictionnaires normalisés en Parquet avec schéma explicite."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records_dicts, schema=ARROW_ARTICLE_SCHEMA)
    pq.write_table(table, output_path, compression="snappy")


def build_legal_dataset(project_root: Path) -> dict[str, Any]:
    """Construit le dataset final JSONL + Parquet, les sous-corpus et les métadonnées."""
    catalog_path = project_root / "configs" / "legal_sources.yaml"
    corrections_path = project_root / "configs" / "segmentation_corrections.yaml"
    raw_manifest_path = project_root / "data" / "raw" / "metadata" / "raw_manifest.json"
    seg_manifest_path = project_root / "data" / "interim" / "metadata" / "segmentation_manifest.json"

    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    catalog_by_id = {d["document_id"]: d for d in catalog.get("documents", [])}

    corr_data = (
        yaml.safe_load(corrections_path.read_text(encoding="utf-8"))
        if corrections_path.is_file()
        else {}
    )
    corr_by_art_id = {
        c["expected_article_id"]: DocumentaryCorrectionRef(
            correction_id=c["correction_id"],
            correction_type=c["correction_type"],
            evidence_capture=c["evidence_capture"],
            validation_date=c["validation_date"],
            verification_scope=c["verification_scope"],
        )
        for c in (corr_data or {}).get("corrections", [])
        if "expected_article_id" in c
    }

    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    raw_by_id = {d["document_id"]: d for d in raw_manifest.get("documents", [])}

    seg_manifest = json.loads(seg_manifest_path.read_text(encoding="utf-8"))
    input_hashes = _compute_input_hashes(project_root, seg_manifest)

    processed_dir = project_root / "data" / "processed"
    meta_dir = processed_dir / "metadata"
    subsets_dir = processed_dir / "subsets"
    manifest_out_path = meta_dir / "dataset_manifest.json"

    # Contrôle d'idempotence complet (entrées + versions + intégrité des sorties)
    if manifest_out_path.is_file():
        prev = json.loads(manifest_out_path.read_text(encoding="utf-8"))
        if (
            prev.get("dataset_version") == DATASET_VERSION
            and prev.get("dataset_schema_version") == DATASET_SCHEMA_VERSION
            and prev.get("builder_pipeline_version") == BUILDER_PIPELINE_VERSION
            and prev.get("input_sha256") == input_hashes
            and all(
                (project_root / rel).is_file() and compute_sha256(project_root / rel) == sha
                for rel, sha in prev.get("output_sha256", {}).items()
            )
        ):
            return {**prev, "build_status": "skipped_idempotent"}

    all_records: list[dict[str, Any]] = []
    supplementary_records: list[dict[str, Any]] = []
    review_queue_records: list[dict[str, Any]] = []
    seen_article_ids: set[str] = set()

    for doc_entry in seg_manifest.get("documents", []):
        doc_id = doc_entry["document_id"]
        if "AR_REF" in doc_id:
            continue

        cat_entry = catalog_by_id.get(doc_id, {})
        raw_entry = raw_by_id.get(doc_id, {})
        doc_title = raw_entry.get("title") or cat_entry.get("title") or doc_id
        src_rel_path = raw_entry.get("relative_file_path") or cat_entry.get("relative_file_path", "")
        pub_date, cons_date, currency_status = _resolve_legal_currency_and_consolidation(
            doc_id, cat_entry, raw_entry
        )

        # Traitement séquentiel des articles segmentés
        art_path = project_root / doc_entry["articles_jsonl"]
        for line in art_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_art = json.loads(line)
            aid = raw_art["article_id"]
            if aid in seen_article_ids:
                raise ValueError(f"Identifiant d'article dupliqué : {aid}")
            seen_article_ids.add(aid)

            cleaned_txt = raw_art["cleaned_article_text"]
            excl_reasons = _build_exclusion_reasons(raw_art)
            corr_refs = [corr_by_art_id[aid]] if aid in corr_by_art_id else []

            validated = LegalArticleRecord(
                article_id=aid,
                document_id=doc_id,
                legal_reference=raw_art["legal_reference"],
                document_type=raw_art["document_type"],
                document_title=doc_title,
                legal_domain=raw_art["legal_domain"],
                country=raw_art.get("country", "Maroc"),
                language=raw_art.get("language", "fr"),
                corpus_scope=raw_art.get("corpus_scope", "initial_fr_corpus"),
                article_number=str(raw_art["article_number"]),
                article_number_raw=raw_art["article_number_raw"],
                article_title=raw_art.get("article_title"),
                book=raw_art.get("book"),
                part=raw_art.get("part"),
                title=raw_art.get("title"),
                chapter=raw_art.get("chapter"),
                section=raw_art.get("section"),
                subsection=raw_art.get("subsection"),
                raw_article_text=raw_art["raw_article_text"],
                cleaned_article_text=cleaned_txt,
                character_count=len(cleaned_txt),
                word_count=len(cleaned_txt.split()),
                source_url=raw_art["source_url"],
                source_sha256=raw_art["source_sha256"],
                source_relative_path=src_rel_path,
                page_start=int(raw_art["page_start"]),
                page_end=int(raw_art["page_end"]),
                source_page_ids=list(raw_art["source_page_ids"]),
                source_fragments=list(raw_art["source_fragments"]),
                publication_date=pub_date,
                consolidation_date=cons_date,
                version_status=raw_art["version_status"],
                extraction_method=raw_art["extraction_method"],
                segmentation_status=raw_art["segmentation_status"],
                verification_status=raw_art["verification_status"],
                human_review_required=bool(raw_art["human_review_required"]),
                ocr_quality_flags=list(raw_art.get("ocr_quality_flags") or []),
                quality_flags=list(raw_art.get("quality_flags") or []),
                eligible_for_reliable_retrieval=bool(raw_art["eligible_for_reliable_retrieval"]),
                retrieval_exclusion_reasons=excl_reasons,
                legal_currency_status=currency_status,
                segmentation_pipeline_version=raw_art["pipeline_version"],
                dataset_schema_version=DATASET_SCHEMA_VERSION,
                dataset_version=DATASET_VERSION,
                processed_at_utc=raw_art["processed_at_utc"],
                documentary_corrections=corr_refs,
            )
            rec_dict = validated.model_dump()
            all_records.append(rec_dict)

            if not validated.eligible_for_reliable_retrieval:
                review_queue_records.append(
                    {
                        "article_id": validated.article_id,
                        "document_id": validated.document_id,
                        "article_number": validated.article_number,
                        "page_start": validated.page_start,
                        "page_end": validated.page_end,
                        "verification_status": validated.verification_status,
                        "human_review_required": validated.human_review_required,
                        "ocr_quality_flags": validated.ocr_quality_flags,
                        "quality_flags": validated.quality_flags,
                        "retrieval_exclusion_reasons": validated.retrieval_exclusion_reasons,
                    }
                )

        # Passages supplémentaires non attribués
        unass_path = project_root / doc_entry["unassigned_jsonl"]
        for line in unass_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            seg = json.loads(line)
            supplementary_records.append(
                {
                    "supplementary_id": seg["unassigned_id"],
                    "document_id": doc_id,
                    "document_title": doc_title,
                    "legal_domain": raw_entry.get("legal_domain") or cat_entry.get("legal_domain"),
                    "segment_type": seg.get("segment_type", "unassigned"),
                    "page_start": seg.get("page_start") or seg.get("page_number"),
                    "page_end": seg.get("page_end") or seg.get("page_number"),
                    "source_sha256": raw_entry.get("sha256"),
                    "eligible_for_reliable_retrieval": False,
                    "text": seg.get("text", ""),
                }
            )

    # Ordre déterministe
    all_records.sort(key=lambda r: (r["legal_domain"], r["document_id"], r["page_start"], r["article_id"]))
    eligible_records = [r for r in all_records if r["eligible_for_reliable_retrieval"]]
    review_records = [r for r in all_records if not r["eligible_for_reliable_retrieval"]]

    # Écriture des sorties principales et sous-corpus
    processed_dir.mkdir(parents=True, exist_ok=True)
    subsets_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    main_jsonl_path = processed_dir / "legal_articles.jsonl"
    main_parquet_path = processed_dir / "legal_articles.parquet"
    eligible_parquet_path = subsets_dir / "retrieval_eligible.parquet"
    review_parquet_path = subsets_dir / "review_required.parquet"
    supp_jsonl_path = processed_dir / "legal_supplementary_text.jsonl"
    schema_json_path = meta_dir / "dataset_schema.json"
    review_queue_path = meta_dir / "dataset_review_queue.jsonl"

    with main_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_parquet(all_records, main_parquet_path)
    _write_parquet(eligible_records, eligible_parquet_path)
    _write_parquet(review_records, review_parquet_path)

    with supp_jsonl_path.open("w", encoding="utf-8") as fh:
        for seg in supplementary_records:
            fh.write(json.dumps(seg, ensure_ascii=False) + "\n")

    schema_json_path.write_text(
        json.dumps(LegalArticleRecord.model_json_schema(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with review_queue_path.open("w", encoding="utf-8") as fh:
        for item in review_queue_records:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    output_files = [
        "data/processed/legal_articles.jsonl",
        "data/processed/legal_articles.parquet",
        "data/processed/subsets/retrieval_eligible.parquet",
        "data/processed/subsets/review_required.parquet",
        "data/processed/legal_supplementary_text.jsonl",
        "data/processed/metadata/dataset_schema.json",
        "data/processed/metadata/dataset_review_queue.jsonl",
    ]
    output_hashes = {rel: compute_sha256(project_root / rel) for rel in output_files}
    output_sizes = {rel: (project_root / rel).stat().st_size for rel in output_files}

    excl_reason_counts = Counter(
        reason for r in review_records for reason in r["retrieval_exclusion_reasons"]
    )
    manifest_payload = {
        "dataset_version": DATASET_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "builder_pipeline_version": BUILDER_PIPELINE_VERSION,
        "segmentation_pipeline_version": seg_manifest.get("pipeline_version"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_documents": len({r["document_id"] for r in all_records}),
        "total_articles": len(all_records),
        "eligible_articles": len(eligible_records),
        "excluded_articles": len(review_records),
        "supplementary_segments": len(supplementary_records),
        "exclusion_reason_counts": dict(excl_reason_counts),
        "articles_by_domain": dict(Counter(r["legal_domain"] for r in all_records)),
        "articles_by_document": dict(Counter(r["document_id"] for r in all_records)),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "output_size_bytes": output_sizes,
        "known_limitations": [
            "Les 206 articles de CON_LAW_31_08 proviennent d'un OCR non validé humainement dans son intégralité.",
            "LAB_LAW_65_99 est consolidé au 2011-10-26 et OBL_DOC_1913 au 2021-03-18 ; d'éventuels amendements ultérieurs ne sont pas vérifiés.",
            "La référence arabe CON_LAW_31_08_AR_REF (consolidée au 2025-05-22) est strictement exclue du dataset français.",
        ],
        "build_status": "built",
    }
    manifest_out_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_payload
