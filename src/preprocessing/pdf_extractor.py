"""Extracteur structuré page par page pour les PDF textuels (Phase 3A).

Traite séquentiellement un document à la fois et une page à la fois via PyMuPDF,
sans charger simultanément l'ensemble du corpus en mémoire. Produit les sorties
JSONL (pages et layout) et TXT avec séparateurs explicites, ainsi que le
manifeste d'extraction idempotent.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf

from src.ingestion.pdf_validator import compute_sha256

EXTRACTION_PIPELINE_VERSION = "1.0.0"
SHORT_PAGE_CHAR_THRESHOLD = 40


def select_textual_french_documents(
    manifest_documents: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Sélectionne uniquement les PDF français classifiés 'text_based'.

    Retourne (documents_retenus, documents_exclus_avec_raison).
    """
    selected: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []

    for doc in manifest_documents:
        doc_id = doc["document_id"]
        if doc.get("corpus_scope") != "initial_fr_corpus":
            excluded.append(
                {
                    "document_id": doc_id,
                    "reason": f"Hors corpus français initial (corpus_scope={doc.get('corpus_scope')}).",
                }
            )
            continue
        if doc.get("pdf_classification") != "text_based":
            excluded.append(
                {
                    "document_id": doc_id,
                    "reason": f"Non textuel (pdf_classification={doc.get('pdf_classification')}, réservé à Phase 3B OCR).",
                }
            )
            continue
        if doc.get("integrity_status") != "valid":
            excluded.append(
                {
                    "document_id": doc_id,
                    "reason": f"Intégrité invalide ({doc.get('integrity_status')}).",
                }
            )
            continue
        selected.append(doc)

    return selected, excluded


def _extract_text_blocks_and_typography(page_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Extrait uniquement les blocs textuels (type=0) et leur typographie."""
    extracted_blocks: list[dict[str, Any]] = []
    block_idx = 0
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            # Ne jamais stocker les blocs d'images binaires (type=1)
            continue

        fonts: set[str] = set()
        sizes: set[float] = set()
        has_bold = False
        has_italic = False
        line_texts: list[str] = []

        lines = block.get("lines", [])
        for line in lines:
            span_texts: list[str] = []
            for span in line.get("spans", []):
                span_texts.append(span.get("text", ""))
                font_name = span.get("font")
                if font_name:
                    fonts.add(str(font_name))
                size = span.get("size")
                if isinstance(size, (int, float)):
                    sizes.add(round(float(size), 2))
                flags = int(span.get("flags", 0))
                if flags & 16:
                    has_bold = True
                if flags & 2:
                    has_italic = True
            line_texts.append("".join(span_texts))

        extracted_blocks.append(
            {
                "block_index": block_idx,
                "bbox": [round(float(v), 2) for v in block.get("bbox", [0, 0, 0, 0])],
                "text": "\n".join(line_texts),
                "lines_count": len(lines),
                "fonts": sorted(fonts),
                "font_sizes": sorted(sizes),
                "is_bold_present": has_bold,
                "is_italic_present": has_italic,
            }
        )
        block_idx += 1

    return extracted_blocks


def _compute_quality_flags(raw_text: str, reading_order_text: str) -> list[str]:
    """Détecte des indicateurs exploratoires sans modifier le texte source."""
    flags: list[str] = []
    stripped = raw_text.strip()
    if not stripped:
        flags.append("empty_page")
    elif len(stripped) < SHORT_PAGE_CHAR_THRESHOLD:
        flags.append("short_page")

    if "\ufffd" in raw_text:
        flags.append("unicode_replacement_char")

    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in raw_text):
        flags.append("unusual_control_chars")

    if stripped != reading_order_text.strip():
        flags.append("reading_order_differs")

    return flags


def extract_single_document(
    doc_meta: dict[str, Any],
    project_root: Path,
    catalog_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extrait un PDF page par page et écrit progressivement les 3 fichiers intermédiaires."""
    doc_id = doc_meta["document_id"]
    domain = doc_meta["legal_domain"]
    rel_source_path = doc_meta["relative_file_path"]
    source_path = project_root / rel_source_path

    if not source_path.is_file():
        raise FileNotFoundError(f"PDF source introuvable : {source_path}")

    catalog_entry = (catalog_by_id or {}).get(doc_id, {})
    country = catalog_entry.get("country", "Maroc")

    pages_out_path = project_root / "data" / "interim" / "extracted_pages" / domain / f"{doc_id}.jsonl"
    txt_out_path = project_root / "data" / "interim" / "raw_text" / domain / f"{doc_id}.txt"
    layout_out_path = project_root / "data" / "interim" / "layout" / domain / f"{doc_id}.jsonl"

    for out_file in (pages_out_path, txt_out_path, layout_out_path):
        out_file.parent.mkdir(parents=True, exist_ok=True)

    pages_processed = 0
    pages_succeeded = 0
    pages_empty = 0
    pages_error = 0
    total_chars = 0

    pdf_doc = pymupdf.open(source_path)
    try:
        with (
            pages_out_path.open("w", encoding="utf-8") as pages_fh,
            txt_out_path.open("w", encoding="utf-8") as txt_fh,
            layout_out_path.open("w", encoding="utf-8") as layout_fh,
        ):
            for page_index in range(len(pdf_doc)):
                page_number = page_index + 1
                page_id = f"{doc_id}_PAGE_{page_number:04d}"
                now_utc = datetime.now(timezone.utc).isoformat()
                pages_processed += 1

                try:
                    page = pdf_doc[page_index]
                    rect = page.rect
                    raw_text = page.get_text("text", sort=False)
                    reading_order_text = page.get_text("text", sort=True)
                    page_dict = page.get_text("dict")
                    text_blocks = _extract_text_blocks_and_typography(page_dict)

                    char_count = len(raw_text.strip())
                    word_count = len(raw_text.split())
                    flags = _compute_quality_flags(raw_text, reading_order_text)

                    if char_count == 0:
                        extraction_status = "empty"
                        pages_empty += 1
                    else:
                        extraction_status = "ok"
                        pages_succeeded += 1

                    total_chars += char_count

                    page_record = {
                        "page_id": page_id,
                        "document_id": doc_id,
                        "legal_domain": domain,
                        "legal_reference": doc_meta.get("legal_reference"),
                        "document_type": doc_meta.get("document_type"),
                        "language": doc_meta.get("language"),
                        "country": country,
                        "corpus_scope": doc_meta.get("corpus_scope"),
                        "source_url": doc_meta.get("final_download_url")
                        or doc_meta.get("requested_download_url"),
                        "source_sha256": doc_meta.get("sha256"),
                        "source_relative_path": rel_source_path,
                        "consolidation_date": doc_meta.get("consolidation_date"),
                        "version_status": doc_meta.get("version_status"),
                        "page_number": page_number,
                        "page_index": page_index,
                        "page_width": round(float(rect.width), 2),
                        "page_height": round(float(rect.height), 2),
                        "raw_text": raw_text,
                        "reading_order_text": reading_order_text,
                        "character_count": char_count,
                        "word_count": word_count,
                        "text_block_count": len(text_blocks),
                        "extraction_method": "pymupdf_text_dict",
                        "extraction_status": extraction_status,
                        "quality_flags": flags,
                        "extracted_at_utc": now_utc,
                    }

                    layout_record = {
                        "page_id": page_id,
                        "document_id": doc_id,
                        "page_number": page_number,
                        "page_index": page_index,
                        "page_width": round(float(rect.width), 2),
                        "page_height": round(float(rect.height), 2),
                        "blocks": text_blocks,
                    }

                    pages_fh.write(json.dumps(page_record, ensure_ascii=False) + "\n")
                    layout_fh.write(json.dumps(layout_record, ensure_ascii=False) + "\n")

                    separator = (
                        f"<<<LEGALMIND_PAGE_BREAK page_id={page_id} "
                        f"page_number={page_number}>>>\n"
                    )
                    txt_fh.write(separator)
                    txt_fh.write(raw_text)
                    if not raw_text.endswith("\n"):
                        txt_fh.write("\n")
                except Exception as exc:  # noqa: BLE001
                    pages_error += 1
                    err_record = {
                        "page_id": page_id,
                        "document_id": doc_id,
                        "legal_domain": domain,
                        "page_number": page_number,
                        "page_index": page_index,
                        "extraction_status": "error",
                        "quality_flags": [f"extraction_error:{type(exc).__name__}"],
                        "extracted_at_utc": now_utc,
                    }
                    pages_fh.write(json.dumps(err_record, ensure_ascii=False) + "\n")
    finally:
        pdf_doc.close()

    output_files = {
        "extracted_pages_jsonl": {
            "relative_path": pages_out_path.relative_to(project_root).as_posix(),
            "sha256": compute_sha256(pages_out_path),
            "size_bytes": pages_out_path.stat().st_size,
        },
        "raw_text_txt": {
            "relative_path": txt_out_path.relative_to(project_root).as_posix(),
            "sha256": compute_sha256(txt_out_path),
            "size_bytes": txt_out_path.stat().st_size,
        },
        "layout_jsonl": {
            "relative_path": layout_out_path.relative_to(project_root).as_posix(),
            "sha256": compute_sha256(layout_out_path),
            "size_bytes": layout_out_path.stat().st_size,
        },
    }

    return {
        "document_id": doc_id,
        "source_sha256": doc_meta.get("sha256"),
        "pymupdf_version": pymupdf.__version__,
        "pipeline_version": EXTRACTION_PIPELINE_VERSION,
        "pages_processed": pages_processed,
        "pages_succeeded": pages_succeeded,
        "pages_empty": pages_empty,
        "pages_error": pages_error,
        "character_count": total_chars,
        "output_files": output_files,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_status": "extracted" if pages_error == 0 else "extracted_with_errors",
    }


def _is_entry_idempotent(
    prev_entry: dict[str, Any] | None,
    doc_meta: dict[str, Any],
    project_root: Path,
) -> bool:
    """Vérifie si l'extraction précédente est toujours valide et inchangée."""
    if not prev_entry:
        return False
    if prev_entry.get("source_sha256") != doc_meta.get("sha256"):
        return False
    if prev_entry.get("pipeline_version") != EXTRACTION_PIPELINE_VERSION:
        return False
    if prev_entry.get("extraction_status") not in {"extracted", "skipped_idempotent"}:
        return False

    output_files = prev_entry.get("output_files", {})
    if len(output_files) != 3:
        return False
    for info in output_files.values():
        out_path = project_root / info["relative_path"]
        if not out_path.is_file():
            return False
        if compute_sha256(out_path) != info.get("sha256"):
            return False
    return True


def run_extraction_pipeline(
    project_root: Path,
    raw_manifest_path: Path,
    catalog_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exécute l'extraction séquentielle idempotente et écrit extraction_manifest.json."""
    with raw_manifest_path.open("r", encoding="utf-8") as handle:
        raw_manifest = json.load(handle)

    selected_docs, excluded_docs = select_textual_french_documents(
        raw_manifest.get("documents", [])
    )

    extraction_manifest_path = (
        project_root / "data" / "interim" / "metadata" / "extraction_manifest.json"
    )
    previous_entries: dict[str, dict[str, Any]] = {}
    if extraction_manifest_path.is_file():
        with extraction_manifest_path.open("r", encoding="utf-8") as handle:
            prev_payload = json.load(handle)
        previous_entries = {
            e["document_id"]: e
            for e in prev_payload.get("documents", [])
            if "document_id" in e
        }

    manifest_entries: list[dict[str, Any]] = []
    for doc_meta in selected_docs:
        doc_id = doc_meta["document_id"]
        prev_entry = previous_entries.get(doc_id)
        if _is_entry_idempotent(prev_entry, doc_meta, project_root):
            reused = dict(prev_entry)
            reused["extraction_status"] = "skipped_idempotent"
            manifest_entries.append(reused)
            continue

        entry = extract_single_document(
            doc_meta=doc_meta,
            project_root=project_root,
            catalog_by_id=catalog_by_id,
        )
        manifest_entries.append(entry)

    payload = {
        "pipeline_version": EXTRACTION_PIPELINE_VERSION,
        "pymupdf_version": pymupdf.__version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_documents_extracted": len(manifest_entries),
        "excluded_documents": excluded_docs,
        "documents": manifest_entries,
    }

    extraction_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with extraction_manifest_path.open("w", encoding="utf-8") as out_fh:
        json.dump(payload, out_fh, ensure_ascii=False, indent=2)

    return payload
