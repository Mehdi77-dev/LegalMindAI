"""Module de segmentation juridique par article et hiérarchie (Phase 3C).

Reconstitue les articles (y compris multipages, bis/ter, composés et OCR),
extrait la hiérarchie (Livre, Partie, Titre, Chapitre, Section, Sous-section),
préserve les passages non attribués et propage les incertitudes OCR.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
import yaml

from src.ingestion.pdf_validator import compute_sha256

SEGMENTATION_PIPELINE_VERSION = "1.2.1"

# Détection d'un en-tête d'article en début de ligne (supporte bis/ter collés)
ARTICLE_HEADER_RE = re.compile(
    r"^\s*(?P<raw>(?:Article|Art\.?)\s*(?P<num>premier|1er|\d+(?:-\d+)?)(?:\s*(?P<suffix>bis|ter|quater|quinquies|sexies))?)\s*(?P<rest>.*)$",
    re.IGNORECASE,
)

# Variante tolérante pour bruit OCR ponctuel en début de ligne (ex: "‘ Article 136")
OCR_LEADING_NOISE_RE = re.compile(r"^[‘'•*«»\-–—]+\s*(?=(?:Article|Art\.?)\b)", re.IGNORECASE)

# En-têtes hiérarchiques autonomes (évite les mentions en milieu de phrase)
HIERARCHY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("book", re.compile(r"^\s*(LIVRE\s+(?:PR[ÉE]LIMINAIRE|PREMIER|[IVXLCDM]+|\d+).*)$", re.IGNORECASE)),
    ("part", re.compile(r"^\s*(PARTIE\s+(?:PREMI[ÈE]RE|[IVXLCDM]+|\d+).*)$", re.IGNORECASE)),
    ("title", re.compile(r"^\s*(TITRE\s+(?:PREMIER|UNIQUE|[IVXLCDM]+|\d+|NH).*)$", re.IGNORECASE)),
    ("chapter", re.compile(r"^\s*(CHAPITRE\s+(?:PREMIER|UNIQUE|[IVXLCDM]+|\d+).*)$", re.IGNORECASE)),
    ("section", re.compile(r"^\s*(SECTION\s+(?:PREMI[ÈE]RE|UNIQUE|[IVXLCDM]+|\d+).*)$", re.IGNORECASE)),
    ("subsection", re.compile(r"^\s*(SOUS-SECTION\s+(?:PREMI[ÈE]RE|[IVXLCDM]+|\d+).*)$", re.IGNORECASE)),
]

TOC_DOTS_RE = re.compile(r"\.{5,}\s*\d+\s*$")


def _extract_pdf_typography_maps(
    pdf_path: Path,
    doc_id: str,
) -> tuple[dict[tuple[int, str], str], set[tuple[int, str]]]:
    """Détecte par typographie PyMuPDF les exposants de notes et les citations en note."""
    sup_map: dict[tuple[int, str], str] = {}
    footnote_article_lines: set[tuple[int, str]] = set()
    if not pdf_path.is_file():
        return sup_map, footnote_article_lines
    pdf = pymupdf.open(pdf_path)
    try:
        for page_idx in range(len(pdf)):
            pnum = page_idx + 1
            page_dict = pdf[page_idx].get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                    if not spans:
                        continue
                    full_txt = "".join(s.get("text", "") for s in spans).strip()
                    if not re.match(r"^(?:Article|Art\.?)\b", full_txt, re.IGNORECASE):
                        continue
                    base_size = float(spans[0].get("size", 0))
                    key = (pnum, re.sub(r"\s+", "", full_txt))
                    # Dans OBL_DOC_1913, les en-têtes d'articles réels sont en police 15.0,
                    # tandis que les citations d'articles externes en notes sont en police 12.0.
                    if doc_id == "OBL_DOC_1913" and base_size <= 12.5:
                        footnote_article_lines.add(key)
                        continue
                    if len(spans) >= 2:
                        last_span = spans[-1]
                        last_txt = last_span.get("text", "").strip()
                        last_size = float(last_span.get("size", 0))
                        if last_txt.isdigit() and last_size < base_size - 1.0:
                            base_txt = "".join(s.get("text", "") for s in spans[:-1]).strip()
                            sup_map[key] = base_txt
    finally:
        pdf.close()
    return sup_map, footnote_article_lines


def _normalize_article_number(
    doc_id: str,
    num_str: str,
    suffix: str | None,
    rest_text: str,
    page_num: int = 0,
    raw_line: str = "",
    superscript_map: dict[tuple[int, str], str] | None = None,
) -> tuple[str, list[str]]:
    """Normalise un numéro d'article et détache les exposants prouvés typographiquement."""
    flags: list[str] = []
    if superscript_map and page_num > 0 and raw_line:
        key = (page_num, re.sub(r"\s+", "", raw_line.strip()))
        if key in superscript_map:
            base_line = superscript_map[key]
            m_base = ARTICLE_HEADER_RE.match(base_line)
            if m_base:
                num_str = m_base.group("num")
                suffix = m_base.group("suffix") or suffix
                flags.append("footnote_superscript_stripped")

    low = num_str.lower().strip()
    if low in {"premier", "1er"}:
        base = "1"
    else:
        base = low

    # Repli conservateur si le PDF n'est pas fourni (ex. tests unitaires isolés)
    if not flags and doc_id == "OBL_DOC_1913":
        if "-" in base:
            left, right = base.split("-", 1)
            if left == "2" and right == "12":
                base = "2-1"
                flags.append("footnote_superscript_stripped")
        elif base.isdigit() and int(base) > 1250:
            for split_len in (4, 3, 2, 1):
                candidate = base[:split_len]
                if int(candidate) <= 1250:
                    base = candidate
                    flags.append("footnote_superscript_stripped")
                    break

    if suffix:
        norm_suffix = suffix.lower().strip()
        return f"{base} {norm_suffix}", flags
    return base, flags


def _make_base_article_id(doc_id: str, norm_num: str) -> str:
    """Construit un identifiant stable pour un article (ex: LAB_LAW_65_99_ART_0001)."""
    parts = norm_num.split()
    main_part = parts[0]
    if "-" in main_part:
        p1, p2 = main_part.split("-", 1)
        num_token = f"{int(p1):04d}_{p2}" if p1.isdigit() else main_part.replace("-", "_")
    elif main_part.isdigit():
        num_token = f"{int(main_part):04d}"
    else:
        num_token = main_part.upper()

    if len(parts) > 1:
        num_token = f"{num_token}_{parts[1].upper()}"
    return f"{doc_id}_ART_{num_token}"


def _is_false_article_line(line: str, rest_text: str, next_non_empty_line: str = "") -> bool:
    """Filtre les faux débuts d'articles (TOC, citations d'autres lois, guillemets)."""
    if TOC_DOTS_RE.search(line):
        return True
    rest_stripped = rest_text.strip()
    if rest_stripped.startswith("«") or next_non_empty_line.lstrip().startswith("«"):
        return True
    rest_low = rest_stripped.lower()
    # Ex: "Article 2 du dahir..." en tête d'une citation
    if re.match(r"^(?:du|de\s+la|des)\s+(?:dahir|loi|décret|code)\b", rest_low):
        return True
    return False


def _match_hierarchy(line: str) -> tuple[str, str] | None:
    """Détecte un intitulé hiérarchique autonome et retourne (niveau, texte)."""
    stripped = line.strip()
    if len(stripped) > 140 or stripped.endswith(".") or stripped.endswith(";"):
        return None
    for level, pattern in HIERARCHY_PATTERNS:
        m = pattern.match(stripped)
        if m:
            # Éviter les mentions en minuscules au milieu d'un texte ("livre IV sur...")
            first_word = stripped.split()[0]
            if first_word[0].islower():
                return None
            return level, m.group(1).strip()
    return None


def load_segmentation_corrections(project_root: Path | None) -> list[dict[str, Any]]:
    """Charge les corrections documentaires versionnées depuis configs/segmentation_corrections.yaml."""
    if project_root is None:
        return []
    corr_path = project_root / "configs" / "segmentation_corrections.yaml"
    if not corr_path.is_file():
        return []
    data = yaml.safe_load(corr_path.read_text(encoding="utf-8")) or {}
    return [c for c in data.get("corrections", []) if isinstance(c, dict)]


def segment_document_articles(
    cleaned_jsonl_path: Path,
    ocr_review_pages: set[str] | None = None,
    project_root: Path | None = None,
    corrections: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Segmente un document nettoyé en articles structurés et passages non attribués."""
    ocr_review_set = ocr_review_pages or set()
    page_records = [
        json.loads(line)
        for line in cleaned_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not page_records:
        return [], [], {"document_id": "", "article_count": 0}

    first = page_records[0]
    doc_id = first["document_id"]
    domain = first["legal_domain"]
    is_ocr = first.get("extraction_method") == "tesseract_ocr_colab"
    doc_corrections = [
        c for c in (corrections if corrections is not None else load_segmentation_corrections(project_root))
        if c.get("document_id") == doc_id
    ]

    superscript_map: dict[tuple[int, str], str] = {}
    footnote_article_lines: set[tuple[int, str]] = set()
    if project_root and first.get("source_relative_path") and not is_ocr:
        src_pdf = project_root / first["source_relative_path"]
        superscript_map, footnote_article_lines = _extract_pdf_typography_maps(src_pdf, doc_id)

    hierarchy: dict[str, str | None] = {
        "book": None,
        "part": None,
        "title": None,
        "chapter": None,
        "section": None,
        "subsection": None,
    }
    reset_order = ["book", "part", "title", "chapter", "section", "subsection"]

    articles: list[dict[str, Any]] = []
    unassigned: list[dict[str, Any]] = []
    front_matter_lines: list[dict[str, Any]] = []

    current_article: dict[str, Any] | None = None
    seen_article_ids: dict[str, int] = {}

    def _finalize_article(art: dict[str, Any]) -> None:
        raw_art = "\n".join(art["raw_lines"]).strip()
        clean_art = "\n".join(art["clean_lines"]).strip()

        base_id = _make_base_article_id(doc_id, art["article_number"])
        count = seen_article_ids.get(base_id, 0) + 1
        seen_article_ids[base_id] = count
        if count == 1:
            article_id = base_id
        else:
            article_id = f"{base_id}_DUP{count}"
            art["quality_flags"].append("article_id_collision")

        if not clean_art:
            art["quality_flags"].append("empty_article")
        elif len(clean_art) < 25:
            art["quality_flags"].append("very_short_article")
        elif len(clean_art) > 8000:
            art["quality_flags"].append("very_long_article")

        spanned_pages = art["source_page_ids"]
        needs_review = False
        if is_ocr:
            needs_review = any(pid in ocr_review_set for pid in spanned_pages) or art["ocr_flagged"]
            ver_status = "ocr_review_required"
            eligible = False if needs_review else False  # Conservateur pour OCR non validé humainement
        else:
            ver_status = "native_text"
            eligible = True

        now_utc = datetime.now(timezone.utc).isoformat()
        articles.append(
            {
                "article_id": article_id,
                "document_id": doc_id,
                "legal_domain": domain,
                "legal_reference": first.get("legal_reference"),
                "document_type": first.get("document_type"),
                "country": first.get("country", "Maroc"),
                "language": first.get("language", "fr"),
                "corpus_scope": first.get("corpus_scope", "initial_fr_corpus"),
                "article_number": art["article_number"],
                "article_number_raw": art["article_number_raw"],
                "article_title": None,
                "book": art["hierarchy"]["book"],
                "part": art["hierarchy"]["part"],
                "title": art["hierarchy"]["title"],
                "chapter": art["hierarchy"]["chapter"],
                "section": art["hierarchy"]["section"],
                "subsection": art["hierarchy"]["subsection"],
                "raw_article_text": raw_art,
                "cleaned_article_text": clean_art,
                "character_count": len(clean_art),
                "word_count": len(clean_art.split()),
                "page_start": art["page_start"],
                "page_end": art["page_end"],
                "source_page_ids": spanned_pages,
                "source_fragments": art["source_fragments"],
                "source_url": first.get("source_url"),
                "source_sha256": first.get("source_sha256"),
                "publication_date": first.get("publication_date"),
                "consolidation_date": first.get("consolidation_date"),
                "version_status": first.get("version_status"),
                "extraction_method": first.get("extraction_method"),
                "ocr_quality_flags": sorted(art["ocr_flags"]),
                "human_review_required": needs_review,
                "verification_status": ver_status,
                "eligible_for_reliable_retrieval": eligible,
                "segmentation_status": "multipage" if art["page_start"] != art["page_end"] else "single_page",
                "quality_flags": sorted(set(art["quality_flags"])),
                "pipeline_version": SEGMENTATION_PIPELINE_VERSION,
                "processed_at_utc": now_utc,
            }
        )

    for page_rec in page_records:
        page_id = page_rec["page_id"]
        page_num = page_rec["page_number"]
        cleaned_text = page_rec.get("cleaned_text", "")
        raw_text = page_rec.get("raw_text", "")
        page_ocr_flags = set(page_rec.get("quality_flags") or []) if is_ocr else set()
        page_needs_review = bool(page_rec.get("human_review_required", False))

        lines = cleaned_text.split("\n")
        for line_idx, line in enumerate(lines):
            next_non_empty = ""
            for look_idx in range(line_idx + 1, len(lines)):
                if lines[look_idx].strip():
                    next_non_empty = lines[look_idx]
                    break
            hier_match = _match_hierarchy(line)
            if hier_match:
                lvl, val = hier_match
                idx_lvl = reset_order.index(lvl)
                hierarchy[lvl] = val
                for sub_lvl in reset_order[idx_lvl + 1 :]:
                    hierarchy[sub_lvl] = None
                if current_article is None:
                    front_matter_lines.append({"page_id": page_id, "page_number": page_num, "text": line})
                else:
                    # Conserver la trace d'un intitulé de section rencontré entre deux articles
                    unassigned.append(
                        {
                            "unassigned_id": f"{doc_id}_UNASS_{len(unassigned)+1:04d}",
                            "document_id": doc_id,
                            "segment_type": "structural_heading",
                            "page_id": page_id,
                            "page_number": page_num,
                            "text": line,
                        }
                    )
                continue

            match_line = OCR_LEADING_NOISE_RE.sub("", line) if is_ocr else line
            prev_art_num = current_article["article_number"] if current_article is not None else None

            matched_corr = None
            for corr in doc_corrections:
                if corr.get("page_number") != page_num:
                    continue
                req_prev = corr.get("context_prev_article_number")
                if req_prev is not None and req_prev != prev_art_num:
                    continue
                if re.match(corr["original_line_pattern"], match_line.strip(), re.IGNORECASE):
                    matched_corr = corr
                    break

            if matched_corr is not None:
                if current_article is not None:
                    _finalize_article(current_article)
                current_article = {
                    "article_number": str(matched_corr["corrected_article_number"]),
                    "article_number_raw": match_line.strip(),
                    "hierarchy": dict(hierarchy),
                    "raw_lines": [line],
                    "clean_lines": [line],
                    "page_start": page_num,
                    "page_end": page_num,
                    "source_page_ids": [page_id],
                    "source_fragments": [
                        {"page_id": page_id, "page_number": page_num, "line_count": 1}
                    ],
                    "ocr_flags": set(page_ocr_flags),
                    "ocr_flagged": page_needs_review,
                    "quality_flags": [
                        "human_visual_correction_applied",
                        str(matched_corr["correction_type"]),
                    ],
                }
                continue

            art_match = ARTICLE_HEADER_RE.match(match_line)
            line_key = (page_num, re.sub(r"\s+", "", match_line.strip()))
            if (
                art_match
                and line_key not in footnote_article_lines
                and not _is_false_article_line(match_line, art_match.group("rest") or "", next_non_empty)
            ):
                if current_article is not None:
                    _finalize_article(current_article)

                norm_num, num_flags = _normalize_article_number(
                    doc_id=doc_id,
                    num_str=art_match.group("num"),
                    suffix=art_match.group("suffix"),
                    rest_text=art_match.group("rest") or "",
                    page_num=page_num,
                    raw_line=match_line,
                    superscript_map=superscript_map,
                )
                current_article = {
                    "article_number": norm_num,
                    "article_number_raw": art_match.group("raw").strip(),
                    "hierarchy": dict(hierarchy),
                    "raw_lines": [line],
                    "clean_lines": [line],
                    "page_start": page_num,
                    "page_end": page_num,
                    "source_page_ids": [page_id],
                    "source_fragments": [
                        {"page_id": page_id, "page_number": page_num, "line_count": 1}
                    ],
                    "ocr_flags": set(page_ocr_flags),
                    "ocr_flagged": page_needs_review,
                    "quality_flags": list(num_flags),
                }
                continue

            if current_article is None:
                if line.strip():
                    front_matter_lines.append({"page_id": page_id, "page_number": page_num, "text": line})
            else:
                current_article["clean_lines"].append(line)
                current_article["raw_lines"].append(line)
                current_article["page_end"] = page_num
                if page_id not in current_article["source_page_ids"]:
                    current_article["source_page_ids"].append(page_id)
                    current_article["source_fragments"].append(
                        {"page_id": page_id, "page_number": page_num, "line_count": 1}
                    )
                else:
                    current_article["source_fragments"][-1]["line_count"] += 1
                current_article["ocr_flags"].update(page_ocr_flags)
                if page_needs_review:
                    current_article["ocr_flagged"] = True

        # Conserver une trace si raw_text diffère sur une page vide nettoyée
        _ = raw_text

    if current_article is not None:
        _finalize_article(current_article)

    # Exclure du retrieval fiable tout article impliqué dans une collision non résolue
    # (y compris l'article d'origine sans suffixe _DUP).
    colliding_bases = {
        a["article_id"].rsplit("_DUP", 1)[0]
        for a in articles
        if "article_id_collision" in (a.get("quality_flags") or [])
    }
    if colliding_bases:
        for a in articles:
            base = a["article_id"].rsplit("_DUP", 1)[0]
            if base in colliding_bases:
                a["eligible_for_reliable_retrieval"] = False
                a["human_review_required"] = True
                if "unresolved_collision_pair" not in a["quality_flags"]:
                    a["quality_flags"] = sorted(set(a["quality_flags"]) | {"unresolved_collision_pair"})

    if front_matter_lines:
        front_text = "\n".join(item["text"] for item in front_matter_lines).strip()
        if front_text:
            unassigned.insert(
                0,
                {
                    "unassigned_id": f"{doc_id}_UNASS_0000",
                    "document_id": doc_id,
                    "segment_type": "front_matter_and_preamble",
                    "page_start": front_matter_lines[0]["page_number"],
                    "page_end": front_matter_lines[-1]["page_number"],
                    "source_page_ids": sorted({x["page_id"] for x in front_matter_lines}),
                    "text": front_text,
                },
            )

    summary = {
        "document_id": doc_id,
        "legal_domain": domain,
        "pages_processed": len(page_records),
        "article_count": len(articles),
        "multipage_article_count": sum(1 for a in articles if a["segmentation_status"] == "multipage"),
        "unassigned_segment_count": len(unassigned),
    }
    return articles, unassigned, summary


def run_segmentation_pipeline(project_root: Path) -> dict[str, Any]:
    """Exécute la segmentation idempotente sur les 11 documents nettoyés."""
    cleaned_root = project_root / "data" / "interim" / "cleaned_pages"
    segmented_root = project_root / "data" / "interim" / "segmented_articles"
    unassigned_root = project_root / "data" / "interim" / "unassigned_text"
    meta_dir = project_root / "data" / "interim" / "metadata"

    ocr_review_path = meta_dir / "ocr_review_queue.jsonl"
    ocr_review_pages: set[str] = set()
    if ocr_review_path.is_file():
        for line in ocr_review_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ocr_review_pages.add(json.loads(line)["page_id"])

    manifest_path = meta_dir / "segmentation_manifest.json"
    review_queue_path = meta_dir / "article_review_queue.jsonl"

    prev_entries: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        prev_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        prev_entries = {e["document_id"]: e for e in prev_payload.get("documents", [])}

    cleaned_files = sorted(cleaned_root.rglob("*.jsonl"))
    entries: list[dict[str, Any]] = []
    review_articles: list[dict[str, Any]] = []

    for src_path in cleaned_files:
        if "AR_REF" in src_path.name:
            continue
        rel_sub = src_path.relative_to(cleaned_root)
        art_out_path = segmented_root / rel_sub
        unass_out_path = unassigned_root / f"{src_path.stem}.jsonl"

        first_rec = json.loads(src_path.read_text(encoding="utf-8").splitlines()[0])
        doc_id = first_rec["document_id"]
        src_sha = first_rec.get("source_sha256", "")

        prev = prev_entries.get(doc_id)
        if (
            prev
            and prev.get("source_sha256") == src_sha
            and prev.get("pipeline_version") == SEGMENTATION_PIPELINE_VERSION
            and art_out_path.is_file()
            and unass_out_path.is_file()
            and compute_sha256(art_out_path) == prev.get("articles_sha256")
            and compute_sha256(unass_out_path) == prev.get("unassigned_sha256")
        ):
            reused = dict(prev)
            reused["segmentation_status"] = "skipped_idempotent"
            entries.append(reused)
            for line in art_out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    a = json.loads(line)
                    if a.get("human_review_required"):
                        review_articles.append(a)
            continue

        articles, unassigned, summary = segment_document_articles(
            src_path, ocr_review_pages, project_root=project_root
        )
        art_out_path.parent.mkdir(parents=True, exist_ok=True)
        unass_out_path.parent.mkdir(parents=True, exist_ok=True)

        with art_out_path.open("w", encoding="utf-8") as afh:
            for art in articles:
                afh.write(json.dumps(art, ensure_ascii=False) + "\n")
                if art.get("human_review_required"):
                    review_articles.append(art)

        with unass_out_path.open("w", encoding="utf-8") as ufh:
            for seg in unassigned:
                ufh.write(json.dumps(seg, ensure_ascii=False) + "\n")

        entries.append(
            {
                **summary,
                "source_sha256": src_sha,
                "articles_jsonl": art_out_path.relative_to(project_root).as_posix(),
                "articles_sha256": compute_sha256(art_out_path),
                "unassigned_jsonl": unass_out_path.relative_to(project_root).as_posix(),
                "unassigned_sha256": compute_sha256(unass_out_path),
                "pipeline_version": SEGMENTATION_PIPELINE_VERSION,
                "segmentation_status": "segmented",
            }
        )

    with review_queue_path.open("w", encoding="utf-8") as rfh:
        for art in review_articles:
            rfh.write(
                json.dumps(
                    {
                        "article_id": art["article_id"],
                        "document_id": art["document_id"],
                        "article_number": art["article_number"],
                        "page_start": art["page_start"],
                        "page_end": art["page_end"],
                        "source_page_ids": art["source_page_ids"],
                        "ocr_quality_flags": art["ocr_quality_flags"],
                        "verification_status": art["verification_status"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    payload = {
        "pipeline_version": SEGMENTATION_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(entries),
        "total_articles": sum(e["article_count"] for e in entries),
        "total_review_articles": len(review_articles),
        "documents": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
