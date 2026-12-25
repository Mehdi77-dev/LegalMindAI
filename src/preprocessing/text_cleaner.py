"""Module de nettoyage non destructif des textes juridiques (Phase 3C).

Applique des transformations déterministes, configurables et traçables :
- Normalisation Unicode NFC et ligatures typographiques.
- Suppression des caractères de contrôle non imprimables.
- Normalisation des espaces et retours à la ligne.
- Suppression prudente des en-têtes/numéros de page isolés répétitifs.
- Réassemblage des mots coupés en fin de ligne (sans altérer les tirets de lois).

Ne supprime jamais : accents, négations, montants, dates, pourcentages,
références législatives, numéros d'articles ou notes de bas de page.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ingestion.pdf_validator import compute_sha256

CLEANING_PIPELINE_VERSION = "1.0.0"

LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
    "\u202f": " ",
    "\u200b": "",
}

# Lignes purement répétitives (numéro de page isolé "- 4 -", ou en-tête courant BO)
STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*-\s*\d{1,4}\s*-\s*$")
MULTILINE_PAGE_NUM_RE = re.compile(r"(?m)^\s*-\s*\n\s*\d{1,4}\s*\n\s*-\s*$")
BO_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:BULLETIN\s+OFFICIEL(?:\s+\d+)?|N°\s*5932\s*[—–-]+\s*3\s+joumada\s+[I1]\s+1432\s*\(7-4-2011\)(?:\s+BULLETIN\s+OFFICIEL\s*\d*)?)\s*$",
    re.IGNORECASE,
)
HYPHEN_LINEBREAK_RE = re.compile(
    r"([a-zàâäéèêëîïôöùûüçœæ])-\s*\n\s*([a-zàâäéèêëîïôöùûüçœæ])"
)


def clean_page_text(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Nettoie le texte d'une page de manière non destructive et journalise les règles."""
    transformations: list[dict[str, Any]] = []
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Normalisation Unicode NFC
    nfc_text = unicodedata.normalize("NFC", text)
    if nfc_text != text:
        transformations.append(
            {"rule": "unicode_nfc", "count": 1, "justification": "Normalisation canonique NFC."}
        )
    text = nfc_text

    # 2. Ligatures et espaces insécables
    lig_count = 0
    for src, dst in LIGATURE_MAP.items():
        if src in text:
            c = text.count(src)
            lig_count += c
            text = text.replace(src, dst)
    if lig_count:
        transformations.append(
            {
                "rule": "ligatures_and_nbsp",
                "count": lig_count,
                "justification": "Remplacement des ligatures typographiques et espaces insécables.",
            }
        )

    # 3. Suppression des caractères de contrôle hors \n et \t
    ctrl_removed = 0
    cleaned_chars: list[str] = []
    for ch in text:
        if ord(ch) < 32 and ch not in ("\n", "\t"):
            ctrl_removed += 1
        else:
            cleaned_chars.append(ch)
    if ctrl_removed:
        text = "".join(cleaned_chars)
        transformations.append(
            {
                "rule": "remove_control_chars",
                "count": ctrl_removed,
                "justification": "Suppression des caractères de contrôle non imprimables.",
            }
        )

    # 4. Numéros de page isolés multi-lignes ("-\n2\n-")
    text, multi_pnum_count = MULTILINE_PAGE_NUM_RE.subn("", text)
    if multi_pnum_count:
        transformations.append(
            {
                "rule": "remove_multiline_page_number",
                "count": multi_pnum_count,
                "justification": "Suppression des numéros de page isolés sur 3 lignes ('- N -').",
            }
        )

    # 5. En-têtes répétitifs et numéros de page mono-ligne
    kept_lines: list[str] = []
    removed_headers = 0
    for line in text.split("\n"):
        if STANDALONE_PAGE_NUM_RE.match(line) or BO_RUNNING_HEADER_RE.match(line):
            removed_headers += 1
            continue
        # Normalisation des espaces horizontaux multiples tout en préservant le texte
        norm_line = re.sub(r"[ \t]{2,}", " ", line).strip()
        kept_lines.append(norm_line)

    if removed_headers:
        transformations.append(
            {
                "rule": "remove_running_headers_and_page_numbers",
                "count": removed_headers,
                "justification": "Suppression des en-têtes répétitifs BO et numéros de page isolés.",
            }
        )

    text = "\n".join(kept_lines)

    # 6. Réassemblage prudent des mots coupés en fin de ligne (lettre-\nlettre)
    text, hyphen_count = HYPHEN_LINEBREAK_RE.subn(r"\1\2", text)
    if hyphen_count:
        transformations.append(
            {
                "rule": "rejoin_hyphenated_words",
                "count": hyphen_count,
                "justification": "Réassemblage des mots coupés par césure en fin de ligne.",
            }
        )

    # 7. Réduction des lignes vides excessives (>= 3 -> 2)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text, transformations


def clean_document_pages(
    source_jsonl_path: Path,
    output_jsonl_path: Path,
) -> dict[str, Any]:
    """Nettoie séquentiellement les pages d'un document JSONL et écrit la sortie."""
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    pages_processed = 0
    raw_chars_total = 0
    cleaned_chars_total = 0
    rules_totals: dict[str, int] = {}
    doc_id = ""
    source_sha256 = ""

    with (
        source_jsonl_path.open("r", encoding="utf-8") as in_fh,
        output_jsonl_path.open("w", encoding="utf-8") as out_fh,
    ):
        for line in in_fh:
            rec = json.loads(line)
            if not doc_id:
                doc_id = rec.get("document_id", "")
                source_sha256 = rec.get("source_sha256", "")

            raw_text = rec.get("raw_text", "")
            cleaned_text, trans = clean_page_text(raw_text)

            raw_chars_total += len(raw_text.strip())
            cleaned_chars_total += len(cleaned_text)
            pages_processed += 1

            for t in trans:
                rules_totals[t["rule"]] = rules_totals.get(t["rule"], 0) + int(t["count"])

            out_rec = dict(rec)
            out_rec["cleaned_text"] = cleaned_text
            out_rec["cleaned_character_count"] = len(cleaned_text)
            out_rec["cleaned_word_count"] = len(cleaned_text.split())
            out_rec["cleaning_transformations"] = trans
            out_rec["cleaning_pipeline_version"] = CLEANING_PIPELINE_VERSION
            out_rec["cleaned_at_utc"] = datetime.now(timezone.utc).isoformat()
            out_fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    return {
        "document_id": doc_id,
        "source_sha256": source_sha256,
        "source_jsonl": source_jsonl_path.as_posix(),
        "output_jsonl": output_jsonl_path.as_posix(),
        "output_sha256": compute_sha256(output_jsonl_path),
        "pages_processed": pages_processed,
        "raw_character_count": raw_chars_total,
        "cleaned_character_count": cleaned_chars_total,
        "rules_applied": rules_totals,
        "pipeline_version": CLEANING_PIPELINE_VERSION,
        "cleaning_status": "cleaned",
    }


def run_cleaning_pipeline(project_root: Path) -> dict[str, Any]:
    """Exécute le nettoyage idempotent sur les 11 documents français."""
    extracted_root = project_root / "data" / "interim" / "extracted_pages"
    cleaned_root = project_root / "data" / "interim" / "cleaned_pages"
    manifest_path = project_root / "data" / "interim" / "metadata" / "cleaning_manifest.json"

    prev_entries: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        prev_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        prev_entries = {e["document_id"]: e for e in prev_payload.get("documents", [])}

    source_files = sorted(extracted_root.rglob("*.jsonl"))
    entries: list[dict[str, Any]] = []

    for src_path in source_files:
        rel_sub = src_path.relative_to(extracted_root)
        # Sécurité : ne jamais traiter de référence arabe
        if "AR_REF" in src_path.name:
            continue

        out_path = cleaned_root / rel_sub
        first_line = src_path.read_text(encoding="utf-8").splitlines()[0]
        first_rec = json.loads(first_line)
        doc_id = first_rec["document_id"]
        src_sha = first_rec.get("source_sha256", "")

        prev = prev_entries.get(doc_id)
        if (
            prev
            and prev.get("source_sha256") == src_sha
            and prev.get("pipeline_version") == CLEANING_PIPELINE_VERSION
            and out_path.is_file()
            and compute_sha256(out_path) == prev.get("output_sha256")
        ):
            reused = dict(prev)
            reused["cleaning_status"] = "skipped_idempotent"
            entries.append(reused)
            continue

        entry = clean_document_pages(src_path, out_path)
        entry["source_jsonl"] = src_path.relative_to(project_root).as_posix()
        entry["output_jsonl"] = out_path.relative_to(project_root).as_posix()
        entries.append(entry)

    payload = {
        "pipeline_version": CLEANING_PIPELINE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(entries),
        "total_pages": sum(e["pages_processed"] for e in entries),
        "documents": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
