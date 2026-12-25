"""Module de validation technique et d'intégrité des fichiers PDF (Phase 2B).

Vérifie la signature binaire, l'empreinte SHA-256, l'ouverture via PyMuPDF,
l'absence de chiffrement/corruption, les statistiques d'extractibilité
textuelle et la détection de doublons. Aucun OCR n'est exécuté ici.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf

# Seuil minimal de caractères non blancs pour considérer une page comme textuelle.
MIN_TEXT_CHARS_PER_PAGE = 25


@dataclass
class PdfValidationResult:
    """Résultat structuré du contrôle d'intégrité d'un fichier PDF."""

    file_path: str
    exists: bool
    file_size_bytes: int
    has_pdf_signature: bool
    is_encrypted: bool
    is_corrupted: bool
    sha256: str | None
    page_count: int
    text_page_count: int
    non_text_page_count: int
    extracted_character_count: int
    pdf_classification: str
    ocr_required: bool
    integrity_status: str
    validation_notes: str

    def to_dict(self) -> dict[str, Any]:
        """Convertit le résultat en dictionnaire sérialisable."""
        return asdict(self)


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier par lecture en streaming."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def has_pdf_magic_bytes(file_path: Path) -> bool:
    """Vérifie que le fichier commence par la signature binaire '%PDF-'."""
    try:
        with file_path.open("rb") as handle:
            header = handle.read(5)
        return header == b"%PDF-"
    except OSError:
        return False


def classify_pdf_extractability(
    page_count: int,
    text_page_count: int,
    extracted_character_count: int,
    is_corrupted: bool,
    is_encrypted: bool,
) -> tuple[str, bool]:
    """Classe un PDF selon son extractibilité textuelle sans lancer d'OCR.

    Heuristiques documentées :
    - 'uncertain' : fichier corrompu, chiffré ou sans page.
    - 'scanned'   : aucune page textuelle (0 page >= MIN_TEXT_CHARS_PER_PAGE)
                    ou moins de 10 % de pages textuelles avec < 50 caractères.
    - 'text_based': au moins 90 % des pages contiennent du texte extractible.
    - 'mixed'     : présence conjointe de pages textuelles et non textuelles.
    """
    if is_corrupted or is_encrypted or page_count <= 0:
        return "uncertain", True

    if text_page_count == 0 or (
        text_page_count / page_count <= 0.10 and extracted_character_count < 50
    ):
        return "scanned", True

    if text_page_count / page_count >= 0.90:
        return "text_based", False

    return "mixed", True


def validate_pdf_file(file_path: Path) -> PdfValidationResult:
    """Exécute l'ensemble des contrôles d'intégrité sur un fichier PDF."""
    rel_display = str(file_path)
    if not file_path.is_file():
        return PdfValidationResult(
            file_path=rel_display,
            exists=False,
            file_size_bytes=0,
            has_pdf_signature=False,
            is_encrypted=False,
            is_corrupted=True,
            sha256=None,
            page_count=0,
            text_page_count=0,
            non_text_page_count=0,
            extracted_character_count=0,
            pdf_classification="uncertain",
            ocr_required=True,
            integrity_status="missing_file",
            validation_notes="Fichier introuvable sur le disque.",
        )

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return PdfValidationResult(
            file_path=rel_display,
            exists=True,
            file_size_bytes=0,
            has_pdf_signature=False,
            is_encrypted=False,
            is_corrupted=True,
            sha256=None,
            page_count=0,
            text_page_count=0,
            non_text_page_count=0,
            extracted_character_count=0,
            pdf_classification="uncertain",
            ocr_required=True,
            integrity_status="empty_file",
            validation_notes="Fichier vide (0 octet).",
        )

    pdf_sig = has_pdf_magic_bytes(file_path)
    sha256_hex = compute_sha256(file_path)

    if not pdf_sig:
        return PdfValidationResult(
            file_path=rel_display,
            exists=True,
            file_size_bytes=size_bytes,
            has_pdf_signature=False,
            is_encrypted=False,
            is_corrupted=True,
            sha256=sha256_hex,
            page_count=0,
            text_page_count=0,
            non_text_page_count=0,
            extracted_character_count=0,
            pdf_classification="uncertain",
            ocr_required=True,
            integrity_status="invalid_signature",
            validation_notes="Signature binaire %PDF- absente.",
        )

    doc = None
    try:
        doc = pymupdf.open(file_path)
        is_encrypted = bool(doc.is_encrypted)
        page_count = len(doc)
        if page_count == 0:
            return PdfValidationResult(
                file_path=rel_display,
                exists=True,
                file_size_bytes=size_bytes,
                has_pdf_signature=True,
                is_encrypted=is_encrypted,
                is_corrupted=True,
                sha256=sha256_hex,
                page_count=0,
                text_page_count=0,
                non_text_page_count=0,
                extracted_character_count=0,
                pdf_classification="uncertain",
                ocr_required=True,
                integrity_status="empty_pdf",
                validation_notes="Le document PDF ne contient aucune page.",
            )

        text_pages = 0
        non_text_pages = 0
        total_chars = 0

        for page_idx in range(page_count):
            page = doc[page_idx]
            text = page.get_text("text").strip()
            char_len = len(text)
            total_chars += char_len
            if char_len >= MIN_TEXT_CHARS_PER_PAGE:
                text_pages += 1
            else:
                non_text_pages += 1

        classification, ocr_required = classify_pdf_extractability(
            page_count=page_count,
            text_page_count=text_pages,
            extracted_character_count=total_chars,
            is_corrupted=False,
            is_encrypted=is_encrypted,
        )

        if is_encrypted:
            status = "encrypted_pdf"
            notes = "PDF chiffré détecté."
        else:
            status = "valid"
            if classification == "scanned":
                notes = f"PDF valide mais scanné ({text_pages}/{page_count} pages textuelles) — OCR requis en Phase 3."
            elif classification == "mixed":
                notes = f"PDF valide mixte ({text_pages}/{page_count} pages textuelles) — vérification OCR recommandée."
            else:
                notes = f"PDF textuel valide ({text_pages}/{page_count} pages textuelles, {total_chars} caractères)."

        return PdfValidationResult(
            file_path=rel_display,
            exists=True,
            file_size_bytes=size_bytes,
            has_pdf_signature=True,
            is_encrypted=is_encrypted,
            is_corrupted=False,
            sha256=sha256_hex,
            page_count=page_count,
            text_page_count=text_pages,
            non_text_page_count=non_text_pages,
            extracted_character_count=total_chars,
            pdf_classification=classification,
            ocr_required=ocr_required,
            integrity_status=status,
            validation_notes=notes,
        )
    except Exception as exc:  # noqa: BLE001
        return PdfValidationResult(
            file_path=rel_display,
            exists=True,
            file_size_bytes=size_bytes,
            has_pdf_signature=pdf_sig,
            is_encrypted=False,
            is_corrupted=True,
            sha256=sha256_hex,
            page_count=0,
            text_page_count=0,
            non_text_page_count=0,
            extracted_character_count=0,
            pdf_classification="uncertain",
            ocr_required=True,
            integrity_status="corrupted_pdf",
            validation_notes=f"Erreur lors de l'ouverture PyMuPDF : {exc}",
        )
    finally:
        if doc is not None:
            doc.close()


def detect_binary_duplicates(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Détecte les doublons binaires exacts à partir des empreintes SHA-256."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        sha = rec.get("sha256")
        doc_id = rec.get("document_id")
        if sha and doc_id:
            by_hash[sha].append(doc_id)
    return {sha: ids for sha, ids in by_hash.items() if len(ids) > 1}


def detect_reference_duplicates(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Signale les doublons documentaires potentiels via la référence juridique normalisée."""
    by_ref: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        ref = rec.get("legal_reference")
        doc_id = rec.get("document_id")
        if isinstance(ref, str) and doc_id:
            norm_ref = " ".join(ref.lower().split())
            by_ref[norm_ref].append(doc_id)
    return {ref: ids for ref, ids in by_ref.items() if len(ids) > 1}
