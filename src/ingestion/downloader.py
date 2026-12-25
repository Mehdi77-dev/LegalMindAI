"""Pipeline de téléchargement sécurisé et idempotent du corpus juridique (Phase 2B).

Télécharge séquentiellement les PDFs autorisés depuis configs/legal_sources.yaml,
vérifie leur signature, calcule le SHA-256 en streaming via fichier .part,
valide l'intégrité PyMuPDF et génère les manifestes JSON/CSV.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml

from src.ingestion.pdf_validator import PdfValidationResult, compute_sha256, validate_pdf_file

DEFAULT_TIMEOUT = (15, 60)
MAX_RETRIES = 3
DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 Mio
USER_AGENT = "LegalMindAI-Ingestion/0.2 (Academic Project EMSI Marrakech)"

MANIFEST_FIELDS = [
    "document_id",
    "title",
    "legal_reference",
    "legal_domain",
    "document_type",
    "language",
    "corpus_scope",
    "source_page_url",
    "requested_download_url",
    "final_download_url",
    "issuing_authority",
    "promulgation_date",
    "publication_date",
    "consolidation_date",
    "official_bulletin_reference",
    "version_status",
    "reuse_status",
    "downloaded_at_utc",
    "relative_file_path",
    "file_size_bytes",
    "sha256",
    "page_count",
    "text_page_count",
    "non_text_page_count",
    "extracted_character_count",
    "pdf_classification",
    "ocr_required",
    "download_status",
    "integrity_status",
    "validation_notes",
]


class DownloadValidationError(RuntimeError):
    """Erreur levée lorsqu'un flux téléchargé ne correspond pas à un PDF valide."""


def load_legal_sources(catalog_path: Path) -> list[dict[str, Any]]:
    """Charge la liste des documents depuis configs/legal_sources.yaml."""
    with catalog_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    docs = data.get("documents", [])
    if not isinstance(docs, list):
        raise ValueError("Structure invalide dans legal_sources.yaml : 'documents' doit être une liste.")
    return docs


def select_authorized_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sélectionne uniquement les documents vérifiés autorisés pour la Phase 2B.

    Exclut explicitement les documents en statut 'identified_only' ou sans download_url.
    """
    return [
        doc
        for doc in documents
        if doc.get("access_status") == "verified_pdf" and bool(doc.get("download_url"))
    ]


def resolve_target_path(project_root: Path, doc: dict[str, Any]) -> Path:
    """Détermine le chemin cible relatif à project_root selon le périmètre et domaine."""
    doc_id = doc["document_id"]
    if doc.get("corpus_scope") == "external_reference_only":
        lang = doc.get("language", "other")
        return project_root / "data" / "raw" / "references" / lang / f"{doc_id}.pdf"
    domain = doc["legal_domain"]
    return project_root / "data" / "raw" / domain / f"{doc_id}.pdf"


def load_existing_manifest(manifest_json_path: Path) -> dict[str, dict[str, Any]]:
    """Charge un manifeste existant indexé par document_id pour garantir l'idempotence."""
    if not manifest_json_path.is_file():
        return {}
    with manifest_json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("documents", [])
    return {rec["document_id"]: rec for rec in records if "document_id" in rec}


def _stream_download_to_part(
    url: str,
    part_path: Path,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    session: requests.Session | None = None,
) -> tuple[str, str]:
    """Télécharge une URL en streaming vers un fichier .part avec contrôle PDF et SHA-256."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}

    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with http.get(
                url,
                headers=headers,
                stream=True,
                timeout=DEFAULT_TIMEOUT,
                verify=True,
                allow_redirects=True,
            ) as response:
                if response.status_code >= 500:
                    raise requests.HTTPError(
                        f"Erreur serveur HTTP {response.status_code}",
                        response=response,
                    )
                response.raise_for_status()

                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise DownloadValidationError(
                        f"Réponse HTML refusée (Content-Type='{content_type}')."
                    )

                total_bytes = 0
                first_chunk_checked = False
                with part_path.open("wb") as out_file:
                    for chunk in response.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        if not first_chunk_checked:
                            first_chunk_checked = True
                            stripped = chunk.lstrip().lower()
                            if stripped.startswith(b"<html") or stripped.startswith(b"<!doctype"):
                                raise DownloadValidationError(
                                    "Contenu HTML détecté dans le corps de la réponse."
                                )
                            if not chunk.startswith(b"%PDF-"):
                                raise DownloadValidationError(
                                    "Signature binaire %PDF- absente au début du flux."
                                )
                        total_bytes += len(chunk)
                        if total_bytes > max_size_bytes:
                            raise DownloadValidationError(
                                f"Taille maximale dépassée ({total_bytes} > {max_size_bytes} octets)."
                            )
                        out_file.write(chunk)

                if total_bytes == 0:
                    raise DownloadValidationError("Flux téléchargé vide (0 octet).")

                sha256_hex = compute_sha256(part_path)
                return response.url, sha256_hex
        except DownloadValidationError:
            if part_path.exists():
                part_path.unlink()
            raise
        except (requests.RequestException, OSError) as exc:
            last_exc = exc
            if part_path.exists():
                part_path.unlink()
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Échec après {MAX_RETRIES} tentatives : {last_exc}") from last_exc


def _build_manifest_record(
    doc: dict[str, Any],
    project_root: Path,
    target_path: Path,
    final_url: str | None,
    downloaded_at_utc: str,
    download_status: str,
    validation: PdfValidationResult,
) -> dict[str, Any]:
    """Construit une entrée normalisée du manifeste à partir du catalogue et de la validation."""
    rel_path = target_path.relative_to(project_root).as_posix()
    return {
        "document_id": doc["document_id"],
        "title": doc.get("title"),
        "legal_reference": doc.get("legal_reference"),
        "legal_domain": doc.get("legal_domain"),
        "document_type": doc.get("document_type"),
        "language": doc.get("language"),
        "corpus_scope": doc.get("corpus_scope"),
        "source_page_url": doc.get("source_page_url"),
        "requested_download_url": doc.get("download_url"),
        "final_download_url": final_url,
        "issuing_authority": doc.get("issuing_authority"),
        "promulgation_date": doc.get("promulgation_date"),
        "publication_date": doc.get("publication_date"),
        "consolidation_date": doc.get("consolidation_date"),
        "official_bulletin_reference": doc.get("official_bulletin_reference"),
        "version_status": doc.get("version_status"),
        "reuse_status": doc.get("reuse_status"),
        "downloaded_at_utc": downloaded_at_utc,
        "relative_file_path": rel_path,
        "file_size_bytes": validation.file_size_bytes,
        "sha256": validation.sha256,
        "page_count": validation.page_count,
        "text_page_count": validation.text_page_count,
        "non_text_page_count": validation.non_text_page_count,
        "extracted_character_count": validation.extracted_character_count,
        "pdf_classification": validation.pdf_classification,
        "ocr_required": validation.ocr_required,
        "download_status": download_status,
        "integrity_status": validation.integrity_status,
        "validation_notes": validation.validation_notes,
    }


def write_manifest_files(
    manifest_json_path: Path,
    manifest_csv_path: Path,
    records: list[dict[str, Any]],
) -> None:
    """Écrit les manifestes JSON et CSV dans data/raw/metadata/."""
    manifest_json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(records),
        "documents": records,
    }
    with manifest_json_path.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, ensure_ascii=False, indent=2)

    with manifest_csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow({field: rec.get(field) for field in MANIFEST_FIELDS})


def run_download_pipeline(
    project_root: Path,
    catalog_path: Path,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exécute le téléchargement séquentiel, la validation et l'écriture du manifeste."""
    all_docs = load_legal_sources(catalog_path)
    authorized_docs = select_authorized_documents(all_docs)

    metadata_dir = project_root / "data" / "raw" / "metadata"
    manifest_json_path = metadata_dir / "raw_manifest.json"
    manifest_csv_path = metadata_dir / "raw_manifest.csv"
    failures_json_path = metadata_dir / "download_failures.json"

    previous_manifest = load_existing_manifest(manifest_json_path)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for doc in authorized_docs:
        doc_id = doc["document_id"]
        target_path = resolve_target_path(project_root, doc)
        part_path = target_path.with_suffix(".pdf.part")
        prev_entry = previous_manifest.get(doc_id)

        # Nettoyage préventif d'un éventuel résidu .part antérieur
        if part_path.exists():
            part_path.unlink()

        if target_path.exists():
            existing_validation = validate_pdf_file(target_path)
            if existing_validation.integrity_status != "valid":
                failures.append(
                    {
                        "document_id": doc_id,
                        "url": doc.get("download_url"),
                        "reason": f"Fichier existant invalide ({existing_validation.integrity_status}) — non écrasé automatiquement.",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                records.append(
                    _build_manifest_record(
                        doc=doc,
                        project_root=project_root,
                        target_path=target_path,
                        final_url=prev_entry.get("final_download_url") if prev_entry else None,
                        downloaded_at_utc=(
                            prev_entry.get("downloaded_at_utc")
                            if prev_entry
                            else datetime.now(timezone.utc).isoformat()
                        ),
                        download_status="conflict_existing_invalid",
                        validation=existing_validation,
                    )
                )
                continue

            if prev_entry and prev_entry.get("sha256") != existing_validation.sha256:
                failures.append(
                    {
                        "document_id": doc_id,
                        "url": doc.get("download_url"),
                        "reason": "Différence SHA-256 détectée par rapport au manifeste précédent — écrasement silencieux interdit.",
                        "expected_sha256": prev_entry.get("sha256"),
                        "actual_sha256": existing_validation.sha256,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )
                records.append(
                    _build_manifest_record(
                        doc=doc,
                        project_root=project_root,
                        target_path=target_path,
                        final_url=prev_entry.get("final_download_url"),
                        downloaded_at_utc=prev_entry.get("downloaded_at_utc")
                        or datetime.now(timezone.utc).isoformat(),
                        download_status="conflict_sha256_mismatch",
                        validation=existing_validation,
                    )
                )
                continue

            # Idempotence : fichier valide inchangé
            records.append(
                _build_manifest_record(
                    doc=doc,
                    project_root=project_root,
                    target_path=target_path,
                    final_url=(
                        prev_entry.get("final_download_url")
                        if prev_entry
                        else doc.get("download_url")
                    ),
                    downloaded_at_utc=(
                        prev_entry.get("downloaded_at_utc")
                        if prev_entry and prev_entry.get("downloaded_at_utc")
                        else datetime.now(timezone.utc).isoformat()
                    ),
                    download_status="skipped_existing_unchanged",
                    validation=existing_validation,
                )
            )
            continue

        # Téléchargement effectif vers .part puis validation avant déplacement
        try:
            final_url, _ = _stream_download_to_part(
                url=doc["download_url"],
                part_path=part_path,
                max_size_bytes=max_file_size_bytes,
                session=session,
            )
            part_validation = validate_pdf_file(part_path)
            if part_validation.integrity_status != "valid":
                part_path.unlink(missing_ok=True)
                raise DownloadValidationError(
                    f"Validation PyMuPDF échouée ({part_validation.integrity_status}) : {part_validation.validation_notes}"
                )

            target_path.parent.mkdir(parents=True, exist_ok=True)
            part_path.replace(target_path)
            final_validation = validate_pdf_file(target_path)
            now_utc = datetime.now(timezone.utc).isoformat()
            records.append(
                _build_manifest_record(
                    doc=doc,
                    project_root=project_root,
                    target_path=target_path,
                    final_url=final_url,
                    downloaded_at_utc=now_utc,
                    download_status="downloaded",
                    validation=final_validation,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if part_path.exists():
                part_path.unlink()
            failures.append(
                {
                    "document_id": doc_id,
                    "url": doc.get("download_url"),
                    "reason": str(exc),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )

    write_manifest_files(manifest_json_path, manifest_csv_path, records)

    metadata_dir.mkdir(parents=True, exist_ok=True)
    with failures_json_path.open("w", encoding="utf-8") as fail_file:
        json.dump(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_failures": len(failures),
                "failures": failures,
            },
            fail_file,
            ensure_ascii=False,
            indent=2,
        )

    return records, failures
