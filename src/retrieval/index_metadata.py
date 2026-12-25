"""Gestion du mapping des lignes FAISS et du manifeste d'indexation (Phase 5D)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_index_row_mapping(
    canonical_chunks_jsonl: Path,
    row_mapping_jsonl: Path,
    eligible_parent_ids: set[str],
    output_mapping_jsonl: Path,
) -> list[dict[str, Any]]:
    """Construit et valide ``artifacts/indexes/index_row_mapping.jsonl``."""
    canon_records = [
        json.loads(line)
        for line in canonical_chunks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    map_records = [
        json.loads(line)
        for line in row_mapping_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(canon_records) != len(map_records) or not canon_records:
        raise ValueError(
            f"Désalignement canonique/mapping : {len(canon_records)} vs {len(map_records)}"
        )

    seen_parents: set[str] = set()
    seen_chunks: set[str] = set()
    index_rows: list[dict[str, Any]] = []

    for idx, (c_rec, m_rec) in enumerate(zip(canon_records, map_records)):
        if int(m_rec["row_index"]) != idx or str(m_rec["chunk_id"]) != str(c_rec["chunk_id"]):
            raise ValueError(f"Incohérence de ligne à l'index {idx} : {c_rec['chunk_id']} vs {m_rec['chunk_id']}")

        cid = str(c_rec["chunk_id"])
        pid = str(c_rec["parent_article_id"])
        if cid in seen_chunks:
            raise ValueError(f"chunk_id dupliqué : {cid}")
        if pid not in eligible_parent_ids or str(c_rec["legal_domain"]) == "consumer_protection":
            raise ValueError(f"Article non éligible ou OCR détecté : {pid}")

        seen_chunks.add(cid)
        seen_parents.add(pid)
        index_rows.append(
            {
                "faiss_row_id": idx,
                "chunk_id": cid,
                "parent_article_id": pid,
                "document_id": str(c_rec["document_id"]),
                "article_number": str(c_rec["article_number"]),
                "legal_domain": str(c_rec["legal_domain"]),
                "source_page_ids": list(c_rec["source_page_ids"]),
                "source_sha256": str(c_rec["source_sha256"]),
            }
        )

    if seen_parents != eligible_parent_ids:
        missing = len(eligible_parent_ids - seen_parents)
        raise ValueError(f"Couverture incomplète des articles parents : {missing} manquants.")

    output_mapping_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_mapping_jsonl.open("w", encoding="utf-8") as f:
        for row in index_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return index_rows


def load_index_row_mapping(mapping_jsonl: Path, expected_ntotal: int | None = None) -> list[dict[str, Any]]:
    """Charge ``index_row_mapping.jsonl`` et vérifie la continuité des ``faiss_row_id``."""
    if not mapping_jsonl.exists():
        raise FileNotFoundError(f"Mapping FAISS introuvable : {mapping_jsonl}")
    rows = [
        json.loads(line)
        for line in mapping_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for idx, row in enumerate(rows):
        if int(row["faiss_row_id"]) != idx:
            raise ValueError(f"Rupture de continuité faiss_row_id à la ligne {idx} : {row['faiss_row_id']}")
    if expected_ntotal is not None and len(rows) != expected_ntotal:
        raise ValueError(f"Taille du mapping ({len(rows)}) != ntotal ({expected_ntotal}).")
    return rows


def check_existing_indexes_idempotent(
    manifest_path: Path,
    expected_input_hashes: dict[str, str],
    expected_config_sig: str,
    indexes_dir: Path,
) -> bool:
    """Vérifie si les index FAISS existants correspondent exactement aux entrées et sorties attendues."""
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    if manifest.get("config_signature") != expected_config_sig:
        return False
    if manifest.get("input_sha256") != expected_input_hashes:
        return False

    outputs = manifest.get("outputs", {})
    if not isinstance(outputs, dict) or not outputs:
        return False
    for rel_name, info in outputs.items():
        fpath = indexes_dir / rel_name
        if not fpath.exists():
            return False
        if sha256_file(fpath) != info.get("sha256"):
            return False
    return True
