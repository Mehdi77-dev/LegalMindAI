"""Prépare le corpus commun canonique et l'archive d'entrée pour Colab GPU (Phase 5C.1).

Prend les 1 977 fragments de ``multilingual_e5_base__legal_structure_aware__512.jsonl``,
retire le préfixe technique ``passage: `` pour obtenir un texte canonique neutre
(sans double préfixation), attribue des ``chunk_id`` canoniques stables et génère
``artifacts/colab/embedding_input_bundle.zip``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.chunking_utils import make_chunk_id


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_canonical_chunks(
    source_jsonl: Path,
    eligible_parquet: Path,
    output_canonical_jsonl: Path,
) -> dict[str, Any]:
    """Construit ``canonical_chunks.jsonl`` à partir des fragments E5 Base 512."""
    if not source_jsonl.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {source_jsonl}")
    if not eligible_parquet.exists():
        raise FileNotFoundError(f"Corpus éligible introuvable : {eligible_parquet}")

    df_eligible = pd.read_parquet(eligible_parquet)
    expected_parents = set(df_eligible["article_id"].astype(str))
    if len(expected_parents) != 1944:
        raise ValueError(f"Nombre d'articles éligibles inattendu : {len(expected_parents)}")

    canonical_records: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    seen_parents: set[str] = set()
    max_e5_tokens = 0

    for line in source_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = str(rec["parent_article_id"])
        if pid not in expected_parents:
            raise ValueError(f"Article parent hors périmètre éligible : {pid}")
        if str(rec["legal_domain"]) == "consumer_protection" or str(rec["document_id"]) == "CON_LAW_31_08":
            raise ValueError(f"Article OCR interdit détecté : {pid}")

        raw_text = str(rec["chunk_text"])
        if raw_text.startswith("passage: "):
            canonical_text = raw_text[len("passage: ") :]
        else:
            canonical_text = raw_text

        if canonical_text.startswith("passage: ") or canonical_text.startswith("query: "):
            raise ValueError(f"Double préfixe détecté dans {rec['chunk_id']}")

        tok_count = int(rec["token_count"])
        if tok_count > 512:
            raise ValueError(f"Dépassement de 512 tokens détecté dans {rec['chunk_id']} ({tok_count})")
        max_e5_tokens = max(max_e5_tokens, tok_count)

        canon_id = make_chunk_id(pid, "canonical_512", int(rec["chunk_index"]))
        if canon_id in seen_chunk_ids:
            raise ValueError(f"chunk_id canonique dupliqué : {canon_id}")
        seen_chunk_ids.add(canon_id)
        seen_parents.add(pid)

        canonical_records.append(
            {
                "chunk_id": canon_id,
                "source_e5_chunk_id": rec["chunk_id"],
                "parent_article_id": pid,
                "document_id": rec["document_id"],
                "legal_domain": rec["legal_domain"],
                "article_number": str(rec["article_number"]),
                "chunk_index": int(rec["chunk_index"]),
                "canonical_text": canonical_text,
                "e5_base_token_count": tok_count,
                "source_page_ids": rec["source_page_ids"],
                "source_fragments": rec["source_fragments"],
                "source_sha256": rec["source_sha256"],
                "start_offset": int(rec["start_offset"]),
                "end_offset": int(rec["end_offset"]),
                "chunking_strategy": "canonical_common_512_from_e5_base",
                "chunking_version": rec["chunking_version"],
            }
        )

    if seen_parents != expected_parents:
        missing = len(expected_parents - seen_parents)
        raise ValueError(f"Couverture incomplète des articles parents : {missing} manquants.")

    output_canonical_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_canonical_jsonl.open("w", encoding="utf-8") as f:
        for r in canonical_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "canonical_chunks_count": len(canonical_records),
        "parent_articles_covered": len(seen_parents),
        "max_e5_base_tokens": max_e5_tokens,
        "output_path": str(output_canonical_jsonl),
    }


def build_colab_embedding_bundle(project_root: Path | None = None, output_zip: Path | None = None) -> dict[str, Any]:
    """Génère le corpus canonique et l'archive ``artifacts/colab/embedding_input_bundle.zip``."""
    root = project_root or PROJECT_ROOT
    source_jsonl = root / "data" / "interim" / "chunking_colab" / "chunks" / "multilingual_e5_base__legal_structure_aware__512.jsonl"
    eligible_parquet = root / "data" / "processed" / "subsets" / "retrieval_eligible.parquet"
    canonical_jsonl = root / "data" / "interim" / "chunking_colab" / "canonical_chunks.jsonl"
    candidates_cfg = root / "configs" / "embedding_candidates.yaml"
    dataset_manifest = root / "data" / "processed" / "metadata" / "dataset_manifest.json"

    for p in (source_jsonl, eligible_parquet, candidates_cfg, dataset_manifest):
        if not p.exists():
            raise FileNotFoundError(f"Fichier requis introuvable : {p}")

    canon_stats = build_canonical_chunks(source_jsonl, eligible_parquet, canonical_jsonl)

    encoding_config = {
        "encoding_pipeline_version": "1.0.0",
        "canonical_corpus": "canonical_chunks.jsonl",
        "expected_chunk_count": canon_stats["canonical_chunks_count"],
        "expected_parent_articles": canon_stats["parent_articles_covered"],
        "default_batch_size": 32,
        "min_batch_size_on_oom": 4,
        "use_fp16_if_cuda": True,
        "export_dtype": "float32",
        "normalize_l2": True,
        "warmup_items": 16,
        "seed": 42,
        "models_order": [
            "multilingual_e5_small",
            "multilingual_e5_base",
            "bge_m3",
        ],
    }

    out_zip = output_zip or (root / "artifacts" / "colab" / "embedding_input_bundle.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    included = [
        ("metadata/canonical_chunks.jsonl", canonical_jsonl),
        ("configs/embedding_candidates.yaml", candidates_cfg),
        ("metadata/dataset_manifest.json", dataset_manifest),
    ]

    enc_bytes = json.dumps(encoding_config, ensure_ascii=False, indent=2).encode("utf-8")
    files_manifest = {
        arc: {"size_bytes": src.stat().st_size, "sha256": _sha256_file(src)}
        for arc, src in included
    }
    files_manifest["configs/encoding_config.json"] = {
        "size_bytes": len(enc_bytes),
        "sha256": hashlib.sha256(enc_bytes).hexdigest(),
    }

    bundle_manifest = {
        "bundle_type": "phase05C_embedding_input",
        "bundle_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_chunks_count": canon_stats["canonical_chunks_count"],
        "parent_articles_covered": canon_stats["parent_articles_covered"],
        "excluded_ocr_verified": True,
        "files": files_manifest,
    }

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, src in included:
            zf.write(src, arcname=arc)
        zf.writestr("configs/encoding_config.json", enc_bytes)
        zf.writestr("bundle_manifest.json", json.dumps(bundle_manifest, ensure_ascii=False, indent=2))

    return {
        "output_zip": str(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_sha256": _sha256_file(out_zip),
        **canon_stats,
    }


def main() -> int:
    info = build_colab_embedding_bundle()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
