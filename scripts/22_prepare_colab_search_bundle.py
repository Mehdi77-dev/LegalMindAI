"""Prépare l'archive d'entrée pour l'encodage des questions exploratoires sur Colab (Phase 5E).

Génère ``artifacts/colab/search_input_bundle.zip`` contenant :
- les 12 questions exploratoires (``exploratory_queries.jsonl``) ;
- un échantillon de 10 chunks canoniques et leurs vecteurs v2 (``sample_chunks.jsonl``,
  ``sample_doc_vectors.npy``) pour le contrôle de compatibilité ;
- ``configs/model_revisions.yaml`` ;
- ``bundle_manifest.json`` avec empreintes SHA-256.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPLORATORY_QUERIES = [
    {"query_id": "EXP_01", "category": "labor_law_short", "query": "Quel est le délai de préavis ?", "domain": None},
    {"query_id": "EXP_02", "category": "labor_law_probation", "query": "Quelle est la durée de la période d'essai pour un cadre ?", "domain": "labor_law"},
    {"query_id": "EXP_03", "category": "labor_law_negation", "query": "L'employeur peut-il licencier un salarié sans motif valable ?", "domain": "labor_law"},
    {"query_id": "EXP_04", "category": "labor_law_explicit_ref", "query": "Que prévoit l'article 43 du Code du travail ?", "domain": "labor_law"},
    {"query_id": "EXP_05", "category": "labor_law_reformulation", "query": "Durée légale hebdomadaire du travail au Maroc", "domain": None},
    {"query_id": "EXP_06", "category": "obligations_contracts_short", "query": "Conditions de validité d'un contrat", "domain": "obligations_contracts"},
    {"query_id": "EXP_07", "category": "obligations_contracts_defects", "query": "Garantie des vices cachés de la chose vendue", "domain": "obligations_contracts"},
    {"query_id": "EXP_08", "category": "obligations_contracts_negation", "query": "Le débiteur qui n'exécute pas son obligation en cas de force majeure", "domain": "obligations_contracts"},
    {"query_id": "EXP_09", "category": "obligations_contracts_explicit_ref", "query": "Responsabilité civile selon l'article 77 du DOC", "domain": "obligations_contracts"},
    {"query_id": "EXP_10", "category": "obligations_contracts_prescription", "query": "Délai de prescription des actions en matière d'obligations", "domain": None},
    {"query_id": "EXP_11", "category": "out_of_scope_consumer_filtered", "query": "Délai de rétractation du consommateur dans la loi 31-08", "domain": "consumer_protection"},
    {"query_id": "EXP_12", "category": "out_of_scope_unfiltered", "query": "Sanctions pénales pour vol aggravé dans le Code pénal", "domain": None},
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_colab_search_bundle(
    project_root: Path | None = None,
    output_zip: Path | None = None,
    sample_size: int = 10,
) -> dict[str, Any]:
    """Génère ``artifacts/colab/search_input_bundle.zip``."""
    root = project_root or PROJECT_ROOT
    revisions_yaml = root / "configs" / "model_revisions.yaml"
    canon_path = root / "artifacts" / "embeddings" / "metadata" / "canonical_chunks.jsonl"
    npy_path = root / "artifacts" / "embeddings" / "embeddings" / "multilingual_e5_small.npy"

    for p in (revisions_yaml, canon_path, npy_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier requis introuvable : {p}")

    sample_chunks = [
        json.loads(line)
        for line in canon_path.read_text(encoding="utf-8").splitlines()[:sample_size]
        if line.strip()
    ]
    if len(sample_chunks) != sample_size:
        raise ValueError(f"Échantillon insuffisant : {len(sample_chunks)} != {sample_size}")

    doc_vecs = np.load(npy_path, allow_pickle=False)[:sample_size].astype(np.float32)
    npy_buf = io.BytesIO()
    np.save(npy_buf, doc_vecs, allow_pickle=False)

    queries_bytes = ("\n".join(json.dumps(q, ensure_ascii=False) for q in EXPLORATORY_QUERIES) + "\n").encode("utf-8")
    sample_chunks_bytes = ("\n".join(json.dumps(c, ensure_ascii=False) for c in sample_chunks) + "\n").encode("utf-8")
    sample_vecs_bytes = npy_buf.getvalue()
    revisions_bytes = revisions_yaml.read_bytes()

    payloads = {
        "exploratory_queries.jsonl": queries_bytes,
        "sample_chunks.jsonl": sample_chunks_bytes,
        "sample_doc_vectors.npy": sample_vecs_bytes,
        "configs/model_revisions.yaml": revisions_bytes,
    }

    manifest = {
        "bundle_type": "phase05E_search_input",
        "bundle_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": "multilingual_e5_small",
        "expected_queries_count": len(EXPLORATORY_QUERIES),
        "sample_chunks_count": len(sample_chunks),
        "files": {
            name: {"size_bytes": len(data), "sha256": _sha256_bytes(data)}
            for name, data in payloads.items()
        },
    }

    out_zip = output_zip or (root / "artifacts" / "colab" / "search_input_bundle.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in payloads.items():
            zf.writestr(name, data)
        zf.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return {
        "output_zip": str(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_sha256": _sha256_bytes(out_zip.read_bytes()),
        "queries_count": len(EXPLORATORY_QUERIES),
        "sample_chunks_count": len(sample_chunks),
    }


def main() -> int:
    info = build_colab_search_bundle()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
