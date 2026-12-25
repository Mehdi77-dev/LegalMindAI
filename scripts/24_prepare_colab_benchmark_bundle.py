"""Prépare l'archive d'entrée pour l'encodage du benchmark 3 modèles sur Colab (Phase 5F.2).

Inclut :
- la version validée humainement de ``retrieval_questions.jsonl`` ;
- ``configs/model_revisions.yaml`` ;
- les 10 passages d'échantillon et vecteurs v2 pour le recalcul cosinus ``float64`` ;
- ``bundle_manifest.json`` avec empreintes SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_colab_benchmark_bundle(
    project_root: Path | None = None,
    output_zip: Path | None = None,
    allow_pending_review: bool = False,
) -> dict[str, Any]:
    """Génère le bundle benchmark du corpus corrigé, après validation humaine."""
    root = project_root or PROJECT_ROOT
    questions_jsonl = root / "data" / "evaluation" / "retrieval_questions.jsonl"
    decisions_yaml = root / "data" / "evaluation" / "human_review_decisions.yaml"
    revisions_yaml = root / "configs" / "model_revisions.yaml"
    corrected_dir = root / "artifacts" / "versions" / "embeddings_v1.1.0_candidate"
    canon_path = corrected_dir / "canonical_chunks.jsonl"
    npy_path = corrected_dir / "multilingual_e5_small.npy"
    embedding_manifest_path = corrected_dir / "embedding_manifest.json"

    for p in (questions_jsonl, revisions_yaml, canon_path, npy_path, embedding_manifest_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier requis introuvable : {p}")

    if allow_pending_review:
        raise ValueError("Le contournement des décisions humaines en attente est désactivé.")
    if not decisions_yaml.exists():
        raise FileNotFoundError(f"Décisions humaines introuvables : {decisions_yaml}")
    if decisions_yaml.exists():
        dec_data = yaml.safe_load(decisions_yaml.read_text(encoding="utf-8"))
        pending = [
            qid
            for qid, info in dec_data.get("decisions", {}).items()
            if info.get("decision") == "pending"
        ]
        if pending:
            raise ValueError(
                f"{len(pending)} questions sont encore en attente de validation humaine dans "
                "data/evaluation/human_review_decisions.yaml."
            )

    q_records = [
        json.loads(l)
        for l in questions_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if not (60 <= len(q_records) <= 100):
        raise ValueError(f"Nombre de questions hors plage [60, 100] : {len(q_records)}")
    decisions = dec_data.get("decisions", {})
    if set(decisions) != {q["question_id"] for q in q_records}:
        raise ValueError("Les décisions humaines ne correspondent pas exactement aux questions.")
    for q in q_records:
        decision = decisions[q["question_id"]]
        if decision.get("decision") not in {"approved", "corrected"}:
            raise ValueError(f"Décision humaine invalide pour {q['question_id']}")
        ids = decision.get("corrected_article_ids") if decision["decision"] == "corrected" else decision.get("expected_article_ids")
        if ids != q["expected_article_ids"]:
            raise ValueError(f"Références divergentes pour {q['question_id']}")

    minimal_questions = [
        {
            "row_index": idx,
            "question_id": r["question_id"],
            "question": r["question"],
            "split": r["split"],
            "legal_domain": r["legal_domain"],
            "answerable": r["answerable"],
        }
        for idx, r in enumerate(q_records)
    ]

    sample_chunks = [
        json.loads(l)
        for l in canon_path.read_text(encoding="utf-8").splitlines()[:10]
        if l.strip()
    ]
    doc_vecs = np.load(npy_path, allow_pickle=False)
    embedding_manifest = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
    if embedding_manifest.get("dataset_version") != "1.1.0-candidate" or embedding_manifest.get("chunk_count") < 1944:
        raise ValueError("Artefacts d'embedding corrigés incompatibles")
    if doc_vecs.shape != (embedding_manifest["chunk_count"], 384) or doc_vecs.dtype != np.float32:
        raise ValueError("Matrice E5 Small corrigée incompatible")
    if sum(1 for line in canon_path.open(encoding="utf-8") if line.strip()) != embedding_manifest["chunk_count"]:
        raise ValueError("Nombre de chunks corrigés incompatible")
    sample_vecs = doc_vecs[:10].astype(np.float32)
    if _sha256_bytes(canon_path.read_bytes()) != embedding_manifest["files"]["canonical_chunks.jsonl"]["sha256"]:
        raise ValueError("Empreinte des chunks corrigés invalide")
    buf = io.BytesIO()
    np.save(buf, sample_vecs, allow_pickle=False)

    payloads = {
        "benchmark_questions.jsonl": (
            "\n".join(json.dumps(r, ensure_ascii=False) for r in minimal_questions) + "\n"
        ).encode("utf-8"),
        "configs/model_revisions.yaml": revisions_yaml.read_bytes(),
        "sample_chunks.jsonl": (
            "\n".join(json.dumps(c, ensure_ascii=False) for c in sample_chunks) + "\n"
        ).encode("utf-8"),
        "sample_doc_vectors.npy": buf.getvalue(),
    }
    manifest = {
        "bundle_type": "phase05F_benchmark_input",
        "bundle_version": "1.1.0-candidate",
        "dataset_version": "1.1.0-candidate",
        "embedding_version": "v1.1.0-candidate",
        "canonical_chunk_count": embedding_manifest["chunk_count"],
        "canonical_chunks_sha256": _sha256_bytes(canon_path.read_bytes()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "questions_count": len(minimal_questions),
        "sample_chunks_count": len(sample_chunks),
        "splits": {
            "dev": sum(1 for r in minimal_questions if r["split"] == "dev"),
            "test": sum(1 for r in minimal_questions if r["split"] == "test"),
        },
        "files": {
            k: {"size_bytes": len(v), "sha256": _sha256_bytes(v)}
            for k, v in payloads.items()
        },
    }

    out_zip = output_zip or (root / "artifacts" / "colab" / "benchmark_input_bundle_v1.1.0_candidate.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, v in payloads.items():
            zf.writestr(k, v)
        zf.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return {
        "output_zip": str(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_sha256": _sha256_bytes(out_zip.read_bytes()),
        "questions_count": len(minimal_questions),
        "splits": manifest["splits"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    res = build_colab_benchmark_bundle()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
