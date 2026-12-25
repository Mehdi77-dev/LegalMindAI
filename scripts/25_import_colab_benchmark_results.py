"""Importe les vecteurs du benchmark Colab et évalue les 3 index FAISS v2 en local (Phase 5F.2)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import faiss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ALLOWED_ARCHIVE_FILES = {
    "question_vectors/multilingual_e5_small.npy",
    "question_vectors/multilingual_e5_base.npy",
    "question_vectors/bge_m3.npy",
    "benchmark_questions.jsonl",
    "benchmark_encoding_stats.csv",
    "benchmark_output_manifest.json",
    "sample_reencoded_e5_small.npy",
    "compatibility_recalc_report.json",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_safe_member_name(name: str) -> str:
    norm = name.replace("\\", "/")
    if not norm or norm.startswith("/") or ".." in norm.split("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Chemin dangereux détecté : {name!r}")
    return norm


def compute_retrieval_metrics(
    ranked_article_ids: list[str],
    expected_article_ids: list[str],
    relevance_grades: dict[str, int],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Calcule Recall@K, Precision@K, MRR et nDCG@K au niveau des articles parents."""
    exp_set = set(expected_article_ids)
    if len(ranked_article_ids) != len(set(ranked_article_ids)):
        raise ValueError("Le classement doit contenir des articles parents distincts.")
    if not exp_set or any(relevance_grades.get(aid, 0) != 2 for aid in exp_set):
        raise ValueError("Chaque article attendu doit avoir le grade direct 2.")
    if any(grade not in {1, 2} for grade in relevance_grades.values()):
        raise ValueError("Grades de pertinence invalides.")
    out: dict[str, float] = {}

    # MRR (sur top 10)
    rr = 0.0
    for rank_idx, aid in enumerate(ranked_article_ids[:10], start=1):
        if aid in exp_set:
            rr = 1.0 / rank_idx
            break
    out["mrr"] = rr

    for k in ks:
        top_k = ranked_article_ids[:k]
        hits = sum(1 for aid in top_k if aid in exp_set)
        out[f"recall@{k}"] = hits / len(exp_set) if exp_set else 0.0
        out[f"precision@{k}"] = hits / k

        # nDCG@K
        dcg = 0.0
        for rank_idx, aid in enumerate(top_k, start=1):
            rel = float(relevance_grades.get(aid, 0))
            if rel > 0:
                dcg += (2.0 ** rel - 1.0) / math.log2(rank_idx + 1.0)
        ideal_rels = sorted([float(v) for v in relevance_grades.values()], reverse=True)[:k]
        idcg = sum((2.0 ** rel - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_rels, start=1))
        out[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    return out


def import_and_evaluate_benchmark(
    bundle_zip: Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Valide ``benchmark_output_bundle.zip`` et exécute l'évaluation comparative locale."""
    root = project_root or PROJECT_ROOT
    if not bundle_zip.exists():
        raise FileNotFoundError(f"Archive introuvable : {bundle_zip}")

    rev_models = yaml.safe_load((root / "configs" / "model_revisions.yaml").read_text(encoding="utf-8"))[
        "model_revisions"
    ]["models"]
    full_questions = {
        r["question_id"]: r
        for r in (
            json.loads(l)
            for l in (root / "data" / "evaluation" / "retrieval_questions.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        safe_map: dict[str, str] = {}
        for m in zf.namelist():
            if m.endswith("/"):
                continue
            safe_rel = _validate_safe_member_name(m)
            if safe_rel not in ALLOWED_ARCHIVE_FILES:
                raise ValueError(f"Fichier hors liste blanche : {safe_rel}")
            safe_map[safe_rel] = m

        missing = ALLOWED_ARCHIVE_FILES - set(safe_map.keys())
        if missing:
            raise ValueError(f"Fichiers obligatoires manquants : {sorted(missing)}")

        manifest = json.loads(zf.read(safe_map["benchmark_output_manifest.json"]).decode("utf-8"))
        if manifest.get("dataset_version") != "1.1.0-candidate" or manifest.get("embedding_version") != "v1.1.0-candidate":
            raise ValueError("Le benchmark ne cible pas le corpus corrigé.")
        input_bundle = root / "artifacts" / "colab" / "benchmark_input_bundle_v1.1.0_candidate.zip"
        if not input_bundle.exists() or manifest.get("input_bundle_sha256") != _sha256_bytes(input_bundle.read_bytes()):
            raise ValueError("Bundle de questions différent de celui utilisé sur Colab.")
        files_manifest = manifest.get("files", {})
        if not isinstance(files_manifest, dict) or not files_manifest:
            raise ValueError("benchmark_output_manifest.json ne contient aucune empreinte SHA-256.")
        for rel_name, info in files_manifest.items():
            if rel_name not in safe_map:
                raise ValueError(f"Fichier absent du ZIP : {rel_name}")
            if _sha256_bytes(zf.read(safe_map[rel_name])) != info.get("sha256"):
                raise ValueError(f"Incohérence SHA-256 pour {rel_name}")

        q_meta = [
            json.loads(l)
            for l in zf.read(safe_map["benchmark_questions.jsonl"]).decode("utf-8").splitlines()
            if l.strip()
        ]
        if len(q_meta) != len(full_questions):
            raise ValueError("Nombre de questions Colab différent du dataset courant.")
        if {m["question_id"] for m in q_meta} != set(full_questions):
            raise ValueError("Identifiants de questions Colab divergents.")
        for idx, m in enumerate(q_meta):
            q = full_questions[m["question_id"]]
            if (m.get("row_index") != idx or m.get("question") != q["question"]
                    or m.get("split") != q["split"] or m.get("answerable") != q["answerable"]
                    or m.get("legal_domain") != q["legal_domain"]):
                raise ValueError(f"Question Colab périmée ou désalignée : {m['question_id']}")

        # Vérification des révisions et chargement des 3 matrices de vecteurs de questions
        vectors_by_model: dict[str, np.ndarray] = {}
        for mkey, expected_info in rev_models.items():
            actual_rev = manifest.get("models", {}).get(mkey, {}).get("commit_hash")
            if actual_rev != expected_info["commit_hash"]:
                raise ValueError(
                    f"Révision invalide pour {mkey} : attendu {expected_info['commit_hash']}, obtenu {actual_rev}"
                )
            npy_rel = f"question_vectors/{mkey}.npy"
            arr = np.load(io.BytesIO(zf.read(safe_map[npy_rel])), allow_pickle=False)
            exp_dim = int(expected_info["dimension"])
            if arr.shape != (len(q_meta), exp_dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f"Matrice invalide pour {mkey} : shape={arr.shape}, dtype={arr.dtype}")
            vectors_by_model[mkey] = arr

    # Évaluation future sur les index candidats uniquement (aucun modèle local).
    index_dir = root / "artifacts" / "versions" / "indexes_v1.1.0_candidate"
    index_manifest = json.loads((index_dir / "faiss_index_manifest.json").read_text(encoding="utf-8"))
    mapping_path = index_dir / "index_row_mapping.jsonl"
    if index_manifest.get("dataset_version") != "1.1.0-candidate" or _sha256_bytes(mapping_path.read_bytes()) != index_manifest.get("mapping_sha256"):
        raise ValueError("Index corrigés ou mapping invalides.")
    mapping = [json.loads(line) for line in mapping_path.read_text(encoding="utf-8").splitlines() if line]
    summary_by_model: dict[str, Any] = {}
    for mkey, q_mat in vectors_by_model.items():
        index_path = index_dir / f"{mkey}.faiss"
        info = index_manifest["indexes"][mkey]
        if _sha256_bytes(index_path.read_bytes()) != info["sha256"] or info["model_revision"] != rev_models[mkey]["commit_hash"]:
            raise ValueError(f"Index candidat incompatible : {mkey}")
        index = faiss.read_index(str(index_path))
        if index.d != int(rev_models[mkey]["dimension"]) or index.ntotal != len(mapping):
            raise ValueError(f"Dimensions ou mapping incompatibles : {mkey}")
        try:
            per_split: dict[str, list[dict[str, float]]] = {"dev": [], "test": []}
            unanswerable_scores: dict[str, list[float]] = {"dev": [], "test": []}
            for m in q_meta:
                q_full = full_questions[m["question_id"]]
                scores, positions = index.search(q_mat[int(m["row_index"])].reshape(1, -1), index.ntotal)
                ranked_ids = []
                ranked_scores = []
                seen = set()
                for score, position in zip(scores[0], positions[0]):
                    aid = mapping[int(position)]["parent_article_id"]
                    if aid not in seen:
                        seen.add(aid)
                        ranked_ids.append(aid)
                        ranked_scores.append(float(score))
                    if len(ranked_ids) == 10:
                        break
                if q_full["answerable"]:
                    metrics = compute_retrieval_metrics(
                        ranked_ids,
                        q_full["expected_article_ids"],
                        q_full["relevance_grades"],
                    )
                    per_split[q_full["split"]].append(metrics)
                else:
                    if ranked_scores:
                        unanswerable_scores[q_full["split"]].append(ranked_scores[0])

            def _avg_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
                if not rows:
                    return {}
                keys = rows[0].keys()
                return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}

            summary_by_model[mkey] = {
                "dev_answerable": _avg_metrics(per_split["dev"]),
                "test_answerable": _avg_metrics(per_split["test"]),
                "unanswerable_top1_mean_score": {
                    split: round(sum(scores) / len(scores), 4) if scores else None
                    for split, scores in unanswerable_scores.items()
                },
            }
        finally:
            del index

    out_path = root / "reports" / "phase05F2_candidate_benchmark_results.json"
    out_path.write_text(json.dumps(summary_by_model, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_by_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Importe et évalue le benchmark 3 modèles (Phase 5F.2).")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "colab" / "benchmark_output_bundle.zip",
    )
    args = parser.parse_args()
    res = import_and_evaluate_benchmark(args.bundle)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
