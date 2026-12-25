"""Prepare eight dev-only questions with existing BGE-M3 retrieval passages."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PILOT_IDS = ("EV_001", "EV_003", "EV_014", "EV_016", "EV_020", "EV_029", "EV_031", "EV_033")
VECTOR_BUNDLE = "artifacts/colab/exploratory_dev_vectors.zip"
OUTPUT = "artifacts/colab/llm_pilot_input_bundle.zip"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl_bytes(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def build(root: Path = ROOT) -> Path:
    vector_path = root / VECTOR_BUNDLE
    raw_zip = vector_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        expected_names = {"multilingual_e5_small.npy", "multilingual_e5_base.npy", "bge_m3.npy", "questions.jsonl", "benchmark_output_manifest.json"}
        if set(zf.namelist()) != expected_names:
            raise ValueError("Unexpected existing dev-vector ZIP contents")
        payload = {name: zf.read(name) for name in expected_names}
    vector_manifest = json.loads(payload["benchmark_output_manifest.json"].decode("utf-8"))
    if vector_manifest.get("mode") != "exploratory_dev" or vector_manifest.get("splits") != {"dev": 36, "test": 0}:
        raise ValueError("Existing query-vector bundle is not strictly dev-only")
    source_query_bundle = root / "artifacts/colab/exploratory_dev_query_bundle.zip"
    if vector_manifest.get("input_bundle_sha256") != sha(source_query_bundle.read_bytes()):
        raise ValueError("Existing query vectors do not match the current dev query bundle")
    for name, info in vector_manifest["files"].items():
        if name not in payload or sha(payload[name]) != info.get("sha256"):
            raise ValueError(f"Query-vector file checksum mismatch: {name}")

    vector_questions = read_jsonl_bytes(payload["questions.jsonl"])
    if len(vector_questions) != 36 or any(q.get("split") != "dev" for q in vector_questions):
        raise ValueError("Expected exactly 36 dev query rows and no test row")
    if len({q["question_id"] for q in vector_questions}) != 36:
        raise ValueError("Duplicate query IDs in vector bundle")
    ids_in_order = [q["question_id"] for q in vector_questions]
    bge = np.load(io.BytesIO(payload["bge_m3.npy"]), allow_pickle=False)
    if bge.shape != (36, 1024) or bge.dtype != np.float32 or not np.isfinite(bge).all():
        raise ValueError("Invalid BGE-M3 dev query matrix")
    if not np.allclose(np.linalg.norm(bge.astype(np.float64), axis=1), 1.0, atol=1e-5):
        raise ValueError("BGE-M3 dev query vectors are not L2-normalized")
    if vector_manifest.get("models", {}).get("bge_m3", {}).get("commit_hash") != MODEL_REVISION:
        raise ValueError("BGE-M3 dev query vectors have an unexpected model revision")

    all_questions = read_jsonl_bytes((root / "data/evaluation/retrieval_questions.jsonl").read_bytes())
    dev_by_id = {q["question_id"]: q for q in all_questions if q.get("split") == "dev"}
    if len(dev_by_id) != 36 or not set(PILOT_IDS) <= set(dev_by_id):
        raise ValueError("Pilot selection is missing or not contained in dev")
    for query in vector_questions:
        source = dev_by_id.get(query["question_id"])
        if source is None or query.get("question") != source.get("question"):
            raise ValueError(f"Question/vector row mismatch: {query.get('question_id')}")
    selected = [dev_by_id[qid] for qid in PILOT_IDS]
    if len(selected) != 8 or sum(q["legal_domain"] == "labor_law" for q in selected) != 3 or sum(q["legal_domain"] == "obligations_contracts" for q in selected) != 3 or sum(q["legal_domain"] == "out_of_scope" for q in selected) != 2:
        raise ValueError("Pilot must contain 3 labor, 3 obligations/contracts and 2 out-of-scope questions")
    if not any(q.get("question_type") == "multi_article" for q in selected) or not any(q.get("question_type") != "multi_article" and q.get("answerable") for q in selected):
        raise ValueError("Pilot must contain both simple and multi-article answerable questions")

    index_dir = root / "artifacts/versions/indexes_v1.1.0_candidate"
    emb_dir = root / "artifacts/versions/embeddings_v1.1.0_candidate"
    index_manifest = json.loads((index_dir / "faiss_index_manifest.json").read_text(encoding="utf-8"))
    embedding_manifest = json.loads((emb_dir / "embedding_manifest.json").read_text(encoding="utf-8"))
    if index_manifest["dataset_version"] != "1.1.0-candidate" or index_manifest["chunk_count"] != 1999:
        raise ValueError("Wrong candidate FAISS manifest")
    if embedding_manifest.get("dataset_version") != "1.1.0-candidate" or embedding_manifest.get("chunk_count") != 1999:
        raise ValueError("Wrong candidate embedding/chunk manifest")
    if index_manifest["indexes"]["bge_m3"]["model_revision"] != MODEL_REVISION:
        raise ValueError("BGE-M3 index revision mismatch")
    index_path = index_dir / "bge_m3.faiss"
    mapping_path = index_dir / "index_row_mapping.jsonl"
    chunks_path = emb_dir / "canonical_chunks.jsonl"
    eligible_path = emb_dir / "retrieval_eligible.jsonl"
    if sha(index_path.read_bytes()) != index_manifest["indexes"]["bge_m3"]["sha256"] or sha(mapping_path.read_bytes()) != index_manifest["mapping_sha256"]:
        raise ValueError("FAISS index or row mapping SHA-256 mismatch")
    for name, path in (("canonical_chunks.jsonl", chunks_path), ("retrieval_eligible.jsonl", eligible_path)):
        if sha(path.read_bytes()) != embedding_manifest["files"][name]["sha256"]:
            raise ValueError(f"Candidate metadata SHA-256 mismatch: {name}")
    idx = faiss.read_index(str(index_path))
    chunks = read_jsonl_bytes(chunks_path.read_bytes())
    mapping = read_jsonl_bytes(mapping_path.read_bytes())
    article_rows = read_jsonl_bytes(eligible_path.read_bytes())
    if idx.ntotal != 1999 or len(chunks) != 1999 or len(mapping) != 1999 or len(article_rows) != 1944:
        raise ValueError("Candidate FAISS/chunk/article counts mismatch")
    if idx.d != 1024 or not isinstance(faiss.downcast_index(idx), faiss.IndexFlatIP):
        raise ValueError("Candidate BGE-M3 index is not a 1024d IndexFlatIP")
    if any(m.get("row_index") != i or m.get("chunk_id") != chunks[i].get("chunk_id") for i, m in enumerate(mapping)):
        raise ValueError("Index row mapping is not aligned with canonical chunks")
    if any(a.get("eligible_for_reliable_retrieval") is not True or a.get("verification_status") == "ocr_pending" for a in article_rows):
        raise ValueError("OCR or non-eligible article found in retrieval source")
    article_meta = {a["article_id"]: a for a in article_rows}
    if len(article_meta) != 1944:
        raise ValueError("Duplicate candidate article IDs")
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    if len(chunks_by_id) != 1999:
        raise ValueError("Duplicate candidate chunk IDs")

    pilot = []
    for qid in PILOT_IDS:
        q = dev_by_id[qid]
        q_row = ids_in_order.index(qid)
        scores, rows = idx.search(np.ascontiguousarray(bge[q_row:q_row + 1]), idx.ntotal)
        passages = []
        seen: set[str] = set()
        for score, row in zip(scores[0], rows[0]):
            m = mapping[int(row)]
            aid = m["parent_article_id"]
            if aid in seen:
                continue
            seen.add(aid)
            article = article_meta.get(aid)
            chunk = chunks_by_id.get(m["chunk_id"])
            if article is None or chunk is None:
                raise ValueError(f"Index mapping not covered by candidate metadata: {aid}")
            if article.get("verification_status") == "ocr_pending" or not article.get("eligible_for_reliable_retrieval"):
                raise ValueError(f"Excluded OCR/non-eligible article surfaced: {aid}")
            passages.append({
                "article_id": aid,
                "article_number": article.get("article_number"),
                "document_id": article.get("document_id"),
                "document_title": article.get("document_title"),
                "chunk_id": chunk["chunk_id"],
                "text": chunk["canonical_text"],
                "source_pages": list(dict.fromkeys(f.get("page_number") for f in article.get("source_fragments", []) if f.get("page_number") is not None)) or [article.get("page_start"), article.get("page_end")],
                "source_url": article.get("source_url"),
                "dataset_version": article.get("dataset_version"),
                "publication_date": article.get("publication_date"),
                "consolidation_date": article.get("consolidation_date"),
                "similarity_score": float(score),
                "retrieval_rank_parent": len(passages) + 1,
            })
            if len(passages) == 5:
                break
        if not passages:
            raise ValueError(f"BGE-M3 returned no context for {qid}")
        # Deliberately strip all reference answers, relevance grades, supporting excerpts and answerability.
        pilot.append({"question_id": qid, "question": q["question"], "legal_domain": q["legal_domain"], "question_type": q["question_type"], "split": "dev", "retrieved_passages": passages})

    chunks_raw = ("\n".join(json.dumps(q, ensure_ascii=False) for q in pilot) + "\n").encode("utf-8")
    input_files = {"pilot_questions.jsonl": chunks_raw}
    manifest = {
        "schema_version": "1.0",
        "mode": "llm_generation_pilot_dev",
        "dataset_version": "1.1.0-candidate",
        "embedding_version": "v1.1.0-candidate",
        "question_count": 8,
        "question_ids": list(PILOT_IDS),
        "split": "dev",
        "test_questions_included": False,
        "reference_answers_included": False,
        "relevance_judgments_included": False,
        "retriever": {"model_id": "BAAI/bge-m3", "revision": MODEL_REVISION, "index_type": "IndexFlatIP", "index_sha256": sha((index_dir / "bge_m3.faiss").read_bytes()), "chunk_count": 1999, "top_k_distinct_parent_articles": 5},
        "source_query_vector_bundle_sha256": sha(raw_zip),
        "files": {name: {"size_bytes": len(data), "sha256": sha(data)} for name, data in input_files.items()},
        "selection_note": "3 labor, 3 obligations/contracts, 2 out-of-scope; includes simple and multi-article items; labels and reference answers excluded from model input.",
    }
    manifest_raw = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    out = root / OUTPUT
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with zipfile.ZipFile(out) as zf:
            if set(zf.namelist()) == {"pilot_questions.jsonl", "input_manifest.json"} and zf.read("pilot_questions.jsonl") == chunks_raw and zf.read("input_manifest.json") == manifest_raw:
                return out
        raise FileExistsError(f"Existing pilot bundle differs; preserve and inspect it first: {out}")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pilot_questions.jsonl", chunks_raw)
        zf.writestr("input_manifest.json", manifest_raw)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(build(args.root))
