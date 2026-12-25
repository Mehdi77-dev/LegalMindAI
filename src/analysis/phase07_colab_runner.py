"""Colab-only Phase 7 final runner. Importing this module does not load models."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import traceback
import zipfile
from typing import Any

import faiss
import numpy as np
import yaml

from src.generation.colab_adapters import QwenGenerator
from src.generation.phase06g6_evaluation import evaluate_record
from src.generation.rag_pipeline_delivery import RAGPipeline
from src.generation.rag_service_phase06g6 import Phase06G6DeliveryService
from src.retrieval.bm25_hybrid import BM25Index, rrf_fuse
from src.retrieval.rag_index import CanonicalFaissRetriever

MODELS = {
    "M2_E5S": ("multilingual_e5_small", 384, "artifacts/versions/indexes_v1.1.0_candidate/multilingual_e5_small.faiss"),
    "M3_E5B": ("multilingual_e5_base", 768, "artifacts/versions/indexes_v1.1.0_candidate/multilingual_e5_base.faiss"),
    "M4_BGE": ("bge_m3", 1024, "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss"),
}
RRF_KS = (10, 30, 60)
CONDITIONS = ("llm_only", "rag_baseline", "rag_guarded")
FORBIDDEN = {"answerable", "expected_article_ids", "relevance_grades", "supporting_passages",
             "expected_answer", "expected_answer_elements", "reference_answer", "gold_answer",
             "candidate_article_ids", "annotation_status", "human_review_decision"}
RUNTIME_CONFIGS = (
    "configs/model_revisions.yaml", "configs/phase07_frozen_protocol.yaml",
    "configs/phase06g6_delivery_candidate.yaml", "configs/selected_retriever.yaml",
    "configs/selected_generator.yaml", "configs/operational_rag.yaml",
    "configs/rag_pipeline.yaml", "configs/legal_prompts.yaml", "configs/guardrails.yaml",
    "configs/corpus_scope_phase06g6.yaml", "configs/document_attribution_aliases.yaml",
    "configs/phase06g6_publication_policy.yaml",
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _lines(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in raw.decode("utf-8-sig", errors="strict").splitlines() if line.strip()]


def _check_bundle(archive: zipfile.ZipFile, expected_mode: str) -> tuple[dict[str, Any], dict[str, bytes]]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Input ZIP contains duplicate member names")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError(f"Unsafe ZIP member path: {name}")
    if "bundle_manifest.json" not in names:
        raise ValueError("Missing bundle_manifest.json")
    manifest = json.loads(archive.read("bundle_manifest.json").decode("utf-8-sig"))
    if manifest.get("bundle_type") != "legalmind_phase07_input" or manifest.get("mode") != expected_mode:
        raise ValueError("Input bundle type/mode mismatch")
    if any(manifest.get(key) is not False for key in ("annotations_included", "judgments_included", "expected_articles_included", "labels_sent_to_colab")):
        raise ValueError("Input bundle manifest reports labels or references")
    payload = {name: archive.read(name) for name in names if name != "bundle_manifest.json"}
    if set(payload) != set(manifest.get("files", {})):
        raise ValueError("Input bundle member list differs from manifest")
    for name, raw in payload.items():
        item = manifest["files"].get(name, {})
        if item.get("size_bytes") != len(raw) or item.get("sha256") != _sha(raw):
            raise ValueError(f"Input bundle integrity mismatch: {name}")
    questions = _lines(payload["questions.jsonl"])
    if len(questions) != int(manifest["question_count"]):
        raise ValueError("Question count differs from manifest")
    seen = set()
    for row in questions:
        if FORBIDDEN.intersection(row):
            raise ValueError("A label/reference field is present in questions.jsonl")
        qid = str(row.get("question_id", ""))
        if not qid or qid in seen or not str(row.get("question", "")).strip():
            raise ValueError("Question ID/text missing or duplicate")
        seen.add(qid)
        if row.get("split") != manifest.get("selected_split"):
            raise ValueError("Question split differs from bundle manifest")
    return manifest, payload


class _PreflightEncoder:
    """Metadata-only encoder descriptor used before any model is loaded."""
    def __init__(self, config: dict[str, Any]):
        retriever = config["retriever"]
        self.model_id = retriever["model_id"]
        self.revision = retriever["revision"]
        self.dimension = int(retriever["dimension"])


def validate_extracted_bundle(root: str | Path, payload: dict[str, bytes]):
    """Validate extracted files and construct the delivery service before models.

    The explicit root is the extraction root; no path falls back to the source
    checkout. This catches missing ZIP members and incomplete extraction before
    a Colab model download or load can begin.
    """
    root = Path(root).resolve()
    candidate_name = "configs/phase06g6_delivery_candidate.yaml"
    if candidate_name not in payload:
        raise FileNotFoundError(f"Bundle payload is missing {candidate_name}")
    candidate = yaml.safe_load(payload[candidate_name].decode("utf-8-sig"))
    missing_configs = [name for name in RUNTIME_CONFIGS if name not in payload]
    if missing_configs:
        raise FileNotFoundError("Bundle is missing runtime configurations: " + ", ".join(missing_configs))
    config_mismatches = []
    for relative in RUNTIME_CONFIGS:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Runtime config path escapes extracted bundle root: {relative}")
        if not path.is_file():
            config_mismatches.append(f"not extracted: {relative}")
        elif path.read_bytes() != payload[relative]:
            config_mismatches.append(f"ZIP/disk bytes differ: {relative}")
    if config_mismatches:
        raise ValueError("Runtime configuration extraction mismatch: " + "; ".join(config_mismatches))
    references = candidate.get("integrity", {})
    declared = [*references.get("files", []), *references.get("modules", [])]
    missing_payload = sorted({str(item.get("path", "")) for item in declared
                              if not item.get("path") or item["path"] not in payload})
    if missing_payload:
        raise FileNotFoundError(
            "Bundle ZIP is missing candidate-declared files (before model loading): "
            + ", ".join(missing_payload))
    missing_disk, mismatches = [], []
    for item in declared:
        relative = str(item["path"])
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Candidate path escapes extracted bundle root: {relative}")
        if not path.is_file():
            missing_disk.append(relative)
            continue
        disk_raw = path.read_bytes()
        bundle_raw = payload[relative]
        if disk_raw != bundle_raw:
            mismatches.append(relative)
        expected = str(item.get("sha256", "")).lower()
        if len(expected) != 64 or _sha(bundle_raw) != expected:
            mismatches.append(f"{relative} (candidate SHA mismatch)")
    if missing_disk or mismatches:
        details = []
        if missing_disk:
            details.append("not extracted: " + ", ".join(sorted(set(missing_disk))))
        if mismatches:
            details.append("payload/disk/hash mismatch: " + ", ".join(sorted(set(mismatches))))
        raise ValueError("Extracted bundle preflight failed: " + "; ".join(details))

    scope_name = str(candidate["guardrails"]["scope_policy"])
    aliases_name = str(candidate["guardrails"]["attribution_aliases"])
    if scope_name not in payload or aliases_name not in payload:
        raise FileNotFoundError("Bundle is missing scope or attribution configuration")
    scope = yaml.safe_load(payload[scope_name].decode("utf-8-sig"))
    aliases = yaml.safe_load(payload[aliases_name].decode("utf-8-sig"))
    # from_config performs the candidate's full SHA and runtime checks. The
    # descriptor is metadata only and cannot load an encoder/model.
    return Phase06G6DeliveryService.from_config(
        root / candidate_name, retriever=None, encoder=_PreflightEncoder(candidate),
        generator=None, scope_config=scope, alias_config=aliases)


def _encode_queries(model_id: str, revision: str, prefix: str, questions: list[dict[str, Any]], dimension: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch
    from sentence_transformers import SentenceTransformer
    start_load = time.perf_counter()
    model = SentenceTransformer(model_id, revision=revision, device="cuda", trust_remote_code=True)
    load_ms = (time.perf_counter() - start_load) * 1000
    vectors: dict[str, np.ndarray] = {}
    timings: dict[str, Any] = {"model_id": model_id, "revision": revision, "dimension": dimension,
                               "load_ms": load_ms, "encode_ms_by_question": {}, "input_tokens_by_question": {}}
    try:
        tokenizer = model.tokenizer
        max_len = int(model.max_seq_length)
        for question in questions:
            qid, text = question["question_id"], str(question["question"]).strip()
            formatted = f"{prefix}{text}" if prefix else text
            token_ids = tokenizer.encode(formatted, add_special_tokens=True, truncation=False)
            if len(token_ids) > max_len:
                raise ValueError(f"Tokenizer input exceeds model max_seq_length for {qid}: {len(token_ids)} > {max_len}")
            start = time.perf_counter()
            vector = model.encode([formatted], normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False)[0]
            elapsed = (time.perf_counter() - start) * 1000
            vector = np.asarray(vector, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector.astype(np.float64)))
            if vector.size != dimension or not np.isfinite(vector).all() or norm <= 1e-12 or abs(norm - 1.0) > 1e-5:
                raise ValueError(f"Invalid query vector for {qid}: shape={vector.shape}, norm={norm}")
            vectors[qid] = np.ascontiguousarray(vector)
            timings["encode_ms_by_question"][qid] = elapsed
            timings["input_tokens_by_question"][qid] = len(token_ids)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return vectors, timings


def _dense_parent_ranking(index, vector: np.ndarray, mapping: list[dict[str, Any]], top_n: int | None = None):
    start = time.perf_counter()
    scores, rows = index.search(np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32), index.ntotal)
    latency = (time.perf_counter() - start) * 1000
    seen = set()
    results = []
    for score, position in zip(scores[0], rows[0]):
        if int(position) < 0:
            continue
        parent = str(mapping[int(position)]["parent_article_id"])
        if parent in seen:
            continue
        seen.add(parent)
        results.append({"article_id": parent, "score": float(score), "rank": len(results) + 1})
        if top_n is not None and len(results) == top_n:
            break
    return results, latency


class _FrozenVectorEncoder:
    def __init__(self, vectors_by_question_text: dict[str, np.ndarray], model_id: str, revision: str, dimension: int):
        self.vectors = {str(question).strip(): np.asarray(vector, dtype=np.float32).reshape(-1)
                        for question, vector in vectors_by_question_text.items()}
        self.model_id, self.revision, self.dimension = model_id, revision, int(dimension)

    def encode(self, question: str) -> np.ndarray:
        key = str(question).strip()
        if key not in self.vectors:
            raise KeyError(f"No precomputed BGE-M3 vector for question text: {key!r}")
        return self.vectors[key]


def _apply_rag_baseline_result(record: dict[str, Any], result: dict[str, Any]) -> None:
    """Copy the real pipeline outcome without turning failures into blocks."""
    raw = result.get("answer")
    attempted = bool(result.get("generation_attempted"))
    error = result.get("error")
    status = str(result.get("status") or "unknown")
    record.update({
        "pipeline_status": status,
        "generation_attempted": attempted,
        "generation_succeeded": bool(raw and str(raw).strip()),
        "raw_response": raw,
        "published_response": raw if raw and str(raw).strip() else None,
        "publication_allowed": bool(raw and str(raw).strip()),
        "truncated": bool(result.get("truncated")),
        "token_counts": result.get("token_counts", {"input": None, "output": None}),
        "latency_ms": {**record.get("latency_ms", {}), **result.get("latency_ms", {})},
        "retrieved_passages": result.get("retrieved_passages", []),
        "included_articles": result.get("included_articles", []),
        "excluded_passages": result.get("excluded_passages", []),
        "citations": result.get("citations", []),
        "citation_audit": result.get("citation_audit"),
        "citation_audit_status": "structural_summary_only" if result.get("citation_audit") else None,
        "decision": "rag_baseline_raw_unverified" if attempted and not error else status,
        "reason_codes": ([status] if error or status.endswith("_error") else []),
        "error": error,
    })


def _condition_generation_status(record: dict[str, Any]) -> str:
    pipeline_status = str(record.get("pipeline_status") or "")
    if record.get("error") or pipeline_status.endswith("_error"):
        return "error"
    if record.get("generation_succeeded"):
        return "success"
    if record.get("generation_attempted"):
        return "empty_response"
    return "blocked_before_generation"


def _collect_generation_error(errors: list[dict[str, Any]], record: dict[str, Any]) -> None:
    error = record.get("error")
    if error:
        errors.append({"question_id": record.get("question_id"),
                       "condition": record.get("condition"), "error": error})


def _smoke_condition_failures(generation_rows: list[dict[str, Any]],
                              generation_errors: list[dict[str, Any]], run_mode: str) -> list[dict[str, Any]]:
    if run_mode != "dev_smoke":
        return []
    failures = []
    for row in generation_rows:
        if not row.get("generation_attempted") or not row.get("generation_succeeded") or row.get("error"):
            failures.append({"question_id": row.get("question_id"), "condition": row.get("condition"),
                "generation_status": row.get("generation_status"), "pipeline_status": row.get("pipeline_status"),
                "error": row.get("error")})
    if generation_errors and not failures:
        failures.extend({"question_id": row.get("question_id"), "condition": row.get("condition"),
                         "generation_status": "error", "error": row.get("error")}
                        for row in generation_errors)
    return failures


def _record_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_phase07(input_bundle: str | Path, output_zip: str | Path, *, run_mode: str,
                confirm_final_test: bool = False) -> dict[str, Any]:
    """Run a synthetic smoke or explicitly gated final test; checkpoints each record."""
    if run_mode not in {"dev_smoke", "final_test"}:
        raise ValueError("run_mode must be dev_smoke or final_test")
    if run_mode == "final_test" and not confirm_final_test:
        raise ValueError("Final test execution requires confirm_final_test=True")
    input_bundle, output_zip = Path(input_bundle), Path(output_zip)
    if output_zip.exists():
        with zipfile.ZipFile(output_zip) as existing:
            old_manifest = json.loads(existing.read("run_manifest.json").decode("utf-8-sig"))
        if old_manifest.get("input_bundle_sha256") != _sha(input_bundle.read_bytes()):
            raise ValueError("Existing output belongs to a different input bundle; refusing overwrite")
        return {**old_manifest, "resume_status": "output_already_exported"}
    with zipfile.ZipFile(input_bundle) as archive:
        manifest, payload = _check_bundle(archive, run_mode)
    selected_split = "test" if run_mode == "final_test" else "dev_smoke"
    if manifest.get("selected_split") != selected_split:
        raise ValueError("Run mode and selected split mismatch")
    questions = _lines(payload["questions.jsonl"])
    # Resolve the root from the imported bundle module, not an assumed notebook
    # working directory. The module itself must have been imported from the
    # extracted bundle tree.
    root = Path(__file__).resolve().parents[2]
    guard_service = validate_extracted_bundle(root, payload)
    revisions = yaml.safe_load(payload["configs/model_revisions.yaml"].decode("utf-8"))["model_revisions"]["models"]
    protocol = yaml.safe_load(payload["configs/phase07_frozen_protocol.yaml"].decode("utf-8"))
    if protocol.get("protocol_id") != "legalmind_phase07_final_evaluation_v1":
        raise ValueError("Unexpected frozen protocol ID")
    chunks = _lines(payload["artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl"])
    articles = _lines(payload["artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl"])
    mapping = _lines(payload["artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl"])
    if len(chunks) != 1999 or len(mapping) != 1999 or len(articles) != 1944:
        raise ValueError("Frozen corpus counts do not match candidate dataset")
    index_manifest = json.loads(payload["artifacts/versions/indexes_v1.1.0_candidate/faiss_index_manifest.json"].decode("utf-8-sig"))
    embedding_manifest = json.loads(payload["artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json"].decode("utf-8-sig"))
    if _sha(payload["artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl"]) != index_manifest.get("mapping_sha256"):
        raise ValueError("Bundled FAISS mapping SHA differs from index manifest")
    if index_manifest.get("dataset_version") != "1.1.0-candidate" or int(index_manifest.get("chunk_count", -1)) != 1999:
        raise ValueError("Bundled FAISS manifest dataset/count mismatch")
    if (embedding_manifest.get("dataset_version") != "1.1.0-candidate"
            or int(embedding_manifest.get("article_count", -1)) != 1944
            or int(embedding_manifest.get("chunk_count", -1)) != 1999):
        raise ValueError("Bundled embedding manifest dataset/count mismatch")
    if any(row.get("document_id") == "CON_LAW_31_08" or row.get("legal_domain") == "consumer_protection" for row in articles):
        raise ValueError("OCR-excluded consumer-protection article found in eligible inventory")

    # Deserialize/check all indexes and protocol bindings before Sentence
    # Transformers is asked to download or load any model.
    indices = {method: faiss.deserialize_index(np.frombuffer(payload[path], dtype=np.uint8))
               for method, (_, _, path) in MODELS.items()}
    if any(index.ntotal != 1999 or index.d != dim for index, (_, dim, _) in zip(indices.values(), MODELS.values())):
        raise ValueError("FAISS index dimensions/counts differ from frozen manifest")
    index_keys = {"M2_E5S": "multilingual_e5_small", "M3_E5B": "multilingual_e5_base", "M4_BGE": "bge_m3"}
    frozen_methods = {item["id"]: item for item in protocol["retrieval"]["methods"]}
    for method_id, (index_key, dimension, path) in MODELS.items():
        item = index_manifest.get("indexes", {}).get(index_key, {})
        method = frozen_methods.get(method_id, {})
        if (item.get("sha256") != _sha(payload[path]) or int(item.get("dimension", -1)) != dimension
                or int(item.get("ntotal", -1)) != 1999 or item.get("model_revision") != method.get("revision")
                or int(method.get("dimension", -1)) != dimension):
            raise ValueError(f"Bundled FAISS index does not match frozen manifest/protocol: {method_id}")
        revision_cfg = revisions[index_key]
        if (revision_cfg.get("model_id") != method.get("model_id")
                or revision_cfg.get("commit_hash") != method.get("revision")
                or int(revision_cfg.get("dimension", -1)) != dimension):
            raise ValueError(f"Embedding revision config differs from protocol/index before model loading: {method_id}")

    candidate_cfg = yaml.safe_load(payload["configs/phase06g6_delivery_candidate.yaml"].decode("utf-8-sig"))
    generator_cfg = candidate_cfg["generator"]
    generation_protocol = protocol["generation"]
    if (generator_cfg.get("model_id"), generator_cfg.get("revision"), generator_cfg.get("precision"),
            generator_cfg.get("prompt_variant"), generator_cfg.get("prompt_sha256"),
            generator_cfg.get("max_new_tokens"), generator_cfg.get("input_budget_tokens"), generator_cfg.get("do_sample")) != (
            generation_protocol.get("model_id"), generation_protocol.get("revision"), generation_protocol.get("precision"),
            generation_protocol.get("prompt_variant"), generation_protocol.get("prompt_sha256"),
            generation_protocol.get("max_new_tokens"), generation_protocol.get("input_budget_tokens"), generation_protocol.get("do_sample")):
        raise ValueError("Candidate generator config differs from the frozen generation protocol")
    generator_revision = yaml.safe_load(payload["configs/selected_generator.yaml"].decode("utf-8-sig"))["selected_generator"]
    if (generator_revision.get("model_id"), generator_revision.get("revision")) != (
            generator_cfg.get("model_id"), generator_cfg.get("revision")):
        raise ValueError("Candidate generator differs from selected_generator.yaml before model loading")

    bge_cfg = revisions["bge_m3"]
    retriever = CanonicalFaissRetriever(indices["M4_BGE"], mapping, chunks, articles,
        model_id=bge_cfg["model_id"], model_revision=bge_cfg["commit_hash"], dimension=1024,
        dataset_version="1.1.0-candidate", max_parent_articles=5, max_passages_per_parent=2)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    work = output_zip.parent / (output_zip.stem + "_checkpoint")
    work.mkdir(parents=True, exist_ok=True)
    retrieval_path, generation_path = work / "phase07_retrieval_results.jsonl", work / "phase07_generation_results.jsonl"
    retrieval_seen = {(r["question_id"], r["method_id"]) for r in _lines(retrieval_path.read_bytes())} if retrieval_path.exists() else set()
    generation_seen = {(r["question_id"], r["condition"]) for r in _lines(generation_path.read_bytes())} if generation_path.exists() else set()

    dense_vectors: dict[str, dict[str, np.ndarray]] = {}
    runtime_encoders: dict[str, Any] = {}
    for method, (key, dim, _) in MODELS.items():
        cfg = revisions[key]
        prefix = str(cfg["prefixes"]["query"])
        vectors, timing = _encode_queries(cfg["model_id"], cfg["commit_hash"], prefix, questions, dim)
        dense_vectors[method] = vectors
        runtime_encoders[method] = timing

    bm25 = BM25Index(chunks, k1=1.5, b=0.75)
    bm25_times: dict[str, float] = {}
    bge_query_vectors = dense_vectors["M4_BGE"]
    for q in questions:
        qid = q["question_id"]
        start = time.perf_counter()
        bm_hits = bm25.search(q["question"], top_k=1999)
        bm_ms = (time.perf_counter() - start) * 1000
        bm_rank = [hit.parent_article_id for hit in bm_hits]
        bm25_times[qid] = bm_ms
        if (qid, "M1_BM25") not in retrieval_seen:
            _record_jsonl(retrieval_path, {"question_id": qid, "split": selected_split, "method_id": "M1_BM25",
                "ranked_articles": [{"article_id": x.parent_article_id, "score": x.score, "rank": i + 1} for i, x in enumerate(bm_hits[:10])],
                "latency_ms": {"query_encoding": None, "bm25_search": bm_ms, "dense_search": None, "rrf_fusion": None}})
        dense_rankings = {}
        for method, (key, _, path) in MODELS.items():
            ranked, dense_ms = _dense_parent_ranking(indices[method], dense_vectors[method][qid], mapping)
            dense_rankings[method] = [item["article_id"] for item in ranked]
            if (qid, method) not in retrieval_seen:
                _record_jsonl(retrieval_path, {"question_id": qid, "split": selected_split, "method_id": method,
                    "ranked_articles": ranked[:10],
                    "latency_ms": {"query_encoding": runtime_encoders[method]["encode_ms_by_question"][qid],
                                   "bm25_search": None, "dense_search": dense_ms, "rrf_fusion": None}})
            for k in RRF_KS:
                rrf_id = {"M2_E5S": "M5_RRF_E5S", "M3_E5B": "M6_RRF_E5B", "M4_BGE": "M7_RRF_BGE"}[method] + f"_k{k}"
                start_fuse = time.perf_counter()
                fused = rrf_fuse([bm_rank, dense_rankings[method]], k=k, top_k=1999)
                fuse_ms = (time.perf_counter() - start_fuse) * 1000
                if (qid, rrf_id) not in retrieval_seen:
                    _record_jsonl(retrieval_path, {"question_id": qid, "split": selected_split, "method_id": rrf_id,
                        "ranked_articles": [{"article_id": x.parent_article_id, "score": x.score, "rank": i + 1} for i, x in enumerate(fused[:10])],
                        "latency_ms": {"query_encoding": runtime_encoders[method]["encode_ms_by_question"][qid],
                                       "bm25_search": bm_ms, "dense_search": dense_ms, "rrf_fusion": fuse_ms,
                                       "hybrid_total": bm_ms + dense_ms + fuse_ms}})

    bge_vectors_by_question_text = {str(q["question"]).strip(): bge_query_vectors[q["question_id"]]
                                    for q in questions}
    if len(bge_vectors_by_question_text) != len(questions):
        raise ValueError("Duplicate question text prevents deterministic frozen-vector lookup")
    frozen_encoder = _FrozenVectorEncoder(bge_vectors_by_question_text, bge_cfg["model_id"], bge_cfg["commit_hash"], 1024)
    load_started = time.perf_counter()
    generator = QwenGenerator(generator_cfg["model_id"], generator_cfg["revision"], device="cuda",
        precision="fp16", max_new_tokens=512, system_prompt=generator_cfg["system"])
    model_load_ms = (time.perf_counter() - load_started) * 1000
    # The policy/config service was constructed during static preflight. Attach
    # the verified runtime components only after their creation.
    guard_service.retriever = retriever
    guard_service.encoder = frozen_encoder
    guard_service.generator = generator
    rag = RAGPipeline(retriever, frozen_encoder, generator, input_budget_tokens=2048, top_k=5, guardrail_engine=None)
    generation_errors = []
    try:
        for q_index, q in enumerate(questions):
            qid = q["question_id"]
            order = list(CONDITIONS[q_index % 3:] + CONDITIONS[:q_index % 3])
            for condition in order:
                if (qid, condition) in generation_seen:
                    continue
                record: dict[str, Any] = {"question_id": qid, "split": selected_split, "condition": condition,
                    "model_id": generator.model_id, "model_revision": generator.revision, "precision": "fp16",
                    "prompt_variant": "P0", "prompt_sha256": candidate_cfg["generator"]["prompt_sha256"],
                    "generation_parameters": {"do_sample": False, "max_new_tokens": 512, "input_budget_tokens": 2048},
                    "generation_attempted": False, "generation_succeeded": False, "raw_response": None,
                    "published_response": None, "publication_allowed": False, "finish_reason": None,
                    "truncated": False, "token_counts": {"input": None, "output": None},
                    "latency_ms": {"model_load": model_load_ms if q_index == 0 and condition == order[0] else None,
                                   "query_encoding": (runtime_encoders["M4_BGE"]["encode_ms_by_question"][qid]
                                                      if condition != "llm_only" else None),
                                   "retrieval": None, "generation": None, "pipeline_total": None},
                    "retrieved_passages": [], "included_articles": [], "excluded_passages": [],
                    "citations": [], "citation_audit": None, "citation_audit_status": None,
                    "attribution": None, "decision": None, "reason_codes": [], "error": None}
                try:
                    if condition == "llm_only":
                        generated = generator.generate(q["question"], "")
                        raw = str(generated.get("text", ""))
                        record.update({"generation_attempted": True, "generation_succeeded": bool(raw.strip()),
                            "raw_response": raw, "published_response": raw if raw.strip() else None,
                            "publication_allowed": bool(raw.strip()), "truncated": bool(generated.get("truncated")),
                            "token_counts": {"input": generator.count_input_tokens(q["question"], ""),
                                             "output": generated.get("output_tokens")},
                            "latency_ms": {**record["latency_ms"], "generation": generated.get("generation_ms")},
                            "decision": "llm_only_raw_unverified"})
                    elif condition == "rag_baseline":
                        pipeline_started = time.perf_counter()
                        result = rag.run(q["question"])
                        actual_query_encode_ms = record["latency_ms"]["query_encoding"]
                        _apply_rag_baseline_result(record, result)
                        baseline_latencies = {**record["latency_ms"], **result.get("latency_ms", {})}
                        baseline_latencies["query_encoding"] = actual_query_encode_ms
                        baseline_latencies["pipeline_total"] = (time.perf_counter() - pipeline_started) * 1000
                        record["latency_ms"] = baseline_latencies
                    else:
                        result = guard_service.run(q["question"])
                        audit, public = result["audit"], result["public"]
                        publication = audit["publication"]
                        guarded_latencies = {**record["latency_ms"], **audit["latency_ms"]}
                        guarded_latencies["query_encoding"] = record["latency_ms"]["query_encoding"]
                        record.update({"generation_attempted": audit["generation_attempted"],
                            "generation_succeeded": bool(audit["raw_response"] and str(audit["raw_response"]).strip()),
                            "raw_response": audit["raw_response"], "published_response": public["answer"],
                            "publication_allowed": public["publication_allowed"], "finish_reason": publication.get("finish_reason"),
                            "truncated": audit["truncated"], "token_counts": audit["token_counts"],
                            "latency_ms": guarded_latencies,
                            "retrieved_passages": audit["retrieved_passages"],
                            "included_articles": audit["included_articles"], "excluded_passages": audit["excluded_passages"],
                            "citations": public["citations"], "citation_audit": audit["citation_audit"],
                            "citation_audit_status": (audit.get("citation_audit") or {}).get("status"),
                            "attribution": audit["attribution"],
                            "decision": publication["decision"], "reason_codes": publication["reason_codes"],
                            "pipeline_status": audit.get("pipeline_status"), "error": audit.get("error")})
                    record["generation_status"] = _condition_generation_status(record)
                    _collect_generation_error(generation_errors, record)
                except Exception as exc:
                    record["generation_status"] = "error"
                    record["error"] = {"class": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
                    record["pipeline_status"] = "runner_error"
                    record["reason_codes"] = ["runner_error"]
                    _collect_generation_error(generation_errors, record)
                _record_jsonl(generation_path, record)
                generation_seen.add((qid, condition))
    finally:
        generator.close()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    retrieval_rows = _lines(retrieval_path.read_bytes()) if retrieval_path.exists() else []
    generation_rows = _lines(generation_path.read_bytes()) if generation_path.exists() else []
    # Rebuild from durable checkpoints so errors from an earlier interrupted
    # invocation remain visible in the final runtime manifest on resume.
    generation_errors = [{"question_id": row.get("question_id"), "condition": row.get("condition"),
                          "error": row["error"]} for row in generation_rows if row.get("error")]
    expected_retrieval, expected_generation = len(questions) * 13, len(questions) * 3
    if len(retrieval_rows) != expected_retrieval or len(generation_rows) != expected_generation:
        raise ValueError(f"Incomplete checkpoint inventory: retrieval={len(retrieval_rows)}/{expected_retrieval}; generation={len(generation_rows)}/{expected_generation}")
    grouped_generation: dict[str, dict[str, dict[str, Any]]] = {}
    for row in generation_rows:
        grouped_generation.setdefault(row["question_id"], {})[row["condition"]] = row
    for qid, by_condition in grouped_generation.items():
        baseline_passages = by_condition["rag_baseline"].get("retrieved_passages", [])
        guarded_passages = by_condition["rag_guarded"].get("retrieved_passages", [])
        guard_decision = by_condition["rag_guarded"].get("decision")
        if guard_decision in {"out_of_scope", "clarification_required", "invalid_question"}:
            continue  # The recorded pre-check deliberately stopped before retrieval.
        if baseline_passages != guarded_passages:
            raise ValueError(f"Paired RAG conditions received different passage payloads for {qid}")
    runtime = {"python": __import__("platform").python_version(), "platform": __import__("platform").platform(),
               "torch": __import__("torch").__version__, "cuda": __import__("torch").version.cuda,
               "gpu_name": __import__("torch").cuda.get_device_name(0) if __import__("torch").cuda.is_available() else None,
               "packages": {name: __import__("importlib.metadata", fromlist=["version"]).version(name)
                   for name in ("transformers", "accelerate", "huggingface-hub", "tokenizers", "safetensors", "sentence-transformers", "faiss-cpu")},
               "model_load_ms": model_load_ms, "encoder_load_and_encode": runtime_encoders,
               "generation_errors": generation_errors}
    runtime_raw = (json.dumps(runtime, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    retrieval_raw = retrieval_path.read_bytes()
    generation_raw = generation_path.read_bytes()
    smoke_condition_failures = _smoke_condition_failures(generation_rows, generation_errors, run_mode)
    run_status = "failed" if smoke_condition_failures or generation_errors else "completed"
    output_manifest = {"schema_version": "1.0", "bundle_type": "legalmind_phase07_output",
        "input_bundle_sha256": _sha(input_bundle.read_bytes()), "selected_split": selected_split,
        "run_status": run_status, "smoke_passed": (run_status == "completed" if run_mode == "dev_smoke" else None),
        "smoke_condition_failures": smoke_condition_failures,
        "annotations_included": False, "labels_sent_to_colab": False,
        "test_records_included": selected_split == "test", "question_count": len(questions),
        "retrieval_record_count": len(retrieval_rows), "generation_record_count": len(generation_rows),
        "files": {"phase07_retrieval_results.jsonl": {"sha256": _sha(retrieval_raw)},
                  "phase07_generation_results.jsonl": {"sha256": _sha(generation_raw)},
                  "runtime_manifest.json": {"sha256": _sha(runtime_raw)}}}
    if output_zip.exists():
        raise FileExistsError(f"Refusing to overwrite output ZIP: {output_zip}")
    tmp_zip = output_zip.with_suffix(output_zip.suffix + ".tmp")
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("phase07_retrieval_results.jsonl", retrieval_raw)
            archive.writestr("phase07_generation_results.jsonl", generation_raw)
            archive.writestr("runtime_manifest.json", runtime_raw)
            archive.writestr("run_manifest.json", json.dumps(output_manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        os.replace(tmp_zip, output_zip)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    return output_manifest
