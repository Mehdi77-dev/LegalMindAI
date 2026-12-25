"""Strict validation helpers for the dev-only Colab generation pilot."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ALLOWED_MODELS = {
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
ALLOWED_CONDITIONS = {"llm_only", "rag", "rag_guardrails"}
OUTPUT_FILES = {"output_manifest.json", "results.jsonl", "environment.json"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_flat_zip_names(names: list[str] | set[str]) -> None:
    """Reject path traversal and nested entries; importer never extracts arbitrary paths."""
    for name in names:
        if not name or "\\" in name or name.startswith("/") or ":" in name:
            raise ValueError(f"Unsafe ZIP entry name: {name!r}")
        parts = name.split("/")
        if len(parts) != 1 or name in {".", ".."}:
            raise ValueError(f"Unsafe ZIP path: {name!r}")


def _load_zip_payload(raw: bytes) -> tuple[dict[str, bytes], dict[str, Any]]:
    try:
        with zipfile.ZipFile(__import__("io").BytesIO(raw)) as zf:
            names = zf.namelist()
            validate_flat_zip_names(names)
            if len(names) != len(set(names)) or set(names) != OUTPUT_FILES:
                raise ValueError("Unexpected files in generation output ZIP")
            payload = {name: zf.read(name) for name in names}
    except zipfile.BadZipFile as exc:
        raise ValueError("Generation output is not a valid ZIP") from exc
    try:
        manifest = json.loads(payload["output_manifest.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid output manifest JSON") from exc
    return payload, manifest


def _normalize_excluded_passages(row: dict[str, Any]) -> None:
    """Accept the two pilot export schemas without discarding source data.

    The Colab export may contain detailed ``excluded_passages`` records while
    the importer contract uses their ordered chunk IDs. Hash checks happen on
    the original ZIP payload before this in-memory compatibility normalization.
    """
    if "excluded_passages" not in row:
        return  # Legacy schema already carries excluded_passage_ids.

    passages = row["excluded_passages"]
    if not isinstance(passages, list):
        raise ValueError("excluded_passages must be a list")
    chunk_ids: list[str] = []
    for index, passage in enumerate(passages):
        if not isinstance(passage, dict):
            raise ValueError(f"excluded_passages[{index}] must be an object")
        chunk_id = passage.get("chunk_id")
        reason = passage.get("reason")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"excluded_passages[{index}].chunk_id must be a non-empty string")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"excluded_passages[{index}].reason must be a non-empty string")
        chunk_ids.append(chunk_id)
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("excluded_passages contains duplicate chunk_id values")

    if "excluded_passage_ids" in row:
        existing = row["excluded_passage_ids"]
        if not isinstance(existing, list) or any(not isinstance(value, str) for value in existing):
            raise ValueError("excluded_passage_ids must be a list of strings")
        if existing != chunk_ids:
            raise ValueError("excluded_passage_ids contradicts excluded_passages chunk_id order")
    else:
        row["excluded_passage_ids"] = chunk_ids


def validate_output_bundle(raw: bytes, allowed_question_ids: set[str], allowed_articles_by_question: dict[str, set[str]] | None = None) -> tuple[dict[str, bytes], dict[str, Any], list[dict[str, Any]]]:
    payload, manifest = _load_zip_payload(raw)
    if manifest.get("schema_version") != "1.0" or manifest.get("mode") != "llm_generation_pilot_dev":
        raise ValueError("Unsupported output manifest schema or mode")
    if manifest.get("test_questions_included") is not False:
        raise ValueError("Output manifest does not certify dev-only content")
    if manifest.get("question_ids") is None:
        raise ValueError("Missing question_ids in output manifest")
    qids = manifest["question_ids"]
    if not isinstance(qids, list) or not qids or any(not isinstance(qid, str) for qid in qids) or len(qids) != len(set(qids)) or not set(qids) <= allowed_question_ids:
        raise ValueError("Output question IDs are duplicated, empty, or outside the prepared dev pilot")
    models = manifest.get("models")
    conditions = manifest.get("conditions")
    if not isinstance(models, dict) or not models or not isinstance(conditions, list) or set(conditions) != ALLOWED_CONDITIONS:
        raise ValueError("Missing/invalid model or condition inventory")
    if any(model not in ALLOWED_MODELS or revision != ALLOWED_MODELS[model] for model, revision in models.items()):
        raise ValueError("Manifest contains an unapproved model revision")
    files = manifest.get("files", {})
    if set(files) != {"results.jsonl", "environment.json"}:
        raise ValueError("Output manifest file inventory mismatch")
    for name, info in files.items():
        data = payload[name]
        if info.get("size_bytes") != len(data) or info.get("sha256") != sha256_bytes(data):
            raise ValueError(f"SHA-256/size mismatch for {name}")
    try:
        rows = [json.loads(line) for line in payload["results.jsonl"].decode("utf-8").splitlines() if line.strip()]
        json.loads(payload["environment.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid results.jsonl") from exc
    if not rows:
        raise ValueError("No generation result rows")
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each result row must be a JSON object")
        _normalize_excluded_passages(row)
        required = {"question_id", "model_id", "model_revision", "condition", "generated_text", "retrieved_articles", "context_article_ids_used", "excluded_passage_ids", "input_tokens", "output_tokens", "model_load_seconds", "generation_seconds", "tokens_per_second", "gpu_peak_allocated_bytes", "error"}
        if not required <= row.keys():
            raise ValueError(f"Missing result fields: {sorted(required - row.keys())}")
        if row["question_id"] not in set(qids):
            raise ValueError(f"Result question was not listed in manifest: {row['question_id']}")
        model = row["model_id"]
        if model not in ALLOWED_MODELS or row["model_revision"] != ALLOWED_MODELS[model]:
            raise ValueError(f"Unapproved model ID/revision: {model} {row['model_revision']}")
        if row["condition"] not in ALLOWED_CONDITIONS:
            raise ValueError(f"Unsupported experimental condition: {row['condition']}")
        if not isinstance(row["generated_text"], str) or not isinstance(row["retrieved_articles"], list) or not isinstance(row["context_article_ids_used"], list) or not isinstance(row["excluded_passage_ids"], list):
            raise ValueError("Invalid generated text or retrieved_articles type")
        if any(not isinstance(value, str) or not value for value in row["excluded_passage_ids"]) or len(row["excluded_passage_ids"]) != len(set(row["excluded_passage_ids"])):
            raise ValueError("Invalid or duplicate excluded_passage_ids")
        if row["condition"] == "llm_only" and row["retrieved_articles"]:
            raise ValueError("LLM-only result must not contain retrieved articles")
        article_ids = [a.get("article_id") for a in row["retrieved_articles"] if isinstance(a, dict)]
        if len(article_ids) != len(row["retrieved_articles"]) or any(not isinstance(aid, str) for aid in article_ids) or len(article_ids) != len(set(article_ids)):
            raise ValueError("Malformed or duplicate retrieved article metadata")
        used = row["context_article_ids_used"]
        if any(not isinstance(aid, str) for aid in used) or len(used) != len(set(used)):
            raise ValueError("Malformed context article IDs")
        if allowed_articles_by_question is not None:
            permitted = allowed_articles_by_question.get(row["question_id"], set())
            if not set(article_ids) <= permitted or not set(used) <= permitted:
                raise ValueError("Output includes an article absent from the prepared eligible context")
        if row["condition"] == "llm_only" and used:
            raise ValueError("LLM-only condition must not receive context articles")
        key = (row["question_id"], model, row["condition"])
        if key in seen:
            raise ValueError(f"Duplicate result row: {key}")
        seen.add(key)
        for field in ("input_tokens", "output_tokens"):
            if not isinstance(row[field], int) or row[field] < 0:
                raise ValueError(f"Invalid {field}")
        for field in ("model_load_seconds", "generation_seconds", "tokens_per_second"):
            val = row[field]
            if val is not None and (not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0):
                raise ValueError(f"Invalid {field}")
        peak = row["gpu_peak_allocated_bytes"]
        if peak is not None and (not isinstance(peak, int) or peak < 0):
            raise ValueError("Invalid GPU peak memory")
        if row["error"] is not None and not isinstance(row["error"], str):
            raise ValueError("Invalid error field")
    expected = {(qid, model, condition) for qid in qids for model in models for condition in conditions}
    if seen != expected:
        raise ValueError(f"Result matrix incomplete or contains extra rows: expected {len(expected)}, observed {len(seen)}")
    return payload, manifest, rows


def import_output_bundle(raw: bytes, allowed_question_ids: set[str], output_root: Path, allowed_articles_by_question: dict[str, set[str]] | None = None) -> tuple[str, Path]:
    payload, manifest, _ = validate_output_bundle(raw, allowed_question_ids, allowed_articles_by_question)
    digest = sha256_bytes(raw)
    target = output_root / digest
    if target.exists():
        for name in OUTPUT_FILES:
            path = target / name
            if not path.is_file() or path.read_bytes() != payload[name]:
                raise ValueError("Existing import differs from the same bundle hash")
        return "already_imported", target
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".llm-pilot-import-", dir=output_root))
    try:
        for name in OUTPUT_FILES:
            (staging / name).write_bytes(payload[name])
        (staging / "import_record.json").write_text(json.dumps({"bundle_sha256": digest, "question_count": len(manifest["question_ids"])}, indent=2), encoding="utf-8")
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return "imported", target
