import io
import json
import zipfile

import pytest

from src.generation.llm_pilot_io import (
    ALLOWED_MODELS,
    import_output_bundle,
    sha256_bytes,
    validate_flat_zip_names,
    validate_output_bundle,
)


def make_bundle(question_ids=("EV_001",)):
    base = {
        "question_id": question_ids[0],
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_revision": ALLOWED_MODELS["Qwen/Qwen2.5-1.5B-Instruct"],
        "generated_text": "Réponse générée.",
        "retrieved_articles": [],
        "context_article_ids_used": [],
        "excluded_passage_ids": [],
        "input_tokens": 200,
        "output_tokens": 20,
        "model_load_seconds": 4.0,
        "generation_seconds": 0.5,
        "tokens_per_second": 40.0,
        "gpu_peak_allocated_bytes": 1024,
        "error": None,
    }
    rows = []
    for condition in ("llm_only", "rag", "rag_guardrails"):
        row = dict(base, condition=condition)
        if condition != "llm_only":
            row["retrieved_articles"] = [{"article_id": "LAB_LAW_65_99_ART_0014"}]
            row["context_article_ids_used"] = ["LAB_LAW_65_99_ART_0014"]
        rows.append(row)
    results = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode()
    environment = b'{"python":"3.x"}'
    manifest = {
        "schema_version": "1.0",
        "mode": "llm_generation_pilot_dev",
        "test_questions_included": False,
        "question_ids": list(question_ids),
        "models": {"Qwen/Qwen2.5-1.5B-Instruct": ALLOWED_MODELS["Qwen/Qwen2.5-1.5B-Instruct"]},
        "conditions": ["llm_only", "rag", "rag_guardrails"],
        "files": {
            "results.jsonl": {"size_bytes": len(results), "sha256": sha256_bytes(results)},
            "environment.json": {"size_bytes": len(environment), "sha256": sha256_bytes(environment)},
        },
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("output_manifest.json", json.dumps(manifest))
        zf.writestr("results.jsonl", results)
        zf.writestr("environment.json", environment)
    return out.getvalue()


def test_flat_zip_rejects_zip_slip_and_nested_names():
    with pytest.raises(ValueError):
        validate_flat_zip_names({"../escape.txt"})
    with pytest.raises(ValueError):
        validate_flat_zip_names({"folder/file.txt"})


def test_valid_dev_bundle_is_accepted_and_test_id_rejected():
    _, manifest, rows = validate_output_bundle(make_bundle(), {"EV_001", "EV_031"})
    assert manifest["test_questions_included"] is False
    assert rows[0]["question_id"] == "EV_001"
    with pytest.raises(ValueError, match="outside the prepared dev pilot"):
        validate_output_bundle(make_bundle(("EV_073",)), {"EV_001", "EV_031"})


def test_wrong_model_revision_is_rejected():
    raw = make_bundle()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        payload = {n: zf.read(n) for n in zf.namelist()}
    rows = [json.loads(line) for line in payload["results.jsonl"].decode().splitlines()]
    rows[0]["model_revision"] = "main"
    payload["results.jsonl"] = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    manifest = json.loads(payload["output_manifest.json"])
    manifest["files"]["results.jsonl"] = {"size_bytes": len(payload["results.jsonl"]), "sha256": sha256_bytes(payload["results.jsonl"])}
    payload["output_manifest.json"] = json.dumps(manifest).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for name, data in payload.items():
            zf.writestr(name, data)
    with pytest.raises(ValueError, match="Unapproved model ID/revision"):
        validate_output_bundle(out.getvalue(), {"EV_001"})


def _bundle_with_exclusion_format(*, detailed=None, ids=None):
    raw = make_bundle()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        payload = {name: zf.read(name) for name in zf.namelist()}
    rows = [json.loads(line) for line in payload["results.jsonl"].decode().splitlines()]
    for row in rows:
        row.pop("excluded_passage_ids", None)
        if detailed is not None:
            row["excluded_passages"] = detailed
        if ids is not None:
            row["excluded_passage_ids"] = ids
    payload["results.jsonl"] = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
    manifest = json.loads(payload["output_manifest.json"])
    manifest["files"]["results.jsonl"] = {
        "size_bytes": len(payload["results.jsonl"]),
        "sha256": sha256_bytes(payload["results.jsonl"]),
    }
    payload["output_manifest.json"] = json.dumps(manifest).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for name, data in payload.items():
            zf.writestr(name, data)
    return out.getvalue()


def test_detailed_exclusions_are_normalized_and_preserved():
    detailed = [
        {"chunk_id": "CHUNK_1", "reason": "whole passage exceeds budget"},
        {"chunk_id": "CHUNK_2", "reason": "context limit"},
    ]
    _, _, rows = validate_output_bundle(
        _bundle_with_exclusion_format(detailed=detailed), {"EV_001"}
    )
    assert rows[0]["excluded_passage_ids"] == ["CHUNK_1", "CHUNK_2"]
    assert rows[0]["excluded_passages"] == detailed


def test_legacy_excluded_passage_ids_format_remains_supported():
    _, _, rows = validate_output_bundle(
        _bundle_with_exclusion_format(ids=["CHUNK_OLD"]), {"EV_001"}
    )
    assert rows[0]["excluded_passage_ids"] == ["CHUNK_OLD"]
    assert "excluded_passages" not in rows[0]


@pytest.mark.parametrize(
    "detailed,ids",
    [
        ([{"chunk_id": "CHUNK_1", "reason": "budget"}], ["OTHER"]),
        ([{"chunk_id": "CHUNK_1"}], None),
        ([{"chunk_id": "", "reason": "budget"}], None),
        ([{"chunk_id": "CHUNK_1", "reason": "budget"}] * 2, None),
        ("not-a-list", None),
    ],
)
def test_invalid_or_contradictory_exclusion_formats_are_rejected(detailed, ids):
    with pytest.raises(ValueError, match="excluded_passage"):
        validate_output_bundle(
            _bundle_with_exclusion_format(detailed=detailed, ids=ids), {"EV_001"}
        )


def test_original_payload_hash_is_checked_before_normalization():
    raw = _bundle_with_exclusion_format(
        detailed=[{"chunk_id": "CHUNK_1", "reason": "budget"}]
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        payload = {name: zf.read(name) for name in zf.namelist()}
    payload["results.jsonl"] += b" "
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for name, data in payload.items():
            zf.writestr(name, data)
    with pytest.raises(ValueError, match="SHA-256/size mismatch for results.jsonl"):
        validate_output_bundle(out.getvalue(), {"EV_001"})


def test_import_is_idempotent(tmp_path):
    raw = make_bundle()
    status1, path1 = import_output_bundle(raw, {"EV_001"}, tmp_path)
    status2, path2 = import_output_bundle(raw, {"EV_001"}, tmp_path)
    assert status1 == "imported"
    assert status2 == "already_imported"
    assert path1 == path2
