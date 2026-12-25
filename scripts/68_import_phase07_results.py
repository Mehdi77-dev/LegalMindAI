"""Secure/idempotent importer for Phase 7 Colab output bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_KEYS = {
    "answerable", "expected_article_ids", "candidate_article_ids", "relevance_grades",
    "supporting_passages", "expected_answer", "expected_answer_elements", "reference_answer",
    "gold_answer", "human_review_decision", "annotation_status",
}
RESULT_MEMBERS = {"phase07_retrieval_results.jsonl", "phase07_generation_results.jsonl", "runtime_manifest.json"}
METHOD_IDS = {
    "M1_BM25", "M2_E5S", "M3_E5B", "M4_BGE",
    *(f"M5_RRF_E5S_k{k}" for k in (10, 30, 60)),
    *(f"M6_RRF_E5B_k{k}" for k in (10, 30, 60)),
    *(f"M7_RRF_BGE_k{k}" for k in (10, 30, 60)),
}
CONDITION_IDS = {"llm_only", "rag_baseline", "rag_guarded"}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _safe(name: str) -> None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"Unsafe ZIP member: {name}")


def _walk_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def import_bundle(output_zip: Path, input_zip: Path, *, allow_final_test: bool = False,
                  destination_root: Path | None = None) -> tuple[str, Path]:
    output_zip, input_zip = output_zip.resolve(), input_zip.resolve()
    output_raw = output_zip.read_bytes()
    input_raw = input_zip.read_bytes()
    input_sha = sha(input_raw)
    with zipfile.ZipFile(input_zip) as input_archive:
        input_names = input_archive.namelist()
        if len(input_names) != len(set(input_names)):
            raise ValueError("Duplicate input ZIP member names")
        for name in input_names:
            _safe(name)
        if "bundle_manifest.json" not in input_names or "questions.jsonl" not in input_names:
            raise ValueError("Input bundle is missing its manifest or question inventory")
        input_manifest = json.loads(input_archive.read("bundle_manifest.json").decode("utf-8-sig"))
        if input_manifest.get("bundle_type") != "legalmind_phase07_input":
            raise ValueError("Unsupported input bundle type")
        if input_manifest.get("mode") not in {"dev_smoke", "final_test"}:
            raise ValueError("Unsupported input bundle mode")
        expected_split = "test" if input_manifest.get("mode") == "final_test" else "dev_smoke"
        if input_manifest.get("selected_split") != expected_split:
            raise ValueError("Input mode and selected split contradict each other")
        input_payload = {name: input_archive.read(name) for name in input_names if name != "bundle_manifest.json"}
        for name, raw in input_payload.items():
            info = input_manifest.get("files", {}).get(name, {})
            if info.get("size_bytes") != len(raw) or info.get("sha256") != sha(raw):
                raise ValueError(f"Input SHA/size mismatch or missing manifest entry: {name}")
        if set(input_manifest.get("files", {})) != set(input_payload):
            raise ValueError("Input manifest file inventory differs from ZIP members")
        input_questions = [json.loads(line) for line in input_payload["questions.jsonl"].decode("utf-8-sig").splitlines() if line.strip()]
    if input_manifest.get("annotations_included") is not False or input_manifest.get("labels_sent_to_colab") is not False:
        raise ValueError("Input bundle includes or claims labels/annotations")
    question_ids = {str(row.get("question_id", "")) for row in input_questions}
    if (len(question_ids) != input_manifest.get("question_count")
            or len(input_questions) != len(question_ids) or not question_ids):
        raise ValueError("Input question inventory is missing or duplicated")
    for row in input_questions:
        if (not isinstance(row.get("question_id"), str) or not row["question_id"]
                or FORBIDDEN_KEYS.intersection(_walk_keys(row))
                or not isinstance(row.get("question"), str) or not row["question"].strip()
                or row.get("split") != input_manifest.get("selected_split")):
            raise ValueError("Invalid, mislabeled or split-mismatched input question record")
    with zipfile.ZipFile(output_zip) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member names")
        for name in names:
            _safe(name)
        required = RESULT_MEMBERS | {"run_manifest.json"}
        if set(names) != required:
            raise ValueError(f"Unexpected Phase 7 output members: {sorted(set(names) ^ required)}")
        manifest = json.loads(archive.read("run_manifest.json").decode("utf-8-sig"))
        if manifest.get("schema_version") != "1.0" or manifest.get("bundle_type") != "legalmind_phase07_output":
            raise ValueError("Unsupported Phase 7 output schema")
        if manifest.get("input_bundle_sha256") != input_sha:
            raise ValueError("Output does not identify the exact input bundle")
        split = manifest.get("selected_split")
        if split not in {"dev_smoke", "test"}:
            raise ValueError(f"Unsupported selected split: {split}")
        if split != input_manifest.get("selected_split") or manifest.get("question_count") != len(question_ids):
            raise ValueError("Output split/question count differs from the exact input bundle")
        if split == "test" and not allow_final_test:
            raise ValueError("Test output import requires --allow-final-test")
        if manifest.get("annotations_included") is not False or manifest.get("labels_sent_to_colab") is not False:
            raise ValueError("Output manifest claims annotation/label leakage")
        if manifest.get("test_records_included") is not (split == "test"):
            raise ValueError("Output test_records_included flag contradicts selected split")
        if set(manifest.get("files", {})) != RESULT_MEMBERS:
            raise ValueError("Output manifest file inventory differs from output ZIP contract")
        payload = {name: archive.read(name) for name in RESULT_MEMBERS}
    for name, raw in payload.items():
        expected = manifest.get("files", {}).get(name, {}).get("sha256")
        if not expected or sha(raw) != expected:
            raise ValueError(f"Output SHA mismatch or missing entry: {name}")
    retrieval = [json.loads(line) for line in payload["phase07_retrieval_results.jsonl"].decode("utf-8-sig").splitlines() if line.strip()]
    generation = [json.loads(line) for line in payload["phase07_generation_results.jsonl"].decode("utf-8-sig").splitlines() if line.strip()]
    if len(retrieval) != manifest.get("retrieval_record_count") or len(generation) != manifest.get("generation_record_count"):
        raise ValueError("Run manifest counts differ from JSONL records")
    json.loads(payload["runtime_manifest.json"].decode("utf-8-sig"))
    for rows, unit in ((retrieval, "retrieval"), (generation, "generation")):
        seen = set()
        for row in rows:
            leaked = FORBIDDEN_KEYS.intersection(_walk_keys(row))
            if leaked:
                raise ValueError(f"Reference/label fields in {unit} output: {sorted(leaked)}")
            if row.get("split") != split:
                raise ValueError(f"{unit} record split differs from run manifest")
            key_fields = ("question_id", "method_id") if unit == "retrieval" else ("question_id", "condition")
            key = tuple(str(row.get(field, "")) for field in key_fields)
            if any(not part for part in key) or key in seen:
                raise ValueError(f"Missing/duplicate {unit} identity: {key}")
            if unit == "retrieval" and (not isinstance(row.get("ranked_articles"), list)
                                         or not isinstance(row.get("latency_ms"), dict)):
                raise ValueError(f"Malformed retrieval record: {key}")
            if unit == "generation":
                required = ("generation_attempted", "generation_succeeded", "raw_response",
                            "published_response", "publication_allowed", "decision",
                            "reason_codes", "token_counts", "latency_ms")
                if any(field not in row for field in required):
                    raise ValueError(f"Malformed generation record; missing {set(required) - set(row)}: {key}")
                if not isinstance(row["generation_attempted"], bool) or not isinstance(row["generation_succeeded"], bool):
                    raise ValueError(f"Generation attempt/success flags must be boolean: {key}")
                if not isinstance(row["publication_allowed"], bool) or not isinstance(row["reason_codes"], list):
                    raise ValueError(f"Malformed publication decision: {key}")
                if not isinstance(row["token_counts"], dict) or not isinstance(row["latency_ms"], dict):
                    raise ValueError(f"Malformed generation measurements: {key}")
            seen.add(key)
    retrieval_keys = {(str(row["question_id"]), str(row["method_id"])) for row in retrieval}
    generation_keys = {(str(row["question_id"]), str(row["condition"])) for row in generation}
    if retrieval_keys != {(qid, method) for qid in question_ids for method in METHOD_IDS}:
        raise ValueError("Retrieval question/method inventory is incomplete or unexpected")
    if generation_keys != {(qid, condition) for qid in question_ids for condition in CONDITION_IDS}:
        raise ValueError("Generation question/condition inventory is incomplete or unexpected")
    base = destination_root or ROOT / "artifacts/colab/imported_phase07"
    out_sha = sha(output_raw)
    target = base / out_sha
    if target.exists():
        marker = target / "import_manifest.json"
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")).get("output_bundle_sha256") != out_sha:
            raise ValueError(f"Existing import directory is inconsistent: {target}")
        return "already_imported", target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.name + ".tmp")
    if staging.exists():
        raise FileExistsError(f"Refusing to reuse stale staging directory: {staging}")
    staging.mkdir()
    try:
        (staging / "phase07_output_bundle.zip").write_bytes(output_raw)
        import_manifest = {
            "schema_version": "1.0", "output_bundle_sha256": out_sha,
            "input_bundle_sha256": input_sha, "selected_split": split,
            "retrieval_record_count": len(retrieval), "generation_record_count": len(generation),
            "test_records_included": split == "test", "annotations_included": False,
        }
        (staging / "import_manifest.json").write_text(json.dumps(import_manifest, indent=2) + "\n", encoding="utf-8")
        staging.replace(target)
    except Exception:
        if staging.exists():
            import shutil
            shutil.rmtree(staging)
        raise
    return "imported", target


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="phase07_import_test_") as tmp:
        root = Path(tmp)
        input_zip, output_zip = root / "in.zip", root / "out.zip"
        question_bytes = (json.dumps({"question_id": "SMOKE", "question": "Question synthétique", "split": "dev_smoke"}) + "\n").encode()
        input_manifest = {"bundle_type": "legalmind_phase07_input", "mode": "dev_smoke",
                          "selected_split": "dev_smoke", "question_count": 1,
                          "annotations_included": False, "judgments_included": False,
                          "expected_articles_included": False, "labels_sent_to_colab": False,
                          "files": {"questions.jsonl": {"size_bytes": len(question_bytes),
                                                         "sha256": sha(question_bytes)}}}
        with zipfile.ZipFile(input_zip, "w") as z:
            z.writestr("questions.jsonl", question_bytes)
            z.writestr("bundle_manifest.json", json.dumps(input_manifest))
        data = {
            "phase07_retrieval_results.jsonl": ("\n".join(json.dumps({"question_id": "SMOKE", "method_id": method, "split": "dev_smoke", "ranked_articles": [], "latency_ms": {}}) for method in METHOD_IDS) + "\n").encode(),
            "phase07_generation_results.jsonl": ("\n".join(json.dumps({"question_id": "SMOKE", "condition": condition, "split": "dev_smoke", "generation_attempted": False, "generation_succeeded": False, "raw_response": None, "published_response": None, "publication_allowed": False, "decision": "synthetic_not_run", "reason_codes": [], "token_counts": {}, "latency_ms": {}}) for condition in CONDITION_IDS) + "\n").encode(),
            "runtime_manifest.json": b"{}",
        }
        manifest = {"schema_version": "1.0", "bundle_type": "legalmind_phase07_output",
                    "input_bundle_sha256": sha(input_zip.read_bytes()), "selected_split": "dev_smoke",
                    "test_records_included": False,
                    "annotations_included": False, "labels_sent_to_colab": False,
                    "question_count": 1, "retrieval_record_count": len(METHOD_IDS), "generation_record_count": len(CONDITION_IDS),
                    "files": {name: {"sha256": sha(raw)} for name, raw in data.items()}}
        with zipfile.ZipFile(output_zip, "w") as z:
            for name, raw in data.items():
                z.writestr(name, raw)
            z.writestr("run_manifest.json", json.dumps(manifest))
        dest = root / "imported"
        status1, _ = import_bundle(output_zip, input_zip, destination_root=dest)
        status2, _ = import_bundle(output_zip, input_zip, destination_root=dest)
        if (status1, status2) != ("imported", "already_imported"):
            raise AssertionError((status1, status2))
        print("synthetic_import_idempotence_ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-bundle", type=Path)
    parser.add_argument("--input-bundle", type=Path)
    parser.add_argument("--allow-final-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.output_bundle is None or args.input_bundle is None:
        parser.error("--output-bundle and --input-bundle are required")
    status, path = import_bundle(args.output_bundle, args.input_bundle, allow_final_test=args.allow_final_test)
    print(json.dumps({"status": status, "path": str(path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
