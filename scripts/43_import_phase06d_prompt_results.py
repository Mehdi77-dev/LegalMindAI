"""Validate and idempotently import Phase 6D Colab prompt results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts/colab/imported_phase06d"
VARIANTS = {"P0", "P1", "P2"}
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_name(name: str) -> None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe ZIP member: {name!r}")


def validate(output_path: Path, input_path: Path, allow_partial: bool = False) -> tuple[str, dict]:
    with zipfile.ZipFile(input_path) as zf:
        for name in zf.namelist():
            safe_name(name)
        input_manifest = json.loads(zf.read("phase06d_input_manifest.json"))
        for name, meta in input_manifest.get("files", {}).items():
            raw_input = zf.read(name)
            if len(raw_input) != meta.get("size") or digest(raw_input) != meta.get("sha256"):
                raise ValueError(f"Input member integrity mismatch: {name}")
        input_rows = [json.loads(line) for line in zf.read("pilot_questions.jsonl").decode("utf-8").splitlines() if line.strip()]
    input_sha = digest(input_path.read_bytes())
    if input_manifest.get("bundle_type") != "legalmind_phase06d_prompt_input" or input_manifest.get("test_questions_included") != 0:
        raise ValueError("Input manifest is not the expected test-free Phase 6D bundle")
    expected_ids = set(input_manifest.get("question_ids", []))
    if len(expected_ids) != 8 or len(input_rows) != 8 or {r.get("question_id") for r in input_rows} != expected_ids or any(r.get("split") != "dev" for r in input_rows):
        raise ValueError("Input does not contain exactly eight question IDs")
    with zipfile.ZipFile(output_path) as zf:
        for name in zf.namelist():
            safe_name(name)
        if zf.testzip() is not None:
            raise ValueError("Output ZIP contains a corrupt member")
        manifest = json.loads(zf.read("phase06d_output_manifest.json"))
        for name, meta in manifest.get("files", {}).items():
            safe_name(name)
            if name not in zf.namelist():
                raise ValueError(f"Manifest file missing from output ZIP: {name}")
            file_bytes = zf.read(name)
            if len(file_bytes) != meta.get("size") or digest(file_bytes) != meta.get("sha256"):
                raise ValueError(f"Output member integrity mismatch: {name}")
        result_name = "phase06d_results.jsonl"
        raw = zf.read(result_name)
        if digest(raw) != manifest.get("files", {}).get(result_name, {}).get("sha256"):
            raise ValueError("Result JSONL SHA-256 mismatch")
        if manifest.get("input_bundle_sha256") != input_sha:
            raise ValueError("Output was produced from another input bundle")
        if manifest.get("model_id") != MODEL_ID or manifest.get("model_revision") != MODEL_REVISION:
            raise ValueError("Unexpected model identity or revision")
        if manifest.get("test_questions_included") != 0:
            raise ValueError("Output declares test questions")
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        keys = [(r.get("question_id"), r.get("variant_id")) for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate question/variant generation")
        if any(qid not in expected_ids or variant not in VARIANTS for qid, variant in keys):
            raise ValueError("Output includes unknown question or variant")
        if any(r.get("model_id") != MODEL_ID or r.get("model_revision") != MODEL_REVISION for r in rows):
            raise ValueError("Generation row model identity/revision mismatch")
        for row in rows:
            for field in ("generated_text", "input_tokens", "output_tokens", "generation_ms", "context_passage_ids", "context_article_ids", "citation_validation"):
                if field not in row:
                    raise ValueError(f"Result row missing {field}: {row.get('question_id')}/{row.get('variant_id')}")
            if row.get("split") != "dev" or not row["generated_text"].strip():
                raise ValueError("Empty generated response")
            valid_citations = set(row["citation_validation"].get("unique_valid_article_ids", []))
            if not valid_citations.issubset(set(row["context_article_ids"])):
                raise ValueError("Citation validator marked an article outside the supplied context as valid")
        per_question = {}
        for row in rows:
            per_question.setdefault(row["question_id"], {})[row["variant_id"]] = row["context_passage_ids"]
        for qid, variant_map in per_question.items():
            if len({tuple(ids) for ids in variant_map.values()}) != 1:
                raise ValueError(f"Prompt variants used different passages for {qid}")
        complete = len(rows) == 24 and set(keys) == {(qid, variant) for qid in expected_ids for variant in VARIANTS}
        if not complete and not allow_partial:
            raise ValueError(f"Expected 24 unique generations; found {len(rows)}")
        if bool(manifest.get("complete")) != complete:
            raise ValueError("Manifest completeness flag disagrees with result inventory")
        if manifest.get("generation_count") != len(rows):
            raise ValueError("Manifest generation_count mismatch")
        return digest(output_path.read_bytes()), manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/colab/phase06d_prompt_input_bundle.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/colab/phase06d_prompt_output_bundle.zip")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    output_sha, _ = validate(args.output, args.input, args.allow_partial)
    destination = DEST / output_sha
    if destination.exists():
        print(json.dumps({"status": "already_imported", "sha256": output_sha, "path": str(destination)}))
        return
    DEST.mkdir(parents=True, exist_ok=True)
    staging = DEST / (output_sha + ".tmp")
    staging.mkdir()
    try:
        with zipfile.ZipFile(args.output) as zf:
            for name in zf.namelist():
                safe_name(name)
                target = (staging / Path(*PurePosixPath(name).parts)).resolve()
                if staging.resolve() not in target.parents:
                    raise ValueError(f"ZIP path escapes destination: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(name))
        staging.rename(destination)
    except Exception:
        import shutil
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"status": "imported", "sha256": output_sha, "path": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
