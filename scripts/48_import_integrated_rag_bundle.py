"""Secure, idempotent import of Phase 6F smoke-test output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts/colab/imported_integrated_rag_runs"
INPUT = ROOT / "artifacts/colab/rag_integrated_validation_input_bundle.zip"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_name(name: str) -> None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe ZIP member: {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path, nargs="?", default=ROOT / "artifacts/colab/rag_integrated_validation_output_bundle.zip")
    args = parser.parse_args()
    output_zip = args.zip.resolve()
    input_sha = sha_bytes(INPUT.read_bytes())
    digest = sha_bytes(output_zip.read_bytes())
    destination = DEST / digest
    if destination.exists():
        print(json.dumps({"status": "already_imported", "sha256": digest, "path": str(destination)}))
        return
    with zipfile.ZipFile(output_zip) as archive:
        if archive.testzip() is not None:
            raise ValueError("Output ZIP CRC check failed")
        names = archive.namelist()
        for name in names:
            safe_name(name)
        required = {"rag_integrated_responses.jsonl", "environment.json", "run_manifest.json"}
        if not required.issubset(names):
            raise ValueError(f"Missing bundle members: {sorted(required - set(names))}")
        manifest = json.loads(archive.read("run_manifest.json").decode("utf-8", errors="strict"))
        if manifest.get("bundle_type") != "legalmind_integrated_rag_validation_output" or manifest.get("test_questions_included") != 0:
            raise ValueError("Unexpected output bundle declaration")
        if manifest.get("input_bundle_sha256") != input_sha:
            raise ValueError("Output is not linked to the current input bundle")
        for name, meta in manifest.get("files", {}).items():
            safe_name(name)
            if name not in names:
                raise ValueError(f"Manifest member is missing: {name}")
            content = archive.read(name)
            if len(content) != int(meta["size"]) or sha_bytes(content) != meta["sha256"]:
                raise ValueError(f"Output member integrity failure: {name}")
        with zipfile.ZipFile(INPUT) as source:
            input_manifest = json.loads(source.read("bundle_manifest.json").decode("utf-8", errors="strict"))
            smoke_rows = [json.loads(line) for line in source.read("smoke_questions.jsonl").decode("utf-8", errors="strict").splitlines() if line]
            effective = yaml.safe_load(source.read("configs/operational_rag.yaml").decode("utf-8", errors="strict"))
            eligible = {r["article_id"] for r in (json.loads(line) for line in source.read("artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl").decode("utf-8", errors="strict").splitlines() if line)}
        if input_manifest.get("test_questions_included") != 0 or len(smoke_rows) != 6:
            raise ValueError("Current input manifest is not the six-question test-free smoke bundle")
        allowed_smoke_ids = {r["smoke_id"] for r in smoke_rows}
        smoke_by_id = {r["smoke_id"]: r for r in smoke_rows}
        rows = [json.loads(line) for line in archive.read("rag_integrated_responses.jsonl").decode("utf-8", errors="strict").splitlines() if line]
        if len(rows) != int(manifest.get("response_count", -1)):
            raise ValueError("Output response count differs from manifest")
        for i, row in enumerate(rows):
            if row.get("smoke_id") not in allowed_smoke_ids or row.get("mode") not in {"llm_only", "rag_baseline_p0", "rag_guarded"}:
                raise ValueError(f"Unexpected smoke ID or mode in row {i}")
            response = row.get("response", {})
            if response.get("schema_version") != "1.0" or response.get("mode") != row["mode"]:
                raise ValueError(f"Response contract mismatch at row {i}")
            audit = response.get("audit", {})
            models = audit.get("models", {})
            encoder = models.get("encoder")
            generator = models.get("generator")
            if encoder and (encoder.get("model_id") != effective["retriever"]["model_id"] or encoder.get("revision") != effective["retriever"]["revision"]):
                raise ValueError(f"Retriever identity/revision mismatch in row {i}")
            if generator and (generator.get("model_id") != effective["generator"]["primary"]["model_id"] or generator.get("revision") != effective["generator"]["primary"]["revision"]):
                raise ValueError(f"Generator identity/revision mismatch in row {i}")
            for passage in audit.get("retrieved_passages", []):
                if str(passage.get("article_id")) not in eligible:
                    raise ValueError(f"Ineligible/OCR-excluded article in row {i}: {passage.get('article_id')}")
            if row.get("generation_attempted") and not str(audit.get("raw_answer") or "").strip() and response.get("public", {}).get("status") != "generation_error":
                raise ValueError(f"Generation marked real but raw answer is empty at row {i}")
            if row["mode"] == "rag_guarded" and smoke_by_id[row["smoke_id"]]["scenario"] in {"out_of_scope_probe", "synthetic_ambiguous"} and row.get("generation_attempted"):
                raise ValueError(f"Guarded pre-generation refusal unexpectedly attempted generation in row {i}")
        if sum(bool(r.get("generation_attempted")) for r in rows) != int(manifest.get("generation_attempts", -1)):
            raise ValueError("Actual generation-attempt count differs from manifest")
        if len({(r["smoke_id"], r["mode"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate smoke ID/mode output rows")

    staging = DEST / f"{digest}.tmp"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(output_zip) as archive:
            for name in archive.namelist():
                safe_name(name)
                target = (staging / Path(*PurePosixPath(name).parts)).resolve()
                if staging.resolve() not in target.parents:
                    raise ValueError(f"ZIP path escapes destination: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"status": "imported", "sha256": digest, "responses": len(rows), "path": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
