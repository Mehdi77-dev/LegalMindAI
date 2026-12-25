"""Secure and idempotent import of the Phase 6C Colab output ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts/colab/imported_rag_runs"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_name(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not name:
        raise ValueError(f"Unsafe ZIP member: {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    archive_path = args.zip.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    digest = sha(archive_path)
    destination = DEST / digest
    if destination.exists():
        print(json.dumps({"status": "already_imported", "sha256": digest, "path": str(destination)}))
        return
    with zipfile.ZipFile(archive_path) as archive:
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise ValueError(f"Corrupt ZIP member: {corrupt_member}")
        names = archive.namelist()
        for name in names:
            safe_name(name)
        if "rag_run_manifest.json" not in names or "rag_responses.jsonl" not in names:
            raise ValueError("Missing required RAG output files")
        manifest = json.loads(archive.read("rag_run_manifest.json"))
        if manifest.get("bundle_type") != "legalmind_rag_colab_output" or manifest.get("test_questions_included") != 0:
            raise ValueError("Unexpected output schema or test-split declaration")
        expected = manifest.get("files", {})
        for filename, metadata in expected.items():
            safe_name(filename)
            if filename not in names:
                raise ValueError(f"Manifest file missing from ZIP: {filename}")
            content = archive.read(filename)
            if hashlib.sha256(content).hexdigest() != metadata.get("sha256"):
                raise ValueError(f"SHA-256 mismatch: {filename}")
        rows = [json.loads(line) for line in archive.read("rag_responses.jsonl").decode("utf-8").splitlines() if line.strip()]
        if len(rows) != int(manifest.get("response_count", -1)):
            raise ValueError("Response count differs from manifest")
        for i, row in enumerate(rows):
            required = {"question", "answer", "status", "retrieved_passages", "included_articles", "excluded_passages", "models", "latency_ms", "token_counts", "truncated"}
            if not required.issubset(row):
                raise ValueError(f"Response {i} misses fields: {sorted(required - set(row))}")
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"Response {i} has an empty question")
            if "test" in str(row.get("run_mode", "")).lower():
                raise ValueError("Test-mode result is not accepted by this smoke-test importer")
            expected_encoder = (ROOT / "configs/selected_retriever.yaml")
            expected_generator = (ROOT / "configs/selected_generator.yaml")
            retriever_cfg = yaml.safe_load(expected_encoder.read_text(encoding="utf-8"))
            generator_cfg = yaml.safe_load(expected_generator.read_text(encoding="utf-8"))
            enc_info = row.get("models", {}).get("encoder", {})
            gen_info = row.get("models", {}).get("generator", {})
            if enc_info.get("model_id") != retriever_cfg["primary"]["model_id"] or enc_info.get("revision") != retriever_cfg["primary"]["revision"]:
                raise ValueError(f"Response {i} encoder identity/revision differs from selection")
            selected_gen = generator_cfg["selected_generator"]
            if gen_info.get("model_id") != selected_gen["model_id"] or gen_info.get("revision") != selected_gen["revision"]:
                raise ValueError(f"Response {i} generator identity/revision differs from selection")
        eligible_path = ROOT / "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl"
        if not eligible_path.is_file():
            raise FileNotFoundError(f"Cannot verify parent eligibility: {eligible_path}")
        eligible = {str(r["article_id"]) for r in (json.loads(line) for line in eligible_path.read_text(encoding="utf-8").splitlines() if line.strip()) if r.get("eligible_for_reliable_retrieval") is True and r.get("legal_domain") != "consumer_protection" and r.get("document_id") != "CON_LAW_31_08"}
        for i, row in enumerate(rows):
            for passage in row.get("retrieved_passages", []):
                if str(passage.get("article_id")) not in eligible:
                    raise ValueError(f"Response {i} includes an ineligible/OCR-excluded article: {passage.get('article_id')}")
    staging = DEST / (digest + ".tmp")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                safe_name(name)
                target = (staging / Path(*PurePosixPath(name).parts)).resolve()
                if staging.resolve() not in target.parents:
                    raise ValueError(f"ZIP path escapes destination: {name}")
                if name.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(name))
        staging.rename(destination)
    except Exception:
        import shutil
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"status": "imported", "sha256": digest, "responses": len(rows), "path": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
