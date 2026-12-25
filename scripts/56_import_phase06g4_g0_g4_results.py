"""Verify and idempotently import the Phase 6G.4 Colab result ZIP."""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ZIP = ROOT / "artifacts/colab/phase06g4_g0_g4_output_bundle.zip"
INPUT_ZIPS = [
    ROOT / "artifacts/colab/phase06g4_g0_g4_input_bundle.zip",
    ROOT / "artifacts/colab/phase06g4_g0_g4_input_bundle_corrected_v2.zip",
]
DEST_ROOT = ROOT / "artifacts/colab/imported_phase06g4"
EXPECTED_VARIANTS = {"G0", "G1", "G2", "G3", "G4"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_name(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in name:
        raise ValueError(f"Unsafe ZIP member: {name!r}")
    return path


def read_manifest(archive: zipfile.ZipFile, name: str) -> dict:
    try:
        return json.loads(archive.read(name).decode("utf-8", errors="strict"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid or missing {name}") from exc


def contains_forbidden_annotation_keys(value: object, forbidden: set[str]) -> bool:
    if isinstance(value, dict):
        return bool(forbidden.intersection(value)) or any(contains_forbidden_annotation_keys(v, forbidden) for v in value.values())
    if isinstance(value, list):
        return any(contains_forbidden_annotation_keys(v, forbidden) for v in value)
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and idempotently import Phase 6G.4 G0-G4 results.")
    parser.add_argument("--input-zip", type=Path, help="Exact input ZIP used by Colab; defaults to locating it by the output manifest SHA-256.")
    parser.add_argument("--output-zip", type=Path, default=OUTPUT_ZIP, help=f"Colab output ZIP (default: {OUTPUT_ZIP})")
    parser.add_argument("--destination-root", type=Path, default=DEST_ROOT, help=f"Import directory (default: {DEST_ROOT})")
    return parser.parse_args(argv)


def resolve_hotfix_provenance(
    output_manifest: dict,
    input_manifest: dict,
    input_digest: str,
    input_member_names: set[str],
    baseline_code: dict[str, str],
    root: Path = ROOT,
) -> list[dict]:
    """Validate documented notebook hotfix metadata; never infer absent provenance."""
    hotfix = output_manifest.get("bundle_hotfix_provenance")
    allowed_hotfixes = {"src/generation/citation_validation.py", "src/generation/legal_prompts.py"}
    if hotfix is None:
        # A corrected input bundle already carries these modules. Missing output
        # provenance is acceptable only when no post-bundle hotfix was needed.
        if allowed_hotfixes.issubset(input_member_names):
            return []
        raise ValueError(
            "Output manifest omits bundle_hotfix_provenance although the exact input ZIP "
            "does not contain the required hotfix modules; the import cannot verify the "
            "Colab hotfix retrospectively. Re-export existing results with the recorded "
            "bundle_hotfix_provenance; do not edit the old archive's provenance."
        )
    if not isinstance(hotfix, dict):
        raise ValueError("bundle_hotfix_provenance must be an object")
    if hotfix.get("input_bundle_sha256") != input_digest:
        raise ValueError("Hotfix provenance does not identify the exact input bundle")
    files = hotfix.get("files")
    if not isinstance(files, list):
        raise ValueError("bundle_hotfix_provenance.files must be a list")
    applied = hotfix.get("applied_to_original_bundle")
    if not isinstance(applied, bool):
        raise ValueError("Hotfix applied flag and file list disagree")
    if applied != bool(files):
        raise ValueError("Hotfix applied flag and file list disagree")
    if not applied:
        if files or not allowed_hotfixes.issubset(input_member_names):
            raise ValueError("No-hotfix provenance is valid only when the input ZIP already contains both modules")
        return []
    paths = [str(item.get("path", "")) for item in files if isinstance(item, dict)]
    if len(paths) != len(files) or len(paths) != len(set(paths)) or set(paths) != allowed_hotfixes:
        raise ValueError("Applied hotfix provenance must list each of the two documented modules exactly once")
    if any(path in input_member_names for path in paths):
        raise ValueError("Hotfix provenance lists a module already present in the input ZIP")
    for item in files:
        rel = str(item["path"])
        expected = baseline_code.get(rel)
        local_path = root / rel
        actual = sha256(local_path.read_bytes()) if local_path.is_file() else ""
        if not expected or actual != expected or actual != item.get("sha256"):
            raise ValueError(f"Hotfix SHA does not match the documented Phase 6G.2 source: {rel}")
    return files


def is_already_imported(destination: Path, output_digest: str) -> bool:
    marker = destination / "import_manifest.json"
    return bool(
        destination.exists()
        and marker.is_file()
        and json.loads(marker.read_text(encoding="utf-8")).get("output_bundle_sha256") == output_digest
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_zip = args.output_zip.resolve()
    destination_root = args.destination_root.resolve()
    if not output_zip.is_file():
        raise FileNotFoundError(f"Output ZIP not found: {output_zip}")
    output_digest = sha256(output_zip.read_bytes())
    with zipfile.ZipFile(output_zip) as archive:
        provisional_manifest = read_manifest(archive, "run_manifest.json")
    requested_input_digest = provisional_manifest.get("input_bundle_sha256")
    if args.input_zip is not None:
        input_zip = args.input_zip.resolve()
        if not input_zip.is_file():
            raise FileNotFoundError(f"Input ZIP not found: {input_zip}")
        if sha256(input_zip.read_bytes()) != requested_input_digest:
            raise ValueError("Explicit input ZIP SHA-256 does not match output run_manifest.input_bundle_sha256")
    else:
        matches = [p for p in INPUT_ZIPS if p.is_file() and sha256(p.read_bytes()) == requested_input_digest]
        if len(matches) != 1:
            raise FileNotFoundError("Could not uniquely locate the exact input ZIP named by run_manifest.input_bundle_sha256; pass --input-zip explicitly")
        input_zip = matches[0]
    input_digest = requested_input_digest
    with zipfile.ZipFile(input_zip) as source:
        input_manifest = read_manifest(source, "bundle_manifest.json")
        if input_manifest.get("bundle_type") != "legalmind_phase06g4_g0_g4_input" or input_manifest.get("question_count") != 8:
            raise ValueError("Unexpected Phase 6G.4 input bundle")
        if input_manifest.get("test_questions_included") != 0 or input_manifest.get("annotations_included") is not False:
            raise ValueError("Input bundle contains test questions or annotations")
        expected_members = input_manifest.get("members", {})
        for name, meta in expected_members.items():
            safe_name(name)
            data = source.read(name)
            if len(data) != meta.get("size") or sha256(data) != meta.get("sha256"):
                raise ValueError(f"Input bundle member integrity failure: {name}")
        questions = [json.loads(line) for line in source.read("phase06g4_questions.jsonl").decode("utf-8", errors="strict").splitlines() if line]
        if len(questions) != 8 or any(set(row) != {"question_id", "question"} for row in questions):
            raise ValueError("Question-only input schema mismatch")
        allowed_ids = {row["question_id"] for row in questions}
        eligible_rows = [json.loads(line) for line in source.read("artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl").decode("utf-8", errors="strict").splitlines() if line]
        eligible_ids = {str(row["article_id"]) for row in eligible_rows if row.get("eligible_for_reliable_retrieval") is True}
        generator_cfg = yaml.safe_load(source.read("configs/selected_generator.yaml").decode("utf-8", errors="strict"))["selected_generator"]
        experiment_cfg = yaml.safe_load(source.read("configs/rag_pipeline_v2_experimental.yaml").decode("utf-8", errors="strict"))
        retriever_cfg = experiment_cfg["retrieval"]
        prompts_cfg = yaml.safe_load(source.read("configs/legal_prompts_v2_experimental.yaml").decode("utf-8", errors="strict"))
        input_member_names = set(input_manifest.get("members", {}))

    with zipfile.ZipFile(output_zip) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            raise ValueError("Duplicate output ZIP member names")
        for name in members:
            safe_name(name)
        manifest = read_manifest(archive, "run_manifest.json")
        if manifest.get("bundle_type") != "legalmind_phase06g4_g0_g4_output" or manifest.get("completed") is not True:
            raise ValueError("Unexpected or incomplete Phase 6G.4 result bundle")
        if manifest.get("input_bundle_sha256") != input_digest:
            raise ValueError("Result bundle was produced from a different input ZIP")
        if manifest.get("test_questions_included") != 0 or manifest.get("annotations_sent_to_model") is not False:
            raise ValueError("Result manifest violates the dev-only label-free protocol")
        baseline_code = experiment_cfg.get("baseline_code_sha256", {})
        resolve_hotfix_provenance(manifest, input_manifest, input_digest,
                                  input_member_names, baseline_code, ROOT)
        if (manifest.get("generator_model_id"), manifest.get("generator_revision")) != (
            generator_cfg.get("model_id"), generator_cfg.get("revision")
        ):
            raise ValueError("Generator identity/revision mismatch")
        if manifest.get("generator_precision") != "fp16" or manifest.get("do_sample") is not False:
            raise ValueError("Generator precision/decoding differs from G0-G4 protocol")
        if (manifest.get("retriever_model_id"), manifest.get("retriever_revision")) != (
            retriever_cfg.get("model_id"), retriever_cfg.get("revision")
        ):
            raise ValueError("Retriever identity/revision mismatch")
        member_meta = manifest.get("members", {})
        for name, meta in member_meta.items():
            safe_name(name)
            data = archive.read(name)
            if len(data) != meta.get("size") or sha256(data) != meta.get("sha256"):
                raise ValueError(f"Output member integrity failure: {name}")
        rows = [json.loads(line) for line in archive.read("phase06g4_results.jsonl").decode("utf-8", errors="strict").splitlines() if line]
        if len(rows) != 40 or manifest.get("result_records") != 40:
            raise ValueError("Expected eight questions times five G0-G4 records")
        keys: set[tuple[str, str]] = set()
        evidence_by_question: dict[str, tuple[str, str]] = {}
        generation_attempts = 0
        forbidden = {"expected_answer", "expected_answer_elements", "candidate_article_ids", "candidate_relevance_judgments", "relevance_grade", "answerable"}
        for row in rows:
            key = (str(row.get("question_id", "")), str(row.get("variant_id", "")))
            if key[0] not in allowed_ids or key[1] not in EXPECTED_VARIANTS or key in keys:
                raise ValueError(f"Unexpected or duplicate question/variant pair: {key}")
            keys.add(key)
            if contains_forbidden_annotation_keys(row, forbidden):
                raise ValueError(f"Evaluation labels leaked into output row {key}")
            if row.get("status") == "generation_started":
                raise ValueError(f"Output contains an unfinished generation checkpoint: {key}")
            if (row.get("generator_model_id"), row.get("generator_revision")) != (
                generator_cfg.get("model_id"), generator_cfg.get("revision")
            ):
                raise ValueError(f"Generator identity/revision mismatch at {key}")
            attempted = row.get("generation_attempted") is True
            generation_attempts += int(attempted)
            if attempted and not str(row.get("raw_answer", "")).strip() and row.get("status") != "generation_error":
                raise ValueError(f"Attempted generation has no raw answer: {key}")
            condition = experiment_cfg.get("experiment", {}).get("conditions", {}).get(key[1], {})
            if row.get("max_new_tokens") != condition.get("max_new_tokens"):
                raise ValueError(f"Token budget mismatch at {key}")
            prompt_spec = prompts_cfg.get("variants", {}).get(condition.get("prompt"), {})
            if (row.get("prompt_id"), row.get("prompt_revision")) != (prompt_spec.get("prompt_id"), prompt_spec.get("revision")):
                raise ValueError(f"Prompt/condition mismatch at {key}")
            if row.get("precision") != "fp16" or row.get("do_sample") is not False:
                raise ValueError(f"Precision/decoding mismatch at {key}")
            if (row.get("retriever_model_id"), row.get("retriever_revision")) != (
                retriever_cfg.get("model_id"), retriever_cfg.get("revision")
            ):
                raise ValueError(f"Retriever identity/revision mismatch at {key}")
            evidence_fingerprint = (
                json.dumps(row.get("included_passage_ids", []), ensure_ascii=False, separators=(",", ":")),
                json.dumps(row.get("retrieved_passages", []), ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                json.dumps(row.get("excluded_passages", []), ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            )
            previous = evidence_by_question.setdefault(key[0], evidence_fingerprint)
            if previous != evidence_fingerprint:
                raise ValueError(f"Retrieval evidence differs between G0-G4 conditions for {key[0]}")
            for passage in row.get("retrieved_passages", []):
                aid = str(passage.get("article_id", ""))
                if aid not in eligible_ids or passage.get("document_id") == "CON_LAW_31_08" or passage.get("legal_domain") == "consumer_protection":
                    raise ValueError(f"Ineligible/OCR passage in result {key}: {aid}")
        if len(keys) != 40 or generation_attempts != manifest.get("generation_attempts") or generation_attempts > 40:
            raise ValueError("Record or generation-attempt count mismatch / over budget")
        expected_attempts = experiment_cfg["experiment"]["conditions"]
        if set(expected_attempts) != EXPECTED_VARIANTS:
            raise ValueError("G0-G4 condition configuration mismatch")

    destination = destination_root / output_digest
    if destination.exists():
        if is_already_imported(destination, output_digest):
            print(json.dumps({"status": "already_imported", "sha256": output_digest, "path": str(destination)}, indent=2))
            return
        raise FileExistsError(f"Import destination exists with conflicting contents: {destination}")
    staging = destination_root / f"{output_digest}.tmp"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(output_zip) as archive:
            for name in archive.namelist():
                path = safe_name(name)
                target = (staging / Path(*path.parts)).resolve()
                if staging.resolve() not in target.parents:
                    raise ValueError(f"ZIP path escapes destination: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
        (staging / "original_output_bundle.zip").write_bytes(output_zip.read_bytes())
        (staging / "import_manifest.json").write_text(json.dumps({
            "output_bundle_sha256": output_digest, "input_bundle_sha256": input_digest,
            "question_count": 8, "result_records": 40, "generation_attempts": generation_attempts,
            "test_questions": 0, "generator_model_id": generator_cfg["model_id"],
            "generator_revision": generator_cfg["revision"],
        }, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"status": "imported", "sha256": output_digest, "path": str(destination),
                      "records": 40, "generation_attempts": generation_attempts, "test_questions": 0}, indent=2))


if __name__ == "__main__":
    main()
