"""Secure, idempotent importer for Phase 6G.5 G0/G1 output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_name(name: str) -> None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or not p.parts:
        raise ValueError(f"Unsafe ZIP member: {name}")


def validate_input(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate members in input ZIP")
        for name in names:
            safe_name(name)
        manifest_bytes = z.read("bundle_manifest.json")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("bundle_type") != "legalmind_phase06g5_g0_g1_input" or manifest.get("question_count") != 16:
            raise ValueError("Wrong Phase 6G.5 input bundle contract")
        if manifest.get("test_questions_included") != 0 or manifest.get("annotations_included") is not False:
            raise ValueError("Input bundle declares test questions or annotations")
        if set(names) != set(manifest.get("members", {})) | {"bundle_manifest.json"}:
            raise ValueError("Input ZIP entries and integrity manifest disagree")
        for name, meta in manifest["members"].items():
            data = z.read(name)
            if len(data) != meta.get("size") or sha(data) != meta.get("sha256"):
                raise ValueError(f"Input member integrity mismatch: {name}")
    return sha(raw), sha(manifest_bytes)


def validate_output(path: Path, input_sha: str, input_manifest_sha: str | None = None) -> dict:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate members in output ZIP")
        for n in names:
            safe_name(n)
        manifest = json.loads(z.read("run_manifest.json").decode("utf-8"))
        if manifest.get("bundle_type") != "legalmind_phase06g5_g0_g1_output":
            raise ValueError("Wrong output bundle type")
        if manifest.get("completed") is not True:
            raise ValueError("Output bundle is not marked complete")
        if manifest.get("input_bundle_sha256") != input_sha:
            raise ValueError("Output is not linked to the explicitly supplied input bundle")
        if input_manifest_sha is not None and (manifest.get("input_bundle_provenance") or {}).get("bundle_manifest_sha256") != input_manifest_sha:
            raise ValueError("Output input manifest provenance mismatch")
        if manifest.get("question_count") != 16 or manifest.get("condition_rows") != 32:
            raise ValueError("Expected 16 questions and 32 condition records")
        if manifest.get("test_questions_included") != 0 or manifest.get("annotations_sent_to_model") is not False:
            raise ValueError("Test or annotations declared in output")
        if set(names) != set(manifest.get("members", {})) | {"run_manifest.json"}:
            raise ValueError("ZIP entries and integrity manifest disagree")
        for n, meta in manifest.get("members", {}).items():
            data = z.read(n)
            if len(data) != meta.get("size") or sha(data) != meta.get("sha256"):
                raise ValueError(f"Member integrity mismatch: {n}")
        rows = [json.loads(s) for s in z.read("phase06g5_results.jsonl").decode("utf-8").splitlines() if s.strip()]
        checkpoint_manifest = json.loads(z.read("checkpoint_manifest.json").decode("utf-8"))
        if checkpoint_manifest.get("input_bundle_sha256") != input_sha or len(checkpoint_manifest.get("question_ids", [])) != 16:
            raise ValueError("Checkpoint provenance or question inventory mismatch")
        keys = [(r.get("question_id"), r.get("condition")) for r in rows]
        if len(rows) != 32 or len(set(keys)) != 32 or {c for _, c in keys} != {"G0", "G1"}:
            raise ValueError("Expected exactly one record per question/condition pair")
        qids = {q for q, _ in keys}
        if len(qids) != 16 or qids != set(checkpoint_manifest["question_ids"]) or any(not q or "TEST" in q.upper() for q in qids):
            raise ValueError("Invalid question IDs or test contamination")
        if (manifest.get("model_id"), manifest.get("model_revision"), manifest.get("precision"), manifest.get("do_sample")) != (
            "Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", "fp16", False):
            raise ValueError("Unexpected generator provenance")
        if (manifest.get("retriever_model_id"), manifest.get("retriever_revision")) != (
            "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"):
            raise ValueError("Unexpected retriever provenance")
        for r in rows:
            if r.get("condition") == "G0" and r.get("max_new_tokens") != 256:
                raise ValueError("G0 output budget mismatch")
            if r.get("condition") == "G1" and r.get("max_new_tokens") != 512:
                raise ValueError("G1 output budget mismatch")
            if r.get("raw_response") is not None and not isinstance(r.get("raw_response"), str):
                raise ValueError("raw_response must be text or null")
            if r.get("publication", {}).get("published_response") is not None and r.get("publication", {}).get("publication_allowed") is not True:
                raise ValueError("Published response conflicts with publication_allowed")
            for passage in r.get("retrieved_passages", []):
                if passage.get("document_id") == "CON_LAW_31_08" or passage.get("legal_domain") == "consumer_protection" or str(passage.get("article_id", "")).startswith("CON_LAW_31_08_"):
                    raise ValueError("OCR-excluded consumer protection passage found in result")
            if r.get("model_id") != manifest.get("model_id") or r.get("model_revision") != manifest.get("model_revision"):
                raise ValueError("Per-record model provenance mismatch")
        for pair in paired_records(rows).values():
            a, b = pair["G0"], pair["G1"]
            if a.get("included_passage_ids") != b.get("included_passage_ids") or (a.get("prompt_id"), a.get("prompt_revision")) != (b.get("prompt_id"), b.get("prompt_revision")):
                raise ValueError("G0/G1 pair changed passages or prompt")
        if manifest.get("generation_attempts") != sum(bool(r.get("generation_attempted")) for r in rows):
            raise ValueError("Generation attempt count mismatch")
        return {"manifest": manifest, "rows": rows}


def paired_records(rows: list[dict]) -> dict[str, dict[str, dict]]:
    result: dict[str, dict[str, dict]] = {}
    for row in rows:
        result.setdefault(row["question_id"], {})[row["condition"]] = row
    if any(set(pair) != {"G0", "G1"} for pair in result.values()):
        raise ValueError("Question pair lacks G0 or G1")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-zip", required=True, type=Path)
    p.add_argument("--output-zip", required=True, type=Path)
    p.add_argument("--destination", type=Path, default=ROOT / "artifacts/colab/imported_phase06g5")
    a = p.parse_args()
    input_path, output_path = a.input_zip.resolve(), a.output_zip.resolve()
    if not input_path.is_file() or not output_path.is_file():
        raise FileNotFoundError("Input and output ZIPs must both exist")
    input_sha, input_manifest_sha = validate_input(input_path)
    checked = validate_output(output_path, input_sha, input_manifest_sha)
    output_sha = sha(output_path.read_bytes())
    target = a.destination.resolve() / output_sha
    marker = target / "import_manifest.json"
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("output_sha256") == output_sha and saved.get("input_sha256") == input_sha:
            print(json.dumps({"status": "already_imported", "path": str(target), "output_sha256": output_sha}))
            return
        raise ValueError("Existing destination has conflicting import provenance")
    target.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(output_path) as z:
            for name in z.namelist():
                safe_name(name)
                if name == "run_manifest.json":
                    continue
                dest = (target / Path(*PurePosixPath(name).parts)).resolve()
                if target not in dest.parents:
                    raise ValueError(f"ZIP Slip path rejected: {name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))
        (target / "run_manifest.json").write_text(json.dumps(checked["manifest"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (target / "import_manifest.json").write_text(json.dumps({"input_sha256": input_sha, "output_sha256": output_sha,
             "input_path": str(input_path), "output_path": str(output_path), "record_count": len(checked["rows"])}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        # Preserve no partial import; this directory is newly created for this exact output.
        import shutil
        shutil.rmtree(target, ignore_errors=True)
        raise
    print(json.dumps({"status": "imported", "path": str(target), "output_sha256": output_sha, "records": 32}))


if __name__ == "__main__":
    main()
