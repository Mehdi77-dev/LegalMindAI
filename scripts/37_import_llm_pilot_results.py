"""Securely import the dev-only generation pilot ZIP; no evaluation labels loaded."""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.llm_pilot_io import import_output_bundle, validate_flat_zip_names


def prepared_input_inventory(input_path: Path) -> tuple[set[str], dict[str, set[str]]]:
    with zipfile.ZipFile(input_path) as zf:
        names = zf.namelist()
        validate_flat_zip_names(names)
        if set(names) != {"pilot_questions.jsonl", "input_manifest.json"}:
            raise ValueError("Unexpected input pilot bundle contents")
        manifest = json.loads(zf.read("input_manifest.json").decode("utf-8"))
        question_bytes = zf.read("pilot_questions.jsonl")
        if manifest.get("mode") != "llm_generation_pilot_dev" or manifest.get("split") != "dev" or manifest.get("test_questions_included") is not False:
            raise ValueError("Prepared input is not dev-only")
        rows = [json.loads(line) for line in question_bytes.decode("utf-8").splitlines() if line.strip()]
    if manifest.get("files", {}).get("pilot_questions.jsonl", {}).get("size_bytes") != len(question_bytes):
        raise ValueError("Prepared input question file size mismatch")
    from src.generation.llm_pilot_io import sha256_bytes
    if manifest.get("files", {}).get("pilot_questions.jsonl", {}).get("sha256") != sha256_bytes(question_bytes):
        raise ValueError("Prepared input question file SHA-256 mismatch")
    qids = {row["question_id"] for row in rows}
    if len(rows) != 8 or len(qids) != 8 or qids != set(manifest.get("question_ids", [])):
        raise ValueError("Prepared pilot input question inventory mismatch")
    forbidden = {"answerable", "expected_article_ids", "relevance_grades", "supporting_passages"}
    if any(row.get("split") != "dev" or forbidden.intersection(row) for row in rows):
        raise ValueError("Prepared input contains test split or reference labels")
    allowed_articles = {row["question_id"]: {p["article_id"] for p in row.get("retrieved_passages", [])} for row in rows}
    if any(len(ids) > 5 for ids in allowed_articles.values()):
        raise ValueError("Prepared input exceeds the top-five parent article limit")
    return qids, allowed_articles


def run(output_zip: Path, input_zip: Path, root: Path = ROOT) -> tuple[str, Path]:
    allowed_ids, allowed_articles = prepared_input_inventory(input_zip)
    raw = output_zip.read_bytes()
    from src.generation.llm_pilot_io import validate_output_bundle, sha256_bytes
    _, manifest, _ = validate_output_bundle(raw, allowed_ids, allowed_articles)
    # Validate that the output's declared bundle hash is traceable to the prepared input.
    if manifest.get("input_bundle_sha256") != sha256_bytes(input_zip.read_bytes()):
        raise ValueError("Output bundle refers to a different input bundle")
    return import_output_bundle(raw, allowed_ids, root / "artifacts/colab/imported_llm_pilot", allowed_articles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/colab/llm_pilot_input_bundle.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/colab/llm_pilot_output_bundle.zip")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    status, path = run(args.output, args.input, args.root)
    print(f"{status}: {path}")
