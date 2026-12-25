"""Validate a future dev-only Phase 7 result ZIP without opening test data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import PurePosixPath
import zipfile


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", help="Future Phase 7 ZIP export; no test bundle accepted")
    args = parser.parse_args()
    with zipfile.ZipFile(args.bundle) as archive:
        names = archive.namelist()
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe ZIP member path: {name}")
        if "run_manifest.json" not in names or "phase07_results.jsonl" not in names:
            raise ValueError("ZIP must contain run_manifest.json and phase07_results.jsonl")
        manifest_bytes = archive.read("run_manifest.json")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        results_bytes = archive.read("phase07_results.jsonl")
        if manifest.get("split") != "dev":
            raise ValueError("Only dev result bundles are accepted by this preparation validator")
        if int(manifest.get("test_questions", -1)) != 0:
            raise ValueError("Manifest reports test questions; rejecting bundle")
        if manifest.get("annotations_included") is not False:
            raise ValueError("Labels/annotations must not be included in the execution bundle")
        expected_sha = manifest.get("results_sha256")
        if not expected_sha or sha256(results_bytes) != expected_sha:
            raise ValueError("Results SHA-256 missing or does not match manifest")
        rows = [json.loads(line) for line in results_bytes.decode("utf-8").splitlines() if line.strip()]
        if int(manifest.get("record_count", -1)) != len(rows):
            raise ValueError("Record count does not match manifest")
        seen: set[tuple[str, str]] = set()
        for row in rows:
            qid, condition = str(row.get("question_id", "")), str(row.get("condition", ""))
            if not qid or not condition or "TEST" in qid.upper():
                raise ValueError("Empty question/condition or test ID found")
            if (qid, condition) in seen:
                raise ValueError(f"Duplicate question/condition pair: {qid}/{condition}")
            seen.add((qid, condition))
            if not isinstance(row.get("public"), dict) or not isinstance(row.get("audit"), dict):
                raise ValueError("Each result must preserve public and audit envelopes")
            audit = row["audit"]
            for field in ("raw_response", "publication", "latency_ms", "token_counts", "runtime_versions", "configuration_provenance"):
                if field not in audit:
                    raise ValueError(f"Missing audit field: {field}")
        print(json.dumps({"status": "valid_dev_bundle", "records": len(rows), "test_records": 0,
                          "results_sha256": expected_sha}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
