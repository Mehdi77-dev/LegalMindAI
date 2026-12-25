from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/56_import_phase06g4_g0_g4_results.py"
SPEC = importlib.util.spec_from_file_location("phase06g4_importer", SCRIPT)
assert SPEC and SPEC.loader
IMPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IMPORTER)

HOTFIX_PATHS = {
    "src/generation/citation_validation.py",
    "src/generation/legal_prompts.py",
}
INPUT_DIGEST = "f6d2758b143e36eb8cbbe106cd610d764ee2b5bf268326a5ac21ed8e949a7ae6"


def _baseline_hashes() -> dict[str, str]:
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in HOTFIX_PATHS
    }


def test_help_succeeds_without_archives() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0
    assert "--input-zip" in completed.stdout
    assert "--output-zip" in completed.stdout


def test_original_bundle_with_documented_hotfix_provenance_is_accepted() -> None:
    hashes = _baseline_hashes()
    manifest = {
        "bundle_hotfix_provenance": {
            "applied_to_original_bundle": True,
            "input_bundle_sha256": INPUT_DIGEST,
            "reason": "modules uploaded after validating original bundle",
            "files": [{"path": path, "sha256": hashes[path]} for path in sorted(HOTFIX_PATHS)],
        }
    }
    accepted = IMPORTER.resolve_hotfix_provenance(
        manifest, {}, INPUT_DIGEST, set(), hashes, ROOT
    )
    assert {item["path"] for item in accepted} == HOTFIX_PATHS


def test_wrong_input_digest_is_rejected() -> None:
    hashes = _baseline_hashes()
    manifest = {
        "bundle_hotfix_provenance": {
            "applied_to_original_bundle": True,
            "input_bundle_sha256": "0" * 64,
            "files": [{"path": path, "sha256": hashes[path]} for path in sorted(HOTFIX_PATHS)],
        }
    }
    with pytest.raises(ValueError, match="exact input bundle"):
        IMPORTER.resolve_hotfix_provenance(manifest, {}, INPUT_DIGEST, set(), hashes, ROOT)


def test_corrected_bundle_without_additional_hotfix_is_accepted() -> None:
    manifest = {
        "bundle_hotfix_provenance": {
            "applied_to_original_bundle": False,
            "input_bundle_sha256": "a" * 64,
            "files": [],
        }
    }
    assert IMPORTER.resolve_hotfix_provenance(
        manifest, {}, "a" * 64, HOTFIX_PATHS, _baseline_hashes(), ROOT
    ) == []
    assert IMPORTER.resolve_hotfix_provenance(
        {}, {}, "a" * 64, HOTFIX_PATHS, _baseline_hashes(), ROOT
    ) == []


def test_missing_provenance_for_original_bundle_is_rejected() -> None:
    with pytest.raises(ValueError, match="omits bundle_hotfix_provenance"):
        IMPORTER.resolve_hotfix_provenance({}, {}, INPUT_DIGEST, set(), _baseline_hashes(), ROOT)


def test_import_idempotence_marker(tmp_path: Path) -> None:
    digest = "b" * 64
    destination = tmp_path / digest
    destination.mkdir()
    marker = destination / "import_manifest.json"
    marker.write_text(json.dumps({"output_bundle_sha256": digest}), encoding="utf-8")
    assert IMPORTER.is_already_imported(destination, digest)
    assert not IMPORTER.is_already_imported(destination, "c" * 64)

