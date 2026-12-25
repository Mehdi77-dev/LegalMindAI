from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/61_import_phase06g5_results.py"
spec = importlib.util.spec_from_file_location("phase06g5_importer", SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


def make_archives(folder: Path, *, bad_input_hash: bool = False) -> tuple[Path, Path]:
    inp = folder / "input.zip"
    qbytes = ("\n".join(json.dumps({"question_id": f"DEV_{i:03}", "question": f"Question {i}"}) for i in range(16)) + "\n").encode()
    in_manifest = {"bundle_type": "legalmind_phase06g5_g0_g1_input", "question_count": 16,
        "test_questions_included": 0, "annotations_included": False,
        "members": {"phase06g5_questions.jsonl": {"size": len(qbytes), "sha256": hashlib.sha256(qbytes).hexdigest()}}}
    with zipfile.ZipFile(inp, "w") as z:
        z.writestr("phase06g5_questions.jsonl", qbytes)
        z.writestr("bundle_manifest.json", json.dumps(in_manifest))
    input_sha = hashlib.sha256(inp.read_bytes()).hexdigest()
    input_manifest_sha = hashlib.sha256(json.dumps(in_manifest).encode()).hexdigest()
    rows = []
    for i in range(16):
        for condition, limit in (("G0", 256), ("G1", 512)):
            rows.append({"question_id": f"DEV_{i:03}", "condition": condition, "generation_attempted": False,
                "generation_status": "not_attempted", "max_new_tokens": limit,
                "model_id": "Qwen/Qwen2.5-3B-Instruct", "model_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
                "included_passage_ids": [], "prompt_id": "phase06b_rag_reference",
                "prompt_revision": "phase06b_notebook_09_RAG_SYSTEM", "publication": {"publication_allowed": False, "published_response": None}})
    results = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    checkpoint = {"input_bundle_sha256": input_sha, "question_ids": [f"DEV_{i:03}" for i in range(16)]}
    checkpoint_bytes = json.dumps(checkpoint).encode()
    members = {"phase06g5_results.jsonl": results, "checkpoint.jsonl": results, "checkpoint_manifest.json": checkpoint_bytes}
    manifest = {"bundle_type": "legalmind_phase06g5_g0_g1_output", "question_count": 16, "condition_rows": 32,
        "test_questions_included": 0, "annotations_sent_to_model": False, "generation_attempts": 0,
        "model_id": "Qwen/Qwen2.5-3B-Instruct", "model_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "precision": "fp16", "do_sample": False, "completed": True,
        "retriever_model_id": "BAAI/bge-m3", "retriever_revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "members": {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in members.items()},
        "input_bundle_sha256": "0" * 64 if bad_input_hash else input_sha,
        "input_bundle_provenance": {"bundle_manifest_sha256": input_manifest_sha}}
    out = folder / "output.zip"
    with zipfile.ZipFile(out, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
        z.writestr("run_manifest.json", json.dumps(manifest))
    return inp, out


def test_output_with_exact_input_and_pair_schema_is_accepted(tmp_path: Path) -> None:
    inp, out = make_archives(tmp_path)
    with zipfile.ZipFile(inp) as z:
        input_manifest_sha = hashlib.sha256(z.read("bundle_manifest.json")).hexdigest()
    result = module.validate_output(out, hashlib.sha256(inp.read_bytes()).hexdigest(), input_manifest_sha)
    assert len(result["rows"]) == 32


def test_wrong_input_fingerprint_is_rejected(tmp_path: Path) -> None:
    inp, out = make_archives(tmp_path, bad_input_hash=True)
    import pytest
    with pytest.raises(ValueError, match="explicitly supplied input"):
        module.validate_output(out, hashlib.sha256(inp.read_bytes()).hexdigest())


def test_import_cli_is_idempotent(tmp_path: Path) -> None:
    inp, out = make_archives(tmp_path)
    dest = tmp_path / "imported"
    cmd = [sys.executable, str(SCRIPT), "--input-zip", str(inp), "--output-zip", str(out), "--destination", str(dest)]
    first = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    second = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert '"status": "imported"' in first.stdout
    assert '"status": "already_imported"' in second.stdout
