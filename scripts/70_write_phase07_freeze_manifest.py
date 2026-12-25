"""Write the code/config/artifact freeze record after the preflight script passes."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE_OUTPUT = ROOT / "reports/phase07/phase07_freeze_manifest.json"
FROZEN = [
    "configs/phase07_frozen_protocol.yaml", "configs/phase06g6_delivery_candidate.yaml",
    "configs/phase06g6_publication_policy.yaml", "configs/corpus_scope_phase06g6.yaml",
    "configs/document_attribution_aliases.yaml", "configs/model_revisions.yaml",
    "configs/legal_prompts.yaml", "configs/selected_retriever.yaml", "configs/selected_generator.yaml",
    "configs/guardrails.yaml",
    "configs/operational_rag.yaml", "configs/rag_pipeline.yaml",
    "artifacts/versions/indexes_v1.1.0_candidate/multilingual_e5_small.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/multilingual_e5_base.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl",
    "artifacts/versions/indexes_v1.1.0_candidate/faiss_index_manifest.json",
    "artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json",
    "src/analysis/phase07_colab_runner.py", "src/retrieval/bm25_hybrid.py",
    "src/retrieval/rag_index.py", "src/generation/rag_pipeline.py", "src/generation/rag_pipeline_delivery.py",
    "src/generation/rag_service.py", "src/generation/rag_service_phase06g6.py",
    "src/generation/phase06g6_evaluation.py", "src/generation/guardrails.py",
    "src/generation/guardrails_v3_experimental.py", "src/generation/citation_validation.py",
    "src/generation/citation_validation_v2_experimental.py", "src/generation/citation_attribution.py",
    "src/generation/citation_evidence_v3_experimental.py", "src/generation/legal_prompts.py",
    "src/generation/publication_contract_v2_experimental.py", "src/generation/colab_adapters.py",
    "artifacts/phase07_source_preservation/rag_pipeline_pre_split_95f1ea7c88fe96a3595b447152fcf2e1f5086fef26f7a2a9b6c0fd5720a98e7c.py",
    "scripts/67_prepare_phase07_bundle.py", "scripts/68_import_phase07_results.py",
    "scripts/69_analyze_phase07_results.py", "scripts/70_write_phase07_freeze_manifest.py",
    "scripts/71_phase07_preflight_freeze.ps1", "scripts/validate_notebook_cells.py",
    "scripts/72_finalize_phase07_smoke.ps1",
    "tests/test_phase07_bundle_runtime_preflight.py",
    "notebooks/15_phase07_final_evaluation_colab.ipynb",
]


def main() -> int:
    prior_manifests = []
    if BASE_OUTPUT.is_file():
        prior_manifests.append(BASE_OUTPUT)
    prior_manifests.extend(path for path in (ROOT / "reports/phase07").glob("phase07_freeze_manifest_rev*.json")
                           if path.is_file())
    previous = None
    previous_revision = 0
    for path in prior_manifests:
        prior = json.loads(path.read_text(encoding="utf-8"))
        revision = int(prior.get("revision", 1))
        if revision > previous_revision:
            previous, previous_revision = path, revision
    missing = [name for name in FROZEN if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot freeze; files missing: {missing}")
    file_records = {}
    for name in FROZEN:
        raw = (ROOT / name).read_bytes()
        file_records[name] = {"size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    packages = {}
    for name in ("numpy", "PyYAML", "faiss-cpu", "pytest", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    if previous:
        old = json.loads(previous.read_text(encoding="utf-8"))
        same_freeze = (old.get("protocol_id") == "legalmind_phase07_final_evaluation_v1"
            and old.get("files") == file_records
            and old.get("python") == sys.version
            and old.get("platform") == platform.platform()
            and old.get("effective_local_packages") == packages
            and old.get("status") == "ready_for_final_test"
            and old.get("test_opened") is False)
        if same_freeze:
            print(json.dumps({"status": "already_exists_identical", "path": str(previous),
                              "frozen_files": len(file_records), "test_opened": False}, ensure_ascii=False))
            return 0
    revision = previous_revision + 1 if previous else 1
    output = (ROOT / "reports/phase07" / f"phase07_freeze_manifest_rev{revision}.json") if revision > 1 else BASE_OUTPUT
    record = {
        "schema_version": "1.0", "protocol_id": "legalmind_phase07_final_evaluation_v1",
        "revision": revision,
        "supersedes": ({"path": str(previous.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": hashlib.sha256(previous.read_bytes()).hexdigest()} if previous else None),
        "revision_reason": ("Phase 7 delivery repair: preserve the pinned Phase 6F pipeline byte-for-byte, isolate delivery diagnostics, and make the smoke exercise and export the actual RAG path." if previous else None),
        "status": "ready_for_final_test", "local_preflight": "passed",
        "test_opened": False, "test_bundle_created": False, "test_results_computed": False,
        "annotations_status": "candidate_pending_unless_human_review_is_documented",
        "metrics_interpretation": "evaluation against available candidate references; not legal validation",
        "python": sys.version, "platform": platform.platform(), "effective_local_packages": packages,
        "files": file_records,
        "note": "This freeze records code/config/artifacts only. It does not authorize or contain test questions. Final test bundle creation remains a separate explicit command.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        raise FileExistsError(f"Existing freeze manifest differs; refusing overwrite: {output}")
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "path": str(output),
                      "frozen_files": len(file_records), "test_opened": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
