"""Prepare label-free Phase 7 Colab inputs; test mode is explicit and gated."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
FREEZE_BASE = ROOT / "reports/phase07/phase07_freeze_manifest.json"
QUESTION_FILE = ROOT / "data/evaluation/retrieval_questions.jsonl"
ARTIFACTS = [
    "artifacts/versions/indexes_v1.1.0_candidate/multilingual_e5_small.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/multilingual_e5_base.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl",
    "artifacts/versions/indexes_v1.1.0_candidate/faiss_index_manifest.json",
    "artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json",
]
CONFIGS = [
    "configs/model_revisions.yaml", "configs/phase07_frozen_protocol.yaml",
    "configs/phase06g6_delivery_candidate.yaml", "configs/corpus_scope_phase06g6.yaml",
    "configs/document_attribution_aliases.yaml", "configs/phase06g6_publication_policy.yaml",
    "configs/legal_prompts.yaml", "configs/operational_rag.yaml",
    # The delivery service verifies and depends on these candidate configs too.
    "configs/selected_retriever.yaml", "configs/selected_generator.yaml",
    "configs/rag_pipeline.yaml", "configs/guardrails.yaml",
]
MODULES = [
    "src/__init__.py", "src/analysis/__init__.py", "src/analysis/phase07_colab_runner.py",
    "src/retrieval/__init__.py", "src/retrieval/rag_index.py",
    "src/retrieval/bm25_hybrid.py", "src/generation/__init__.py",
    "src/generation/rag_pipeline.py", "src/generation/rag_pipeline_delivery.py", "src/generation/rag_service.py",
    "src/generation/rag_service_phase06g6.py", "src/generation/phase06g6_evaluation.py",
    "src/generation/guardrails.py", "src/generation/guardrails_v3_experimental.py",
    "src/generation/citation_validation.py", "src/generation/legal_prompts.py",
    "src/generation/citation_validation_v2_experimental.py",
    "src/generation/citation_attribution.py", "src/generation/citation_evidence_v3_experimental.py",
    "src/generation/publication_contract_v2_experimental.py", "src/generation/colab_adapters.py",
]
FORBIDDEN_KEYS = {
    "answerable", "expected_article_ids", "candidate_article_ids", "relevance_grades",
    "supporting_passages", "expected_answer", "expected_answer_elements", "reference_answer",
    "gold_answer", "human_review_decision", "annotation_status",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def latest_freeze_manifest() -> Path | None:
    candidates = ([FREEZE_BASE] if FREEZE_BASE.is_file() else [])
    candidates.extend((ROOT / "reports/phase07").glob("phase07_freeze_manifest_rev*.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: int(json.loads(path.read_text(encoding="utf-8")).get("revision", 1)))


def safe_member(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe bundle path: {name}")


def validate_import_closure(root: Path = ROOT) -> dict[str, object]:
    missing = [name for name in MODULES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing local import-closure files: {missing}")
    with tempfile.TemporaryDirectory(prefix="legalmind_phase07_import_") as tmp:
        isolated = Path(tmp)
        for name in MODULES:
            target = isolated / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        probe = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import src.retrieval.bm25_hybrid, src.retrieval.rag_index; "
            "import src.generation.rag_pipeline, src.generation.rag_pipeline_delivery; "
            "import src.generation.rag_service, src.generation.rag_service_phase06g6; "
            "import src.generation.colab_adapters, src.analysis.phase07_colab_runner; "
            "print('isolated_imports_ok')"
        )
        proc = subprocess.run([sys.executable, "-I", "-c", probe, str(isolated)],
                              cwd=isolated, capture_output=True, text=True, encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(f"Isolated import closure failed ({proc.returncode}):\n{proc.stderr}")
        if "isolated_imports_ok" not in proc.stdout:
            raise RuntimeError("Isolated import probe returned no success marker")
    validate_frozen_configurations(root)
    return {"isolated_root": True, "model_framework_loaded": False, "modules": len(MODULES),
            "frozen_configuration_and_sha_checks": "passed"}


def validate_frozen_configurations(root: Path = ROOT) -> None:
    def load(relative: str):
        return yaml.safe_load((root / relative).read_text(encoding="utf-8-sig"))
    retrieval = load("configs/selected_retriever.yaml")["primary"]
    generator = load("configs/selected_generator.yaml")["selected_generator"]
    operational = load("configs/operational_rag.yaml")
    candidate = load("configs/phase06g6_delivery_candidate.yaml")
    protocol = load("configs/phase07_frozen_protocol.yaml")
    prompt = load("configs/legal_prompts.yaml")["variants"]["P0"]
    revisions = load("configs/model_revisions.yaml")["model_revisions"]["models"]
    integrity_refs = []
    for name, item in candidate.get("retriever", {}).get("artifacts", {}).items():
        integrity_refs.append({"path": item.get("path"), "sha256": item.get("sha256"),
                               "source": f"candidate.retriever.artifacts.{name}"})
    for section in ("files", "modules"):
        for index, item in enumerate(candidate.get("integrity", {}).get(section, [])):
            integrity_refs.append({"path": item.get("path"), "sha256": item.get("sha256"),
                                   "source": f"candidate.integrity.{section}[{index}]"})
    declared_modules = {item.get("path") for item in candidate.get("integrity", {}).get("modules", [])}
    for relative in MODULES:
        if relative not in declared_modules:
            integrity_refs.append({"path": relative, "sha256": None,
                                   "source": "candidate.integrity.modules missing transitive dependency"})
    integrity_refs.extend([
        {"path": candidate["generator"].get("prompt_config"),
         "sha256": candidate["generator"].get("prompt_sha256"), "source": "candidate.generator.prompt_sha256"},
        {"path": candidate["generator"].get("prompt_config"),
         "sha256": protocol.get("generation", {}).get("prompt_sha256"), "source": "protocol.generation.prompt_sha256"},
    ])
    validate_integrity_references(root, integrity_refs)
    if (candidate["retriever"]["model_id"], candidate["retriever"]["revision"], candidate["retriever"]["dimension"], candidate["retriever"]["index_type"]) != (retrieval["model_id"], retrieval["revision"], retrieval["dimension"], retrieval["index_type"]):
        raise ValueError("Candidate retriever differs from selected_retriever.yaml")
    if (candidate["generator"]["model_id"], candidate["generator"]["revision"]) != (generator["model_id"], generator["revision"]):
        raise ValueError("Candidate generator differs from selected_generator.yaml")
    if (candidate["generator"]["model_id"], candidate["generator"]["revision"], candidate["generator"]["prompt_variant"], candidate["generator"]["prompt_sha256"], candidate["generator"]["max_new_tokens"], candidate["generator"]["input_budget_tokens"], candidate["generator"]["do_sample"]) != (protocol["generation"]["model_id"], protocol["generation"]["revision"], protocol["generation"]["prompt_variant"], protocol["generation"]["prompt_sha256"], protocol["generation"]["max_new_tokens"], protocol["generation"]["input_budget_tokens"], protocol["generation"]["do_sample"]):
        raise ValueError("Candidate generator does not match frozen Phase 7 protocol")
    validate_p0_integrity(candidate["generator"], prompt["system"], root / "configs/legal_prompts.yaml",
                          protocol_sha256=protocol["generation"].get("prompt_sha256"))
    if candidate["generator"]["precision"] != "fp16" or candidate["context"]["input_budget_tokens"] != 2048 or candidate["generator"]["max_new_tokens"] != 512 or candidate["generator"]["do_sample"] is not False:
        raise ValueError("Candidate precision, context budget, decoding or output limit differs from frozen protocol")
    if candidate["guardrails"]["publication_policy_version"] != "phase06g6_publication_v2" or candidate["guardrails"]["cosine_threshold_enabled"] is not False:
        raise ValueError("Candidate publication policy/threshold differs from the frozen profile")
    if candidate["dataset"]["version"] != "1.1.0-candidate" or candidate["dataset"]["canonical_chunks"] != 1999 or candidate["dataset"]["eligible_articles"] != 1944:
        raise ValueError("Candidate corpus metadata is inconsistent")
    for method in protocol["retrieval"]["methods"]:
        if method.get("type") == "dense":
            model = next(value for value in revisions.values() if value["model_id"] == method["model_id"])
            if model["commit_hash"] != method["revision"] or int(model["dimension"]) != int(method["dimension"]):
                raise ValueError(f"Model revision/dimension mismatch: {method['id']}")
    index_manifest = json.loads((root / "artifacts/versions/indexes_v1.1.0_candidate/faiss_index_manifest.json").read_text(encoding="utf-8-sig"))
    if index_manifest.get("dataset_version") != "1.1.0-candidate" or int(index_manifest.get("chunk_count", -1)) != 1999:
        raise ValueError("FAISS index manifest has the wrong dataset version/count")
    mapping_path = root / "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl"
    if hashlib.sha256(mapping_path.read_bytes()).hexdigest() != index_manifest.get("mapping_sha256"):
        raise ValueError("FAISS mapping SHA differs from index manifest")
    index_names = {"M2_E5S": "multilingual_e5_small", "M3_E5B": "multilingual_e5_base", "M4_BGE": "bge_m3"}
    for method, index_key in index_names.items():
        frozen_method = next(item for item in protocol["retrieval"]["methods"] if item["id"] == method)
        item = index_manifest["indexes"][index_key]
        index_path = root / f"artifacts/versions/indexes_v1.1.0_candidate/{index_key}.faiss"
        if (int(item["dimension"]) != int(frozen_method["dimension"])
                or int(item["ntotal"]) != 1999
                or item["model_revision"] != frozen_method["revision"]
                or hashlib.sha256(index_path.read_bytes()).hexdigest() != item["sha256"]):
            raise ValueError(f"FAISS index manifest/artifact mismatch: {index_key}")
    embedding_manifest = json.loads((root / "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json").read_text(encoding="utf-8-sig"))
    if (embedding_manifest.get("dataset_version") != "1.1.0-candidate"
            or embedding_manifest.get("article_count") != 1944
            or embedding_manifest.get("chunk_count") != 1999):
        raise ValueError("Embedding manifest metadata mismatch")


def validate_integrity_references(root: Path, references: list[dict]) -> None:
    """Validate every declared SHA and report all malformed/mismatched entries."""
    issues = []
    for item in references:
        relative = item.get("path")
        expected = str(item.get("sha256", ""))
        source = item.get("source", "integrity reference")
        if not isinstance(relative, str) or not relative:
            issues.append(f"{source}: missing path; expected SHA={expected!r}")
            continue
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            issues.append(f"{source}: unsafe path={relative!r}; expected SHA={expected!r}")
            continue
        if path.is_file():
            calculated = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            calculated = "MISSING"
        if item.get("sha256") is None:
            issues.append(f"{source} ({relative}): no declared SHA; calculated={calculated}")
            continue
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            issues.append(f"{source} ({relative}): malformed SHA expected={expected!r} length={len(expected)}, calculated={calculated}")
        elif calculated == "MISSING" or expected.lower() != calculated:
            issues.append(f"{source} ({relative}): expected={expected.lower()}, calculated={calculated}")
    if issues:
        raise ValueError("Declared integrity validation failed; all issues follow:\n- " + "\n- ".join(issues))


def validate_p0_integrity(generator: dict, canonical_p0_text: str, prompt_config_path: Path,
                          *, protocol_sha256: str | None = None) -> None:
    """Validate service P0 text and the configured raw-file SHA contract.

    prompt_sha256 and the matching integrity.files entry both identify the exact
    UTF-8 YAML file bytes. They do not hash a parsed YAML object or prompt text.
    """
    service_text = generator.get("system")
    if not isinstance(service_text, str) or service_text.strip() != canonical_p0_text.strip():
        raise ValueError("Candidate generator.system differs from canonical legal_prompts.yaml variants.P0.system")
    calculated = hashlib.sha256(prompt_config_path.read_bytes()).hexdigest()
    expected = str(generator.get("prompt_sha256", "")).lower()
    if len(expected) != 64 or expected != calculated:
        raise ValueError(f"Candidate P0 config SHA mismatch: expected={expected!r}, calculated={calculated}")
    if protocol_sha256 is not None and str(protocol_sha256).lower() != calculated:
        raise ValueError(f"Frozen protocol P0 config SHA mismatch: expected={protocol_sha256!r}, calculated={calculated}")


def _read_final_test_questions() -> list[dict[str, str]]:
    rows = []
    with QUESTION_FILE.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            qid, question = row.get("question_id"), row.get("question")
            if not isinstance(qid, str) or not qid or not isinstance(question, str) or not question.strip():
                raise ValueError(f"Invalid test question identity/text at source line {line_no}")
            rows.append({"question_id": qid, "question": question, "split": "test"})
    if len(rows) != 36 or len({row["question_id"] for row in rows}) != 36:
        raise ValueError(f"Frozen test inventory must contain 36 unique questions; got {len(rows)}")
    return rows


def prepare(mode: str, confirm_final_test: bool = False,
            output_bundle: str | Path | None = None) -> Path:
    validate_frozen_configurations(ROOT)
    if mode == "dev_smoke":
        questions = [{"question_id": "SMOKE_SYNTH_001",
                      "question": "Quels éléments des passages documentaires décrivent les obligations d'un salarié ?",
                      "split": "dev_smoke", "synthetic": True}]
    else:
        if not confirm_final_test:
            raise ValueError("Final test bundle requires --confirm-final-test")
        freeze_path = latest_freeze_manifest()
        if freeze_path is None:
            raise FileNotFoundError("Freeze manifest missing")
        frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
        if frozen.get("status") != "ready_for_final_test" or frozen.get("test_opened") is not False:
            raise ValueError("Freeze manifest is not ready, or test was already opened")
        for relative, item in frozen.get("files", {}).items():
            path = ROOT / relative
            if not path.is_file() or sha256(path.read_bytes()) != item.get("sha256"):
                raise ValueError(f"File differs from frozen SHA manifest {freeze_path.name}: {relative}")
        questions = _read_final_test_questions()

    payload: dict[str, bytes] = {
        "questions.jsonl": ("\n".join(json.dumps(row, ensure_ascii=False) for row in questions) + "\n").encode("utf-8")
    }
    for name in ARTIFACTS + CONFIGS + MODULES:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"Required bundle input missing: {name}")
        payload[name] = path.read_bytes()
    for name, raw in payload.items():
        safe_member(name)
        if name == "questions.jsonl":
            for record in (json.loads(line) for line in raw.decode("utf-8").splitlines() if line):
                forbidden = FORBIDDEN_KEYS.intersection(record)
                if forbidden:
                    raise ValueError(f"Reference annotation leaked to Colab: {sorted(forbidden)}")

    protocol = yaml.safe_load(payload["configs/phase07_frozen_protocol.yaml"].decode("utf-8"))
    if protocol.get("status") != "prepared_pending_local_preflight":
        raise ValueError("Unexpected Phase 7 protocol status")
    manifest = {
        "schema_version": "1.0", "bundle_type": "legalmind_phase07_input",
        "mode": mode, "selected_split": "test" if mode == "final_test" else "dev_smoke",
        "question_count": len(questions), "test_questions_included": mode == "final_test",
        "annotations_included": False, "judgments_included": False,
        "expected_articles_included": False, "labels_sent_to_colab": False,
        "dataset_version": "1.1.0-candidate", "protocol_id": protocol["protocol_id"],
        "files": {name: {"size_bytes": len(raw), "sha256": sha256(raw)} for name, raw in payload.items()},
    }
    out_name = ("phase07_dev_smoke_input_bundle_corrected_v2.zip" if mode == "dev_smoke"
                else "phase07_test_final_input_bundle.zip")
    output = Path(output_bundle).resolve() if output_bundle else ROOT / "artifacts/colab" / out_name
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        try:
            # Reuse the runner's canonical manifest/member/schema validator.
            # This branch only reads an existing ZIP; it never replaces it.
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from src.analysis.phase07_colab_runner import _check_bundle

            with zipfile.ZipFile(output) as existing:
                existing_manifest, existing_payload = _check_bundle(existing, mode)
        except Exception as exc:
            raise FileExistsError(f"Existing bundle is not a valid matching bundle; refusing overwrite: {output}: {exc}") from exc
        if existing_manifest == manifest and existing_payload == payload:
            print(json.dumps({"status": "already_exists_identical", "path": str(output),
                              "sha256": sha256(output.read_bytes()),
                              "selected_split": manifest["selected_split"], "questions": len(questions),
                              "annotations_included": False}, ensure_ascii=False, indent=2))
            return output
        raise FileExistsError(f"Existing bundle differs from current verified inputs; refusing overwrite: {output}")
    tmp = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, raw in payload.items():
                archive.writestr(name, raw)
            archive.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(json.dumps({"status": "created", "path": str(output), "sha256": sha256(output.read_bytes()),
                      "selected_split": manifest["selected_split"], "questions": len(questions),
                      "annotations_included": False}, ensure_ascii=False, indent=2))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dev_smoke", "final_test"), default="dev_smoke")
    parser.add_argument("--confirm-final-test", action="store_true",
                        help="Explicitly open and prepare test questions after the freeze manifest is ready")
    parser.add_argument("--output-bundle", type=Path,
                        help="Write to an explicit new path; existing files are never overwritten")
    parser.add_argument("--self-test", action="store_true", help="Test isolated local import closure only")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(validate_import_closure(), ensure_ascii=False))
        return 0
    if args.mode == "final_test" and not args.confirm_final_test:
        raise ValueError("Select --confirm-final-test only after freeze and explicit approval")
    prepare(args.mode, args.confirm_final_test, args.output_bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
