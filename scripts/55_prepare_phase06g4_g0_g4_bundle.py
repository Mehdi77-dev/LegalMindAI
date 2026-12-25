"""Prepare a label-free eight-question Phase 6G.4 Colab input ZIP.

This script performs only lightweight local file/hash/FAISS checks. It never
loads BGE-M3 or a generator. Expected answers and candidate article IDs are
deliberately stripped before serialization.
"""
from __future__ import annotations

import hashlib
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import faiss
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/colab/phase06g4_g0_g4_input_bundle_corrected_v2.zip"
CANDIDATES = ROOT / "data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl"
SELECTED_IDS = [
    "G6G3_DEV_004", "G6G3_DEV_005", "G6G3_DEV_013", "G6G3_DEV_019",
    "G6G3_DEV_024", "G6G3_DEV_027", "G6G3_DEV_029", "G6G3_DEV_034",
]
DATA_FILES = [
    "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json",
]
CONFIG_FILES = [
    "configs/selected_retriever.yaml", "configs/selected_generator.yaml",
    "configs/rag_pipeline_v2_experimental.yaml",
    "configs/legal_prompts_v2_experimental.yaml", "configs/guardrails.yaml",
    "configs/operational_rag.yaml", "configs/rag_pipeline.yaml", "configs/legal_prompts.yaml",
]
SOURCE_FILES = [
    "src/__init__.py", "src/retrieval/__init__.py", "src/retrieval/rag_index.py",
    "src/generation/__init__.py", "src/generation/guardrails.py",
    "src/generation/colab_adapters.py",
    "src/generation/context_v2_experimental.py", "src/generation/prompts_v2_experimental.py",
    "src/generation/citation_validation_v2_experimental.py",
    "src/generation/guardrails_v2_experimental.py",
    # Transitive imports: guardrails -> citation_validation -> legal_prompts.
    "src/generation/citation_validation.py", "src/generation/legal_prompts.py",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_isolated_imports(contents: dict[str, bytes]) -> dict:
    """Verify local import closure and import the extracted source copy, not ROOT."""
    source_names = {name for name in contents if name.startswith("src/") and name.endswith(".py")}
    local_modules = {name[:-3].replace("/", ".") for name in source_names}
    for name in source_names:
        tree = ast.parse(contents[name].decode("utf-8", errors="strict"), filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                if node.module not in local_modules:
                    raise ValueError(f"Unbundled local import {node.module!r} referenced by {name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src.") and alias.name not in local_modules:
                        raise ValueError(f"Unbundled local import {alias.name!r} referenced by {name}")
    modules_to_import = [
        "src.retrieval.rag_index", "src.generation.colab_adapters",
        "src.generation.context_v2_experimental", "src.generation.prompts_v2_experimental",
        "src.generation.citation_validation", "src.generation.citation_validation_v2_experimental",
        "src.generation.guardrails", "src.generation.guardrails_v2_experimental",
    ]
    with tempfile.TemporaryDirectory(prefix="legalmind_phase06g4_bundle_import_") as temp:
        isolated_root = Path(temp).resolve()
        for name in source_names:
            target = isolated_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents[name])
        code = (
            "import importlib, json, pathlib, sys; "
            "root=pathlib.Path(sys.argv[1]).resolve(); sys.path.insert(0,str(root)); "
            f"mods={modules_to_import!r}; loaded=[importlib.import_module(n) for n in mods]; "
            "bad=[(m.__name__,str(pathlib.Path(m.__file__).resolve())) for m in loaded "
            "if root not in pathlib.Path(m.__file__).resolve().parents]; "
            "assert not bad, bad; "
            "assert not any(n=='torch' or n.startswith(('transformers','sentence_transformers')) "
            "for n in sys.modules), 'model framework was imported'; "
            "print(json.dumps({'status':'passed','modules':[m.__name__ for m in loaded]," 
            "'import_root':str(root),'model_framework_imported':False}))"
        )
        proc = subprocess.run([sys.executable, "-I", "-c", code, str(isolated_root)],
                              cwd=str(isolated_root), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("Isolated bundle import check failed:\n" + proc.stdout + "\n" + proc.stderr)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        result["local_import_closure"] = "passed"
        return result


def main() -> None:
    missing = [str(ROOT / p) for p in DATA_FILES + CONFIG_FILES + SOURCE_FILES if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required bundle files: {missing}")
    selected_cfg = yaml.safe_load((ROOT / "configs/selected_retriever.yaml").read_text(encoding="utf-8"))
    generator_cfg = yaml.safe_load((ROOT / "configs/selected_generator.yaml").read_text(encoding="utf-8"))
    experiment_cfg = yaml.safe_load((ROOT / "configs/rag_pipeline_v2_experimental.yaml").read_text(encoding="utf-8"))
    prompt_cfg = yaml.safe_load((ROOT / "configs/legal_prompts_v2_experimental.yaml").read_text(encoding="utf-8"))
    if experiment_cfg.get("experiment", {}).get("split") != "dev_only":
        raise ValueError("Phase 6G.2 experiment config is not dev_only")
    if experiment_cfg.get("experiment", {}).get("question_count") != 8:
        raise ValueError("Phase 6G.2 config must specify eight questions")
    retriever = experiment_cfg.get("retrieval", {})
    generator = experiment_cfg.get("generator", {})
    if (retriever.get("model_id"), retriever.get("revision"), retriever.get("dimension")) != (
        selected_cfg["primary"]["model_id"], selected_cfg["primary"]["revision"], selected_cfg["primary"]["dimension"]
    ):
        raise ValueError("Experimental retrieval configuration differs from selected retriever")
    selected_generator = generator_cfg["selected_generator"]
    if (generator.get("model_id"), generator.get("revision"), generator.get("precision")) != (
        selected_generator["model_id"], selected_generator["revision"], selected_generator["precision"]
    ):
        raise ValueError("Experimental generator differs from selected Qwen 3B profile")
    if (generator.get("model_id"), generator.get("revision")) != (
        prompt_cfg["comparison_protocol"]["model_id"], prompt_cfg["comparison_protocol"]["revision"]
    ):
        raise ValueError("Prompt and generator model identity/revision differ")
    if generator.get("precision") != "fp16" or generator.get("do_sample") is not False:
        raise ValueError("G0-G4 requires Qwen FP16 and deterministic decoding")
    if experiment_cfg.get("experiment", {}).get("no_generation_performed") is not True:
        raise ValueError("The experimental config must still mark execution as not performed")
    for relative, expected in experiment_cfg.get("baseline_config_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path.read_bytes()) != expected:
            raise ValueError(f"Phase 6G.2 baseline configuration fingerprint mismatch: {relative}")
    for relative, expected in experiment_cfg.get("baseline_code_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path.read_bytes()) != expected:
            raise ValueError(f"Phase 6G.2 baseline code fingerprint mismatch: {relative}")

    records = read_jsonl(CANDIDATES)
    by_id = {str(r.get("question_id")): r for r in records}
    if len(by_id) != len(records) or set(SELECTED_IDS) - set(by_id):
        raise ValueError("Candidate IDs are duplicated or one of the eight selected IDs is missing")
    chosen = [by_id[qid] for qid in SELECTED_IDS]
    if any(r.get("split") != "dev_candidate" or r.get("annotation_status") != "pending" for r in chosen):
        raise ValueError("Only pending dev_candidate questions may enter this bundle")
    # The notebook gets no expected answer, article IDs, grades, labels, or supporting annotations.
    question_rows = [{"question_id": r["question_id"], "question": r["question"]} for r in chosen]
    if any(set(r) != {"question_id", "question"} for r in question_rows):
        raise ValueError("Question-only row contract violated")

    effective = yaml.safe_load((ROOT / "configs/operational_rag.yaml").read_text(encoding="utf-8"))
    expected_hashes = {
        DATA_FILES[0]: effective["retriever"]["artifacts"]["index"]["sha256"],
        DATA_FILES[1]: effective["retriever"]["artifacts"]["row_mapping"]["sha256"],
        DATA_FILES[2]: effective["retriever"]["artifacts"]["canonical_chunks"]["sha256"],
    }
    for relative, expected in expected_hashes.items():
        if sha256((ROOT / relative).read_bytes()) != expected:
            raise ValueError(f"Protected artifact SHA mismatch: {relative}")
    manifest_data = json.loads((ROOT / DATA_FILES[4]).read_text(encoding="utf-8"))
    eligible_manifest = manifest_data.get("files", {}).get("retrieval_eligible.jsonl", {})
    if sha256((ROOT / DATA_FILES[3]).read_bytes()) != eligible_manifest.get("sha256"):
        raise ValueError("Eligible article file SHA mismatch")
    chunks = read_jsonl(ROOT / DATA_FILES[2])
    mapping = read_jsonl(ROOT / DATA_FILES[1])
    articles = read_jsonl(ROOT / DATA_FILES[3])
    index = faiss.read_index(str(ROOT / DATA_FILES[0]))
    if len(chunks) != 1999 or len(mapping) != 1999 or index.ntotal != 1999 or index.d != 1024:
        raise ValueError("FAISS/chunks/mapping count or dimension mismatch")
    if len(articles) != 1944 or any(a.get("eligible_for_reliable_retrieval") is not True for a in articles):
        raise ValueError("Eligible parent inventory mismatch")
    eligible_ids = {a["article_id"] for a in articles}
    if any(c.get("parent_article_id") not in eligible_ids for c in chunks):
        raise ValueError("A canonical chunk has no eligible parent")
    if any(a.get("document_id") == "CON_LAW_31_08" or a.get("legal_domain") == "consumer_protection" for a in articles):
        raise ValueError("OCR-excluded consumer-protection article found")

    dynamic_rows = ("\n".join(json.dumps(r, ensure_ascii=False) for r in question_rows) + "\n").encode("utf-8")
    contents = {p: (ROOT / p).read_bytes() for p in DATA_FILES + CONFIG_FILES + SOURCE_FILES}
    contents["phase06g4_questions.jsonl"] = dynamic_rows
    import_check = validate_isolated_imports(contents)
    member_manifest = {p: {"size": len(b), "sha256": sha256(b)} for p, b in contents.items()}
    bundle_manifest = {
        "bundle_type": "legalmind_phase06g4_g0_g4_input", "bundle_version": 1,
        "dataset_version": "1.1.0-candidate", "question_count": 8,
        "question_ids": SELECTED_IDS, "test_questions_included": 0,
        "annotations_included": False, "expected_answers_included": False,
        "candidate_article_ids_included": False, "retrieval_mode": "dynamic_bge_m3_faiss",
        "generator_model_id": generator["model_id"], "generator_revision": generator["revision"],
        "experiment_config": "configs/rag_pipeline_v2_experimental.yaml",
        "isolated_import_check": import_check,
        "members": member_manifest,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
        archive.writestr("bundle_manifest.json", (json.dumps(bundle_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    temp.replace(OUTPUT)
    print(json.dumps({"status": "prepared", "path": str(OUTPUT), "sha256": sha256(OUTPUT.read_bytes()),
                      "questions": 8, "labels_sent_to_model": False, "test_questions": 0,
                      "max_generation_attempts": 40}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
