"""Prepare the label-free Phase 6G.5 Colab input bundle (no model loading)."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import faiss
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/colab/phase06g5_g0_g1_input_bundle.zip"
QUESTION_FILE = ROOT / "data/evaluation/candidates/phase06g5_g0_g1_dev16_candidate.jsonl"
DATA_FILES = [
    "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json",
]
CONFIG_FILES = [
    "configs/selected_retriever.yaml", "configs/selected_generator.yaml",
    "configs/operational_rag.yaml", "configs/rag_pipeline.yaml", "configs/legal_prompts.yaml",
    "configs/guardrails.yaml", "configs/rag_pipeline_v2_experimental.yaml",
    "configs/legal_prompts_v2_experimental.yaml", "configs/phase06g5_g0_g1_confirmation.yaml",
    "configs/document_attribution_aliases.yaml", "configs/phase06g5_publication_policy.yaml",
]
SOURCE_FILES = [
    "src/__init__.py", "src/retrieval/__init__.py", "src/retrieval/rag_index.py",
    "src/generation/__init__.py", "src/generation/guardrails.py", "src/generation/colab_adapters.py",
    "src/generation/context_v2_experimental.py", "src/generation/prompts_v2_experimental.py",
    "src/generation/legal_prompts.py", "src/generation/citation_validation.py",
    "src/generation/citation_validation_v2_experimental.py", "src/generation/guardrails_v2_experimental.py",
    "src/generation/citation_attribution.py", "src/generation/publication_contract.py",
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def check_isolated_imports(contents: dict[str, bytes]) -> dict:
    local = {n[:-3].replace("/", ".") for n in contents if n.startswith("src/") and n.endswith(".py")}
    for name, data in contents.items():
        if not name.startswith("src/") or not name.endswith(".py"):
            continue
        tree = ast.parse(data.decode("utf-8-sig"), filename=name)
        for node in ast.walk(tree):
            imported = []
            if isinstance(node, ast.ImportFrom) and node.module:
                imported = [node.module]
            elif isinstance(node, ast.Import):
                imported = [a.name for a in node.names]
            for module in imported:
                if module.startswith("src.") and module not in local:
                    raise ValueError(f"Missing transitive local import {module} from {name}")
    with tempfile.TemporaryDirectory(prefix="legalmind_g5_isolated_") as folder:
        root = Path(folder).resolve()
        for name, data in contents.items():
            if name.startswith("src/") and name.endswith(".py"):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        mods = ["src.retrieval.rag_index", "src.generation.context_v2_experimental",
                "src.generation.prompts_v2_experimental", "src.generation.citation_validation",
                "src.generation.citation_validation_v2_experimental", "src.generation.guardrails",
                "src.generation.guardrails_v2_experimental", "src.generation.citation_attribution",
                "src.generation.publication_contract", "src.generation.colab_adapters"]
        code = ("import importlib,pathlib,sys,json; root=pathlib.Path(sys.argv[1]).resolve(); "
                "sys.path.insert(0,str(root)); mods=" + repr(mods) + "; "
                "ms=[importlib.import_module(x) for x in mods]; "
                "assert all(root in pathlib.Path(m.__file__).resolve().parents for m in ms); "
                "assert not any(x=='torch' or x.startswith('transformers') for x in sys.modules); "
                "print(json.dumps({'status':'passed','modules':mods,'model_framework_imported':False}))")
        proc = subprocess.run([sys.executable, "-I", "-c", code, str(root)], cwd=root,
                              capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError("Isolated local import failed:\n" + proc.stdout + proc.stderr)
        return json.loads(proc.stdout.splitlines()[-1])


def main() -> None:
    all_paths = DATA_FILES + CONFIG_FILES + SOURCE_FILES + [str(QUESTION_FILE.relative_to(ROOT)).replace("\\", "/")]
    missing = [p for p in all_paths if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundle input files: {missing}")
    exp = yaml.safe_load((ROOT / "configs/phase06g5_g0_g1_confirmation.yaml").read_text(encoding="utf-8"))
    selected_r = yaml.safe_load((ROOT / "configs/selected_retriever.yaml").read_text(encoding="utf-8"))
    selected_g = yaml.safe_load((ROOT / "configs/selected_generator.yaml").read_text(encoding="utf-8"))
    prompts = yaml.safe_load((ROOT / "configs/legal_prompts_v2_experimental.yaml").read_text(encoding="utf-8"))
    prior_exp = yaml.safe_load((ROOT / exp["source_experiment_config"]).read_text(encoding="utf-8"))
    for group in ("baseline_config_sha256", "baseline_code_sha256"):
        for relative, digest in prior_exp.get(group, {}).items():
            path = ROOT / relative
            if not path.is_file() or sha(path.read_bytes()) != digest:
                raise ValueError(f"Preserved baseline fingerprint mismatch: {relative}")
    if exp.get("status") != "prepared_exploratory_not_run" or exp.get("split") not in (None, "dev_candidate_only"):
        raise ValueError("Unexpected experiment status/split configuration")
    if exp.get("test_questions_included") is not False or exp.get("annotations_sent_to_colab") is not False:
        raise ValueError("Bundle configuration permits test/annotation leakage")
    rev = exp["retrieval"]
    if (rev["model_id"], rev["revision"], rev["dimension"], rev["index_type"]) != (
        selected_r["primary"]["model_id"], selected_r["primary"]["revision"], 1024, "IndexFlatIP"):
        raise ValueError("Retrieval config mismatch")
    g = exp["generator"]
    sg = selected_g["selected_generator"]
    if (g["model_id"], g["revision"], g["precision"], g["do_sample"]) != (
        sg["model_id"], sg["revision"], "fp16", False):
        raise ValueError("Generator is not the selected Qwen 3B FP16 greedy configuration")
    if (g["max_new_tokens"], exp["context"]["prompt_id"], exp["context"]["prompt_revision"]) != (
        {"G0": 256, "G1": 512}, prompts["variants"]["P0"]["prompt_id"], prompts["variants"]["P0"]["revision"]):
        raise ValueError("G0/G1 must differ only by output token limit and use configured P0")
    rows = jsonl(QUESTION_FILE)
    if len(rows) != 16 or len({r.get("question_id") for r in rows}) != 16:
        raise ValueError("Expected 16 unique pending candidate questions")
    if any(r.get("split") != "dev_candidate" or r.get("annotation_status") != "pending" for r in rows):
        raise ValueError("Question file includes non-pending/non-dev candidates")
    qrows = [{"question_id": r["question_id"], "question": r["question"]} for r in rows]
    if any(not q["question"].strip() for q in qrows):
        raise ValueError("Empty question")
    effective = yaml.safe_load((ROOT / "configs/operational_rag.yaml").read_text(encoding="utf-8"))
    expected = {
        DATA_FILES[0]: effective["retriever"]["artifacts"]["index"]["sha256"],
        DATA_FILES[1]: effective["retriever"]["artifacts"]["row_mapping"]["sha256"],
        DATA_FILES[2]: effective["retriever"]["artifacts"]["canonical_chunks"]["sha256"],
    }
    contents = {p: (ROOT / p).read_bytes() for p in DATA_FILES + CONFIG_FILES + SOURCE_FILES}
    for p, digest in expected.items():
        if sha(contents[p]) != digest:
            raise ValueError(f"Protected artifact SHA mismatch: {p}")
    emb_manifest = json.loads(contents[DATA_FILES[4]].decode("utf-8"))
    eligible_hash = emb_manifest.get("files", {}).get("retrieval_eligible.jsonl", {}).get("sha256")
    if sha(contents[DATA_FILES[3]]) != eligible_hash:
        raise ValueError("Eligible corpus SHA mismatch")
    chunks, articles, mapping = [jsonl(ROOT / DATA_FILES[2]), jsonl(ROOT / DATA_FILES[3]), jsonl(ROOT / DATA_FILES[1])]
    index = faiss.read_index(str(ROOT / DATA_FILES[0]))
    if (len(chunks), len(mapping), len(articles), index.ntotal, index.d) != (1999, 1999, 1944, 1999, 1024):
        raise ValueError("Index/corpus/mapping dimensions or counts mismatch")
    eligible = {a["article_id"] for a in articles if a.get("eligible_for_reliable_retrieval") is True}
    if len(eligible) != 1944 or any(c.get("parent_article_id") not in eligible for c in chunks):
        raise ValueError("Chunk parent is absent/ineligible")
    if len({c.get("chunk_id") for c in chunks}) != len(chunks) or len({a.get("article_id") for a in articles}) != len(articles):
        raise ValueError("Duplicate chunk or article IDs")
    if sorted(m.get("row_index") for m in mapping) != list(range(index.ntotal)):
        raise ValueError("FAISS mapping row positions are not a unique contiguous range")
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    if len({m.get("chunk_id") for m in mapping}) != len(mapping):
        raise ValueError("Duplicate chunk ID in FAISS mapping")
    for m in mapping:
        c = chunk_by_id.get(m.get("chunk_id"))
        if not c or m.get("parent_article_id") != c.get("parent_article_id") or m.get("parent_article_id") not in eligible:
            raise ValueError(f"Mapping/chunk/parent mismatch at row {m.get('row_index')}")
    if {str(x.get("dataset_version")) for x in chunks} != {exp["dataset_version"]} or {str(x.get("dataset_version")) for x in articles} != {exp["dataset_version"]}:
        raise ValueError("Chunk/article dataset version mismatch")
    if any(a.get("document_id") == "CON_LAW_31_08" or a.get("legal_domain") == "consumer_protection" for a in articles):
        raise ValueError("OCR-excluded consumer protection record in eligible corpus")
    qbytes = ("\n".join(json.dumps(q, ensure_ascii=False) for q in qrows) + "\n").encode("utf-8")
    contents["phase06g5_questions.jsonl"] = qbytes
    import_check = check_isolated_imports(contents)
    manifest = {"bundle_type": "legalmind_phase06g5_g0_g1_input", "bundle_version": 1,
                "experiment_id": exp["experiment_id"], "dataset_version": exp["dataset_version"],
                "question_count": 16, "question_ids": [q["question_id"] for q in qrows],
                "test_questions_included": 0, "annotations_included": False,
                "expected_answers_included": False, "candidate_article_ids_included": False,
                "retrieval": {k: rev[k] for k in ("model_id", "revision", "dimension", "index_type")},
                "generator": {k: g[k] for k in ("model_id", "revision", "precision", "do_sample")},
                "g0_g1_max_new_tokens": g["max_new_tokens"], "isolated_import_check": import_check,
                "members": {n: {"size": len(b), "sha256": sha(b)} for n, b in contents.items()}}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for n, data in contents.items():
            z.writestr(n, data)
        z.writestr("bundle_manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    tmp.replace(OUTPUT)
    print(json.dumps({"status": "prepared", "path": str(OUTPUT), "sha256": sha(OUTPUT.read_bytes()),
                      "questions": 16, "labels_sent_to_colab": False, "test_questions": 0,
                      "isolated_import_check": import_check["status"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
