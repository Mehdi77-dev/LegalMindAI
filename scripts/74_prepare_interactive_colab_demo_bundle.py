"""Prepare a label-free, reproducible Colab bundle for interactive RAG demo.

This script performs only lightweight local integrity checks. It never loads
SentenceTransformers, Transformers, torch, or a model. Its optional self-test
imports the frozen service from an isolated extraction and drives it with
deterministic encoder/generator doubles plus the real FAISS index and corpus.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "configs/phase06g6_delivery_candidate.yaml"
EMBEDDING_MANIFEST = "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json"
FAISS_MANIFEST = "artifacts/versions/indexes_v1.1.0_candidate/faiss_index_manifest.json"
ELIGIBLE = "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl"
NOTEBOOK_DEFAULT = "notebooks/16_legalmind_interactive_colab_demo.ipynb"
DEMO_HELPER = "src/analysis/colab_interactive_demo.py"
FORBIDDEN_PATH_PARTS = {"test", "tests", "evaluation", "benchmark"}
FORBIDDEN_KEYS = {
    "answerable", "expected_article_ids", "candidate_article_ids", "relevance_grades",
    "supporting_passages", "expected_answer", "expected_answer_elements", "reference_answer",
    "gold_answer", "human_review_decision", "annotation_status",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_name(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not name:
        raise ValueError(f"Unsafe archive path: {name!r}")


def load_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def walk_forbidden(value: object, where: str = "root") -> None:
    if isinstance(value, dict):
        bad = FORBIDDEN_KEYS.intersection(str(key) for key in value)
        if bad:
            raise ValueError(f"Evaluation label/reference fields in demo bundle at {where}: {sorted(bad)}")
        for key, child in value.items():
            walk_forbidden(child, f"{where}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            walk_forbidden(child, f"{where}[{index}]")


def validate_notebook(path: Path) -> dict[str, int]:
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    code_cells = 0
    parsed_cells = 0
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        code_cells += 1
        source = "".join(cell.get("source", []))
        # The notebook intentionally uses no magics or shell escapes; rejecting
        # them keeps validation with CPython ast.parse exact and reproducible.
        if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
            raise SyntaxError(f"Cell {index} has an IPython magic/shell line; use Python APIs instead")
        ast.parse(source, filename=f"{path.name}:cell_{index}")
        parsed_cells += 1
    if code_cells == 0:
        raise ValueError("Notebook contains no Python code cells")
    return {"code_cells": code_cells, "parsed_cells": parsed_cells}


def collect_payload(root: Path = ROOT) -> tuple[dict[str, bytes], dict]:
    candidate_path = root / CANDIDATE
    candidate = load_yaml(candidate_path)
    if candidate.get("profile_id") != "legalmind_phase06g6_delivery_candidate_v1":
        raise ValueError("Unexpected delivery candidate profile")
    if candidate.get("dataset", {}).get("test_questions_included") is not False:
        raise ValueError("Candidate does not explicitly exclude test questions")

    file_entries = candidate.get("integrity", {}).get("files", [])
    module_entries = candidate.get("integrity", {}).get("modules", [])
    if not file_entries or not module_entries:
        raise ValueError("Candidate integrity.files/modules must be populated")
    required = {CANDIDATE, EMBEDDING_MANIFEST, FAISS_MANIFEST, ELIGIBLE, DEMO_HELPER}
    artifact_entries = list(candidate.get("retriever", {}).get("artifacts", {}).values())
    refs = list(file_entries) + list(module_entries) + artifact_entries
    for entry in refs:
        name = str(entry.get("path", ""))
        safe_name(name)
        expected = str(entry.get("sha256", ""))
        if len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
            raise ValueError(f"Malformed SHA-256 in candidate for {name}")
        required.add(name)

    payload: dict[str, bytes] = {}
    for name in sorted(required):
        source = root / name
        if not source.is_file():
            raise FileNotFoundError(f"Required demo bundle file is missing: {name}")
        payload[name] = source.read_bytes()
    for entry in refs:
        name = str(entry["path"])
        actual = sha256_bytes(payload[name])
        if actual.casefold() != str(entry["sha256"]).casefold():
            raise ValueError(f"Candidate integrity mismatch for {name}: expected {entry['sha256']}, actual {actual}")

    embedding_manifest = json.loads(payload[EMBEDDING_MANIFEST].decode("utf-8-sig"))
    faiss_manifest = json.loads(payload[FAISS_MANIFEST].decode("utf-8-sig"))
    if embedding_manifest.get("dataset_version") != candidate["dataset"]["version"]:
        raise ValueError("Embedding manifest dataset version differs from candidate")
    if embedding_manifest.get("article_count") != candidate["dataset"]["eligible_articles"]:
        raise ValueError("Embedding manifest eligible-article count differs from candidate")
    if embedding_manifest.get("chunk_count") != candidate["dataset"]["canonical_chunks"]:
        raise ValueError("Embedding manifest chunk count differs from candidate")
    if faiss_manifest.get("dataset_version") != candidate["dataset"]["version"]:
        raise ValueError("FAISS manifest dataset version differs from candidate")
    bge_meta = faiss_manifest.get("indexes", {}).get("bge_m3", {})
    retriever = candidate["retriever"]
    if (bge_meta.get("dimension"), bge_meta.get("ntotal"), bge_meta.get("model_revision")) != (
        retriever["dimension"], candidate["dataset"]["canonical_chunks"], retriever["revision"]
    ):
        raise ValueError("BGE FAISS metadata differs from frozen candidate")
    index_bytes = payload[retriever["artifacts"]["index"]["path"]]
    mapping_bytes = payload[retriever["artifacts"]["row_mapping"]["path"]]
    if bge_meta.get("sha256") != sha256_bytes(index_bytes) or bge_meta.get("size_bytes") != len(index_bytes):
        raise ValueError("FAISS BGE index does not match the FAISS manifest")
    if faiss_manifest.get("mapping_sha256") != sha256_bytes(mapping_bytes):
        raise ValueError("FAISS row mapping does not match the FAISS manifest")

    eligible_hash = embedding_manifest.get("files", {}).get(Path(ELIGIBLE).name, {})
    eligible_bytes = payload[ELIGIBLE]
    if eligible_hash.get("sha256") != sha256_bytes(eligible_bytes) or eligible_hash.get("size_bytes") != len(eligible_bytes):
        raise ValueError("Eligible-article JSONL does not match embedding manifest")
    article_rows = []
    for line_no, raw in enumerate(eligible_bytes.decode("utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        walk_forbidden(row, f"eligible_articles[{line_no}]")
        if row.get("eligible_for_reliable_retrieval") is not True:
            raise ValueError(f"Ineligible article in retrieval bundle at line {line_no}")
        if row.get("legal_domain") == "consumer_protection" or row.get("document_id") == "CON_LAW_31_08":
            raise ValueError(f"OCR-excluded consumer article in retrieval bundle at line {line_no}")
        article_rows.append(row)
    if len(article_rows) != candidate["dataset"]["eligible_articles"]:
        raise ValueError(f"Eligible article count mismatch: {len(article_rows)}")
    article_ids = [str(row.get("article_id", "")) for row in article_rows]
    if not all(article_ids) or len(set(article_ids)) != len(article_ids):
        raise ValueError("Eligible article IDs are missing or duplicated")

    chunks_name = retriever["artifacts"]["canonical_chunks"]["path"]
    mapping_name = retriever["artifacts"]["row_mapping"]["path"]
    chunks = [json.loads(line) for line in payload[chunks_name].decode("utf-8-sig").splitlines() if line.strip()]
    mapping = [json.loads(line) for line in payload[mapping_name].decode("utf-8-sig").splitlines() if line.strip()]
    for rows_name, rows in ((chunks_name, chunks), (mapping_name, mapping)):
        for i, row in enumerate(rows, start=1):
            walk_forbidden(row, f"{rows_name}[{i}]")
    if len(chunks) != candidate["dataset"]["canonical_chunks"] or len(mapping) != len(chunks):
        raise ValueError("Canonical chunks, FAISS mapping, and candidate counts differ")
    chunk_ids = [str(row.get("chunk_id", "")) for row in chunks]
    map_ids = [str(row.get("chunk_id", "")) for row in mapping]
    if not all(chunk_ids) or len(set(chunk_ids)) != len(chunk_ids) or len(set(map_ids)) != len(map_ids):
        raise ValueError("Chunk/mapping IDs are missing or duplicated")
    if set(chunk_ids) != set(map_ids):
        raise ValueError("FAISS mapping and canonical chunk inventories differ")
    eligible_set = set(article_ids)
    for chunk in chunks:
        if str(chunk.get("parent_article_id", "")) not in eligible_set:
            raise ValueError(f"Canonical chunk has non-eligible/missing parent: {chunk.get('chunk_id')}")
        if chunk.get("dataset_version") != candidate["dataset"]["version"]:
            raise ValueError("Canonical chunk dataset version differs from candidate")

    metadata = {
        "schema_version": "legalmind_interactive_demo_bundle_v1",
        "purpose": "interactive_colab_demo_only",
        "dataset_version": candidate["dataset"]["version"],
        "eligible_articles": len(article_rows),
        "canonical_chunks": len(chunks),
        "test_questions_included": False,
        "evaluation_labels_or_references_included": False,
        "retriever": {"model_id": retriever["model_id"], "revision": retriever["revision"], "dimension": retriever["dimension"]},
        "generator": {"model_id": candidate["generator"]["model_id"], "revision": candidate["generator"]["revision"],
                      "precision": candidate["generator"]["precision"], "max_new_tokens": candidate["generator"]["max_new_tokens"]},
        "files": [{"path": name, "size_bytes": len(data), "sha256": sha256_bytes(data)} for name, data in sorted(payload.items())],
    }
    payload["bundle_manifest.json"] = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return payload, metadata


def verify_archive(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP members")
        for name in names:
            safe_name(name)
        manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        declared_list = manifest.get("files", [])
        declared = {item["path"]: item for item in declared_list}
        if len(declared) != len(declared_list):
            raise ValueError("Duplicate paths in bundle manifest")
        if "bundle_manifest.json" in declared:
            raise ValueError("Bundle manifest must not list itself")
        if set(declared) | {"bundle_manifest.json"} != set(names):
            raise ValueError("Bundle members and manifest inventory differ")
        for name, item in declared.items():
            data = zf.read(name)
            if len(data) != item["size_bytes"] or sha256_bytes(data) != item["sha256"]:
                raise ValueError(f"Bundle member integrity mismatch: {name}")
        if manifest.get("test_questions_included") is not False or manifest.get("evaluation_labels_or_references_included") is not False:
            raise ValueError("Bundle is not explicitly label/test free")
        return manifest


def isolated_import_test(archive: Path, python: str = sys.executable) -> dict:
    with tempfile.TemporaryDirectory(prefix="legalmind_demo_bundle_") as tmp:
        temp = Path(tmp)
        extracted = temp / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                safe_name(name)
                target = extracted.joinpath(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(name))
        probe = temp / "probe.py"
        probe.write_text(
            "import importlib, json, pathlib, sys, yaml\n"
            "root = pathlib.Path(sys.argv[1]).resolve()\n"
            "sys.path.insert(0, str(root))\n"
            "cfg = yaml.safe_load((root / 'configs/phase06g6_delivery_candidate.yaml').read_text(encoding='utf-8-sig'))\n"
            "def module_name(path): return path[:-len('/__init__.py')].replace('/', '.') if path.endswith('/__init__.py') else path[:-3].replace('/', '.')\n"
            "names = [module_name(item['path']) for item in cfg['integrity']['modules']] + ['src.analysis.colab_interactive_demo']\n"
            "mods = [importlib.import_module(n) for n in names]\n"
            "assert all(pathlib.Path(m.__file__).resolve().is_relative_to(root) for m in mods), 'import escaped isolated bundle'\n"
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules and 'sentence_transformers' not in sys.modules\n"
            "import faiss, numpy as np, yaml\n"
            "from unittest.mock import patch\n"
            "from src.retrieval.rag_index import CanonicalFaissRetriever\n"
            "from src.generation.rag_service_phase06g6 import Phase06G6DeliveryService\n"
            "cfg_path = root / 'configs/phase06g6_delivery_candidate.yaml'\n"
            "cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8-sig'))\n"
            "def rows(path): return [json.loads(line) for line in (root / path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]\n"
            "r = cfg['retriever']\n"
            "index = faiss.read_index(str(root / r['artifacts']['index']['path']))\n"
            "assert isinstance(index, faiss.IndexFlatIP), f'expected frozen IndexFlatIP; got {type(index).__name__}'\n"
            "mapping = rows(r['artifacts']['row_mapping']['path'])\n"
            "chunks = rows(r['artifacts']['canonical_chunks']['path'])\n"
            "articles = rows('artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl')\n"
            "retriever = CanonicalFaissRetriever(index, mapping, chunks, articles, model_id=r['model_id'], model_revision=r['revision'], dimension=r['dimension'], dataset_version=cfg['dataset']['version'], max_parent_articles=5, max_passages_per_parent=2)\n"
            "class Encoder:\n"
            " model_id, revision, dimension = r['model_id'], r['revision'], r['dimension']\n"
            " def __init__(self): self.questions = []\n"
            " def encode(self, question): self.questions.append(question); return np.ones((self.dimension,), dtype=np.float32)\n"
            "class Generator:\n"
            " model_id, revision, max_new_tokens = cfg['generator']['model_id'], cfg['generator']['revision'], cfg['generator']['max_new_tokens']\n"
            " device, system_prompt, model = 'cuda', cfg['generator']['system'], None\n"
            " def __init__(self): self.contexts = []\n"
            " def count_input_tokens(self, question, context): return 128 + len(context) // 6\n"
            " def generate(self, question, context): self.contexts.append(context); return {'text': 'Réponse de double de test; aucune génération de modèle.', 'output_tokens': 12, 'generation_ms': 0.1, 'truncated': False}\n"
            "scope = yaml.safe_load((root / cfg['guardrails']['scope_policy']).read_text(encoding='utf-8-sig'))\n"
            "aliases = yaml.safe_load((root / cfg['guardrails']['attribution_aliases']).read_text(encoding='utf-8-sig'))\n"
            "runtime = {name: str(value) for name, value in cfg['runtime_versions']['target_package_set'].items()}\n"
            "runtime.update({'python': 'self-test', 'platform': 'isolated-double'})\n"
            "encoder = Encoder(); generator = Generator()\n"
            "with patch('src.generation.rag_service_phase06g6._versions', return_value=runtime):\n"
            " service = Phase06G6DeliveryService.from_config(cfg_path, retriever=retriever, encoder=encoder, generator=generator, scope_config=scope, alias_config=aliases)\n"
            " questions = [\"Quelles sont les procédures que l'employeur doit respecter selon le Code du travail ?\", 'Quelles conditions rendent valable un accord entre deux personnes ?']\n"
            " results = [service.run(question) for question in questions]\n"
            "assert len(encoder.questions) == 2 and len(generator.contexts) == 2, 'initialized doubles were not reused for both free-text questions'\n"
            "assert all(context.strip() for context in generator.contexts), 'context builder sent an empty context'\n"
            "assert all(result['audit']['generation_attempted'] is True for result in results), results\n"
            "assert all(result['audit']['error'] is None for result in results), [result['audit'].get('error') for result in results]\n"
            "assert all(result['audit']['retrieved_passages'] for result in results), 'dynamic retrieval returned no passages'\n"
            "assert all('double de test' in result['audit']['raw_response'] for result in results), 'generator double was not reached'\n"
            "print('isolated_imports_and_dynamic_service_double_ok')\n", encoding="utf-8")
        proc = subprocess.run([python, "-I", str(probe), str(extracted)], cwd=temp,
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode or "isolated_imports_and_dynamic_service_double_ok" not in proc.stdout:
            raise RuntimeError(f"Isolated bundle imports failed (exit {proc.returncode})\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        return {"isolated_imports_and_dynamic_service_double": "passed", "model_framework_loaded": False,
                "stdout": proc.stdout.strip()}


def write_archive(output: Path, payload: dict[str, bytes]) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        verify_archive(output)
        with zipfile.ZipFile(output) as existing:
            names = set(existing.namelist())
            if names == set(payload) and all(existing.read(name) == data for name, data in payload.items()):
                return sha256_bytes(output.read_bytes())
        raise FileExistsError(f"Refusing to overwrite a different or invalid existing archive: {output}")
    with tempfile.NamedTemporaryFile(prefix="legalmind_demo_", suffix=".zip", dir=output.parent, delete=False) as fh:
        temp_path = Path(fh.name)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for name, data in sorted(payload.items()):
                info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                zf.writestr(info, data)
        digest = sha256_bytes(temp_path.read_bytes())
        temp_path.replace(output)
        return digest
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/colab/legalmind_interactive_demo_input_bundle.zip")
    parser.add_argument("--notebook", type=Path, default=ROOT / NOTEBOOK_DEFAULT)
    parser.add_argument("--self-test", action="store_true", help="also verify ZIP and local imports from isolated extraction")
    args = parser.parse_args()
    notebook_path = args.notebook if args.notebook.is_absolute() else ROOT / args.notebook
    notebook_summary = validate_notebook(notebook_path)
    payload, metadata = collect_payload()
    output_path = args.output.resolve()
    result = {"status": "prepared", "archive": str(output_path), "archive_sha256": None,
              "files": len(payload), "eligible_articles": metadata["eligible_articles"],
              "canonical_chunks": metadata["canonical_chunks"], "test_questions_included": False,
              "notebook_syntax": notebook_summary}
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="legalmind_demo_staging_") as staging:
            staged_zip = Path(staging) / "interactive_demo_staging.zip"
            write_archive(staged_zip, payload)
            verify_archive(staged_zip)
            result.update(isolated_import_test(staged_zip))
    archive_sha = write_archive(output_path, payload)
    verify_archive(output_path)
    result["archive_sha256"] = archive_sha
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
