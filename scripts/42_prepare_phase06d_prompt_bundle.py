"""Prepare the Phase 6D dev-only prompt experiment without labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/colab/llm_pilot_input_bundle.zip"
PROMPTS = ROOT / "configs/legal_prompts.yaml"
OUTPUT = ROOT / "artifacts/colab/phase06d_prompt_input_bundle.zip"
EXPECTED_MODEL = "Qwen/Qwen2.5-3B-Instruct"
EXPECTED_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
FORBIDDEN = {"answerable", "expected_article_ids", "relevance_grades", "supporting_passages", "reference_answer", "gold_answer"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_names(names: list[str]) -> None:
    for name in names:
        parts = Path(name).parts
        if not name or Path(name).is_absolute() or ".." in parts or "\\" in name:
            raise ValueError(f"Unsafe ZIP member: {name!r}")


def prepare() -> Path:
    source_bytes = SOURCE.read_bytes()
    with zipfile.ZipFile(SOURCE) as zf:
        safe_names(zf.namelist())
        if set(zf.namelist()) != {"pilot_questions.jsonl", "input_manifest.json"}:
            raise ValueError("Unexpected Phase 6B pilot bundle schema")
        source_manifest = json.loads(zf.read("input_manifest.json"))
        raw_rows = zf.read("pilot_questions.jsonl")
    if source_manifest.get("split") != "dev" or source_manifest.get("test_questions_included") is not False:
        raise ValueError("Phase 6B input is not dev-only")
    if source_manifest.get("dataset_version") != "1.1.0-candidate":
        raise ValueError("Unexpected Phase 6B dataset version")
    retriever = source_manifest.get("retriever", {})
    if retriever.get("model_id") != "BAAI/bge-m3" or retriever.get("revision") != "5617a9f61b028005a4858fdac845db406aefb181":
        raise ValueError("Phase 6B input passages do not identify the selected BGE-M3 revision")
    if source_manifest.get("question_count") != 8:
        raise ValueError("Expected the same eight Phase 6B pilot questions")
    if sha(raw_rows) != source_manifest["files"]["pilot_questions.jsonl"]["sha256"]:
        raise ValueError("Phase 6B pilot question file SHA mismatch")
    rows = [json.loads(line) for line in raw_rows.decode("utf-8").splitlines() if line.strip()]
    ids = [r.get("question_id") for r in rows]
    if len(rows) != 8 or len(set(ids)) != 8 or set(ids) != set(source_manifest.get("question_ids", [])) or any(r.get("split") != "dev" for r in rows):
        raise ValueError("Pilot question inventory is not exactly eight unique dev questions")
    domains = [r.get("legal_domain") for r in rows]
    if domains.count("labor_law") != 3 or domains.count("obligations_contracts") != 3 or domains.count("out_of_scope") != 2:
        raise ValueError("The Phase 6B pilot domain balance changed")
    if not any(r.get("question_type") == "multi_article" for r in rows):
        raise ValueError("The Phase 6B pilot no longer includes a multi-article question")
    for row in rows:
        if FORBIDDEN.intersection(row):
            raise ValueError(f"Reference annotation leaked into prompt input: {row['question_id']}")
        if not row.get("question") or not row.get("retrieved_passages"):
            raise ValueError(f"Question or retrieved passages missing: {row['question_id']}")
        if len(row["retrieved_passages"]) > 5:
            raise ValueError(f"Unexpected parent passage count: {row['question_id']}")
        passage_ids = [p.get("article_id") for p in row["retrieved_passages"]]
        if len(passage_ids) != len(set(passage_ids)):
            raise ValueError(f"Duplicate parent article in retrieved passages: {row['question_id']}")
        if any(not aid or str(aid).startswith("CON_LAW_31_08") or p.get("document_id") == "CON_LAW_31_08" for aid, p in zip(passage_ids, row["retrieved_passages"])):
            raise ValueError(f"OCR-excluded consumer article found in passages: {row['question_id']}")
    prompts_bytes = PROMPTS.read_bytes()
    import yaml
    config = yaml.safe_load(prompts_bytes)
    experiment = config["experiment"]
    if experiment["model_id"] != EXPECTED_MODEL or experiment["model_revision"] != EXPECTED_REVISION:
        raise ValueError("Phase 6D generator identity/revision changed")
    if experiment["question_count"] != 8 or experiment["generations_expected"] != 24 or experiment["split"] != "dev":
        raise ValueError("Phase 6D experiment config is not the fixed 8x3 dev design")
    files = {
        "pilot_questions.jsonl": raw_rows,
        "legal_prompts.yaml": prompts_bytes,
        "src/generation/__init__.py": (ROOT / "src/generation/__init__.py").read_bytes(),
        "src/generation/legal_prompts.py": (ROOT / "src/generation/legal_prompts.py").read_bytes(),
        "src/generation/citation_validation.py": (ROOT / "src/generation/citation_validation.py").read_bytes(),
        "src/generation/colab_adapters.py": (ROOT / "src/generation/colab_adapters.py").read_bytes(),
    }
    manifest = {
        "bundle_type": "legalmind_phase06d_prompt_input", "bundle_version": 1,
        "mode": "dev_prompt_comparison", "split": "dev", "question_count": 8,
        "question_ids": ids, "test_questions_included": 0,
        "references_or_judgments_included": False, "retrieval_passages_reused": True,
        "source_phase06b_input_sha256": sha(source_bytes),
        "model": {"model_id": EXPECTED_MODEL, "revision": EXPECTED_REVISION, "precision": "fp16", "do_sample": False},
        "conditions": ["P0", "P1", "P2"], "expected_experimental_generations": 24,
        "files": {name: {"size": len(data), "sha256": sha(data)} for name, data in files.items()},
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if OUTPUT.exists():
        with zipfile.ZipFile(OUTPUT) as zf:
            safe_names(zf.namelist())
            if set(zf.namelist()) == set(files) | {"phase06d_input_manifest.json"} and zf.read("phase06d_input_manifest.json") == manifest_bytes and all(zf.read(n) == b for n, b in files.items()):
                return OUTPUT
        raise FileExistsError(f"Existing Phase 6D bundle differs; preserved: {OUTPUT}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        zf.writestr("phase06d_input_manifest.json", manifest_bytes)
    return OUTPUT


if __name__ == "__main__":
    print(prepare())
