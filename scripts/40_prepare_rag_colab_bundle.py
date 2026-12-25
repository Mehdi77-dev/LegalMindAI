"""Prepare a hash-manifested, evaluation-free Phase 6C Colab bundle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import yaml
import faiss

ROOT = Path(__file__).resolve().parents[1]
# Preserve the original input bundle paired with the first smoke-test output.
OUT = ROOT / "artifacts/colab/rag_end_to_end_input_bundle_mappingfix.zip"
FILES = [
    "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl",
    "configs/selected_retriever.yaml", "configs/selected_generator.yaml", "configs/rag_pipeline.yaml",
    "src/retrieval/__init__.py", "src/generation/__init__.py",
    "src/retrieval/rag_index.py", "src/generation/rag_pipeline.py", "src/generation/colab_adapters.py",
]


def canonical_chunk_count(config: dict) -> int:
    """The selected retriever YAML stores corpus counts at its root."""
    return int(config["corpus"]["canonical_chunks"])


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    missing = [f for f in FILES if not (ROOT / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required input files: {missing}")
    retriever_cfg = yaml.safe_load((ROOT / "configs/selected_retriever.yaml").read_text(encoding="utf-8"))
    primary = retriever_cfg["primary"]
    for key, rel in (("faiss_index", FILES[0]), ("row_mapping", FILES[1]), ("canonical_chunks", FILES[2])):
        expected = primary["artifacts"][key]["sha256"]
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Protected artifact SHA mismatch for {rel}: {actual} != {expected}")
    def read_jsonl(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mappings = read_jsonl(ROOT / FILES[1])
    chunks = read_jsonl(ROOT / FILES[2])
    articles = read_jsonl(ROOT / FILES[3])
    if len(chunks) != canonical_chunk_count(retriever_cfg) or len(mappings) != len(chunks):
        raise ValueError("Canonical chunk, mapping, and selected config counts differ")
    index = faiss.read_index(str(ROOT / FILES[0]))
    if int(index.d) != int(primary["dimension"]):
        raise ValueError("FAISS dimension differs from selected retriever configuration")
    if int(index.ntotal) != len(mappings):
        raise ValueError("FAISS ntotal differs from row mapping length")
    eligible_ids = {str(a["article_id"]) for a in articles if a.get("eligible_for_reliable_retrieval") is True}
    if len(eligible_ids) != int(retriever_cfg["corpus"]["eligible_articles"]) or len(eligible_ids) != len(articles):
        raise ValueError("Eligible article inventory differs from selected retriever config")
    if any(a.get("legal_domain") == "consumer_protection" or a.get("document_id") == "CON_LAW_31_08" for a in articles):
        raise ValueError("OCR-excluded consumer-protection article found in eligible metadata")
    if any(str(c.get("parent_article_id")) not in eligible_ids for c in chunks):
        raise ValueError("Canonical chunk points to a non-eligible parent article")
    entries = [{"path": f, "size": (ROOT / f).stat().st_size, "sha256": sha(ROOT / f)} for f in FILES]
    manifest = {"bundle_type": "legalmind_rag_colab_input", "bundle_version": 1,
                "dataset_version": "1.1.0-candidate", "test_questions_included": 0,
                "annotations_included": False, "ocr_articles_included": 0, "files": entries}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for entry in entries:
            archive.write(ROOT / entry["path"], entry["path"])
        archive.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"status": "created", "path": str(OUT), "sha256": sha(OUT), "file_count": len(entries)}, indent=2))


if __name__ == "__main__":
    main()
