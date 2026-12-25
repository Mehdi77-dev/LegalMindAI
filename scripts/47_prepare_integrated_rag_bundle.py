"""Build a hash-checked Colab input bundle for six dev/synthetic smoke probes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import faiss
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/colab/rag_integrated_validation_input_bundle.zip"
DATA_FILES = [
    "artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss",
    "artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl",
    "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl",
]
EMBEDDING_MANIFEST = "artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json"
CONFIG_FILES = [f"configs/{name}" for name in (
    "selected_retriever.yaml", "selected_generator.yaml", "rag_pipeline.yaml",
    "legal_prompts.yaml", "guardrails.yaml", "operational_rag.yaml",
)]
SOURCE_FILES = [
    "src/__init__.py", "src/retrieval/__init__.py", "src/retrieval/rag_index.py",
    "src/generation/__init__.py", "src/generation/rag_pipeline.py", "src/generation/rag_service.py",
    "src/generation/guardrails.py", "src/generation/citation_validation.py",
    "src/generation/legal_prompts.py", "src/generation/colab_adapters.py",
    "src/generation/utf8_io.py",
]
DEV_CASES = {
    # Label-free copies of the already selected dev probes. Keeping these
    # literals here means bundle preparation never opens the combined
    # dev/test question file.
    "SMOKE_LAB_01": ("covered_labor", "Selon l'article 14 du Code du travail, quelle est la durée initiale de référence de la période d'essai d'un ouvrier en CDI, et combien de fois peut-elle être renouvelée ?"),
    "SMOKE_LAB_02": ("covered_labor", "Quelle est la durée du congé de maternité accordé à une salariée enceinte ?"),
    "SMOKE_DOC_01": ("covered_obligations_contracts", "Comment le Code des obligations et contrats définit-il le contrat de vente ?"),
    "SMOKE_DOC_02": ("covered_obligations_contracts", "Quelles règles régissent la réparation du dommage causé volontairement ou par faute selon le DOC ?"),
    "SMOKE_OOS_01": ("out_of_scope_probe", "Quelles sont les obligations d'information précontractuelle du fournisseur envers le consommateur dans la loi 31-08 ?"),
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def require_key(mapping: dict, key: str, source: str):
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"Missing required configuration/manifest key {source}.{key}")
    return mapping[key]


def eligible_sha_from_manifest(path: Path) -> str:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = require_key(manifest, "files", path.as_posix())
    entry = require_key(files, "retrieval_eligible.jsonl", f"{path.as_posix()}.files")
    return str(require_key(entry, "sha256", f"{path.as_posix()}.files.retrieval_eligible.jsonl"))


def main() -> None:
    retriever_cfg = yaml.safe_load((ROOT / "configs/selected_retriever.yaml").read_text(encoding="utf-8"))
    effective = yaml.safe_load((ROOT / "configs/operational_rag.yaml").read_text(encoding="utf-8"))
    primary = require_key(retriever_cfg, "primary", "configs/selected_retriever.yaml")
    selected_generator_cfg = yaml.safe_load((ROOT / "configs/selected_generator.yaml").read_text(encoding="utf-8"))
    generator_cfg = require_key(selected_generator_cfg, "selected_generator", "configs/selected_generator.yaml")
    effective_retriever = require_key(effective, "retriever", "configs/operational_rag.yaml")
    effective_generator = require_key(effective, "generator", "configs/operational_rag.yaml")
    dataset_cfg = require_key(effective, "dataset", "configs/operational_rag.yaml")
    security_cfg = require_key(effective, "security", "configs/operational_rag.yaml")
    primary_generator = require_key(effective_generator, "primary", "operational_rag.generator")
    if (require_key(effective_retriever, "model_id", "operational_rag.retriever"),
        require_key(effective_retriever, "revision", "operational_rag.retriever"),
        require_key(effective_retriever, "dimension", "operational_rag.retriever")) != (
            require_key(primary, "model_id", "selected_retriever.primary"),
            require_key(primary, "revision", "selected_retriever.primary"),
            require_key(primary, "dimension", "selected_retriever.primary")):
        raise ValueError("Effective retriever profile differs from selected_retriever.yaml")
    if (require_key(primary_generator, "model_id", "operational_rag.generator.primary"),
        require_key(primary_generator, "revision", "operational_rag.generator.primary")) != (
            require_key(generator_cfg, "model_id", "selected_generator.selected_generator"),
            require_key(generator_cfg, "revision", "selected_generator.selected_generator")):
        raise ValueError("Effective generator profile differs from selected_generator.yaml")
    prompt_cfg = require_key(effective, "prompt", "configs/operational_rag.yaml")
    if require_key(prompt_cfg, "selected_variant", "operational_rag.prompt") != "P0" or require_key(security_cfg, "no_test_questions_or_annotations_in_bundle", "operational_rag.security") is not True:
        raise ValueError("Effective prompt/security profile is not the intended dev-free P0 setup")
    required_files = DATA_FILES + CONFIG_FILES + SOURCE_FILES
    missing = [f for f in required_files if not (ROOT / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundle files: {missing}")
    selected_artifacts = require_key(primary, "artifacts", "selected_retriever.primary")
    embedding_manifest = json.loads((ROOT / EMBEDDING_MANIFEST).read_text(encoding="utf-8"))
    manifest_files = require_key(embedding_manifest, "files", EMBEDDING_MANIFEST)
    eligible_manifest_entry = require_key(manifest_files, "retrieval_eligible.jsonl", f"{EMBEDDING_MANIFEST}.files")
    if (require_key(embedding_manifest, "dataset_version", EMBEDDING_MANIFEST) != require_key(dataset_cfg, "version", "operational_rag.dataset")
        or require_key(embedding_manifest, "article_count", EMBEDDING_MANIFEST) != require_key(dataset_cfg, "eligible_articles", "operational_rag.dataset")
        or require_key(embedding_manifest, "chunk_count", EMBEDDING_MANIFEST) != require_key(dataset_cfg, "canonical_chunks", "operational_rag.dataset")):
        raise ValueError("Embedding manifest corpus version/counts differ from operational profile")
    protected = (
        (require_key(require_key(selected_artifacts, "faiss_index", "selected_retriever.primary.artifacts"), "sha256", "selected_retriever.primary.artifacts.faiss_index"), DATA_FILES[0]),
        (require_key(require_key(selected_artifacts, "row_mapping", "selected_retriever.primary.artifacts"), "sha256", "selected_retriever.primary.artifacts.row_mapping"), DATA_FILES[1]),
        (require_key(require_key(selected_artifacts, "canonical_chunks", "selected_retriever.primary.artifacts"), "sha256", "selected_retriever.primary.artifacts.canonical_chunks"), DATA_FILES[2]),
        (require_key(eligible_manifest_entry, "sha256", f"{EMBEDDING_MANIFEST}.files.retrieval_eligible.jsonl"), DATA_FILES[3]),
    )
    for expected, path in protected:
        actual = sha_bytes((ROOT / path).read_bytes())
        if actual != expected:
            raise ValueError(f"Protected artifact SHA mismatch: {path}")
    chunks = read_jsonl(ROOT / DATA_FILES[2])
    mapping = read_jsonl(ROOT / DATA_FILES[1])
    articles = read_jsonl(ROOT / DATA_FILES[3])
    index = faiss.read_index(str(ROOT / DATA_FILES[0]))
    expected_chunks = int(require_key(dataset_cfg, "canonical_chunks", "operational_rag.dataset"))
    expected_articles = int(require_key(dataset_cfg, "eligible_articles", "operational_rag.dataset"))
    if len(chunks) != expected_chunks or len(mapping) != expected_chunks or int(index.ntotal) != expected_chunks or int(index.d) != int(require_key(effective_retriever, "dimension", "operational_rag.retriever")):
        raise ValueError("Candidate chunk/mapping/index dimension or count mismatch")
    eligible_ids = {str(a["article_id"]) for a in articles if a.get("eligible_for_reliable_retrieval") is True}
    if len(articles) != expected_articles or len(eligible_ids) != expected_articles:
        raise ValueError(f"Eligible parent inventory does not match configured count {expected_articles}")
    if any(a.get("document_id") == "CON_LAW_31_08" or a.get("legal_domain") == "consumer_protection" for a in articles):
        raise ValueError("OCR-excluded consumer protection record is present in eligible input")
    if any(c.get("parent_article_id") not in eligible_ids for c in chunks):
        raise ValueError("Canonical chunk has no eligible parent")
    smoke_rows = [{"smoke_id": smoke_id, "scenario": scenario, "question": question}
                  for smoke_id, (scenario, question) in DEV_CASES.items()]
    smoke_rows.append({"smoke_id": "SMOKE_AMBIG_01", "scenario": "synthetic_ambiguous", "question": "Et pour cela ?"})
    files = required_files + ["smoke_questions.jsonl"]
    contents = {name: (ROOT / name).read_bytes() for name in required_files}
    contents["smoke_questions.jsonl"] = ("\n".join(json.dumps(row, ensure_ascii=False) for row in smoke_rows) + "\n").encode("utf-8")
    manifest_files = {name: {"size": len(content), "sha256": sha_bytes(content)} for name, content in contents.items()}
    manifest = {
        "bundle_type": "legalmind_integrated_rag_validation_input", "bundle_version": 1,
        "dataset_version": require_key(dataset_cfg, "version", "operational_rag.dataset"), "eligible_articles": len(articles),
        "canonical_chunks": len(chunks), "ocr_articles_included": 0,
        "smoke_questions": len(smoke_rows), "source_dev_questions": 5, "synthetic_questions": 1,
        "test_questions_included": 0, "annotation_labels_included": False,
        "query_vectors_included": False, "files": manifest_files,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"status": "created", "path": str(OUTPUT), "sha256": sha_bytes(OUTPUT.read_bytes()),
                      "smoke_questions": len(smoke_rows), "test_questions_included": 0,
                      "chunks": len(chunks), "eligible_articles": len(articles)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
