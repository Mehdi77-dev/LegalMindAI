from __future__ import annotations

from pathlib import Path
import runpy
import subprocess
import sys
import zipfile
import hashlib

import pytest

from src.analysis.phase07_colab_runner import (
    _FrozenVectorEncoder,
    _apply_rag_baseline_result,
    _check_bundle,
    _collect_generation_error,
    _condition_generation_status,
    _record_jsonl,
    _smoke_condition_failures,
    validate_extracted_bundle,
)
from src.generation.rag_pipeline_delivery import RAGPipeline
from src.generation.rag_service_phase06g6 import Phase06G6DeliveryService
from src.generation.publication_contract_v2_experimental import decide_publication_v2
from src.retrieval.rag_index import CanonicalFaissRetriever

ROOT = Path(__file__).resolve().parents[1]
OLD_SMOKE = ROOT / "artifacts/colab/phase07_dev_smoke_input_bundle.zip"
prepare_bundle = runpy.run_path(str(ROOT / "scripts/67_prepare_phase07_bundle.py"))["prepare"]


def _extract_and_read(path: Path, root: Path):
    with zipfile.ZipFile(path) as archive:
        checked = _check_bundle(archive, "dev_smoke")
        archive.extractall(root)
        return checked


def test_original_smoke_bundle_detects_missing_selected_retriever_before_models(tmp_path):
    assert OLD_SMOKE.is_file(), "The preserved original smoke bundle is required for this regression"
    root = tmp_path / "isolated_original"
    root.mkdir()
    _, payload = _extract_and_read(OLD_SMOKE, root)
    with pytest.raises(FileNotFoundError, match="configs/selected_retriever.yaml"):
        validate_extracted_bundle(root, payload)


def test_corrected_bundle_constructs_service_from_isolated_extraction(tmp_path):
    corrected_zip = tmp_path / "phase07_dev_smoke_input_bundle_corrected_test.zip"
    prepare_bundle("dev_smoke", output_bundle=corrected_zip)
    first_sha = hashlib.sha256(corrected_zip.read_bytes()).hexdigest()
    prepare_bundle("dev_smoke", output_bundle=corrected_zip)
    assert hashlib.sha256(corrected_zip.read_bytes()).hexdigest() == first_sha
    root = tmp_path / "isolated_corrected"
    root.mkdir()
    _, payload = _extract_and_read(corrected_zip, root)
    probe = r"""
import json, sys, zipfile
from pathlib import Path
import yaml
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import src.generation.rag_service_phase06g6 as service_module
candidate = yaml.safe_load((root / 'configs/phase06g6_delivery_candidate.yaml').read_text(encoding='utf-8-sig'))
target = candidate['runtime_versions']['target_package_set']
service_module._versions = lambda: {**target, 'python': '3.11.9', 'platform': 'isolated-test'}
from src.analysis.phase07_colab_runner import _check_bundle, validate_extracted_bundle
with zipfile.ZipFile(sys.argv[2]) as archive:
    manifest, payload = _check_bundle(archive, 'dev_smoke')
service = validate_extracted_bundle(root, payload)
assert service.generator is None
assert Path(service.config['_runtime_provenance']['config_path']).resolve() == root / 'configs/phase06g6_delivery_candidate.yaml'
print('isolated_bundle_service_construction_ok')
"""
    completed = subprocess.run([sys.executable, "-I", "-c", probe, str(root), str(corrected_zip)],
                               cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    assert completed.returncode == 0, completed.stderr
    assert "isolated_bundle_service_construction_ok" in completed.stdout


class _OneRowIndex:
    d = 1024
    ntotal = 1

    def search(self, vectors, count):
        assert vectors.shape == (1, 1024)
        assert count == 1
        import numpy as np
        return np.asarray([[0.91]], dtype=np.float32), np.asarray([[0]], dtype=np.int64)


class _DeterministicGenerator:
    model_id = "test-generator"
    revision = "test-revision"

    def __init__(self):
        self.called = False

    def count_input_tokens(self, question, context):
        return 16 + len(context.split())

    def generate(self, question, context):
        self.called = True
        assert "Article canonique" in context
        return {"text": "Réponse de test fondée sur le passage.", "output_tokens": 7,
                "generation_ms": 1.0, "truncated": False}


def _real_shape_retriever():
    import numpy as np
    question = "Question couverte déterministe"
    vector = np.zeros(1024, dtype=np.float32)
    vector[0] = 1.0
    encoder = _FrozenVectorEncoder({question: vector}, "BAAI/bge-m3", "frozen-revision", 1024)
    article = {"article_id": "LAB_ART_0001", "article_number": "1", "document_id": "LAB_CODE",
               "document_title": "Code du travail", "legal_domain": "labor_law",
               "dataset_version": "1.1.0-candidate", "eligible_for_reliable_retrieval": True,
               "source_url": "https://example.invalid/source", "page_start": 1, "page_end": 1}
    chunk = {"chunk_id": "LAB_ART_0001__C000", "parent_article_id": "LAB_ART_0001",
             "document_id": "LAB_CODE", "legal_domain": "labor_law",
             "dataset_version": "1.1.0-candidate", "canonical_text": "Article canonique: le salarié bénéficie de la règle prévue.",
             "source_page_ids": ["PAGE_001"]}
    mapping = [{"row_index": 0, "chunk_id": chunk["chunk_id"], "parent_article_id": article["article_id"]}]
    retriever = CanonicalFaissRetriever(_OneRowIndex(), mapping, [chunk], [article],
        model_id="BAAI/bge-m3", model_revision="frozen-revision", dimension=1024,
        dataset_version="1.1.0-candidate", max_parent_articles=5, max_passages_per_parent=2)
    return question, encoder, retriever


def test_frozen_bge_vector_flows_through_real_retriever_context_to_generator():
    question, encoder, retriever = _real_shape_retriever()
    generator = _DeterministicGenerator()
    pipeline = RAGPipeline(retriever, encoder, generator, input_budget_tokens=2048, top_k=5)

    result = pipeline.run(question)

    assert result["generation_attempted"] is True
    assert result["status"] == "generated"
    assert result["retrieved_passages"][0]["chunk_id"] == "LAB_ART_0001__C000"
    assert generator.called is True


def test_retrieval_exception_is_preserved_in_baseline_trace_and_error_inventory(tmp_path):
    class RaisingEncoder:
        model_id = "BAAI/bge-m3"
        revision = "frozen-revision"
        dimension = 1024

        def encode(self, question):
            raise KeyError(f"no vector for {question}")

    _, _, retriever = _real_shape_retriever()
    generator = _DeterministicGenerator()
    pipeline = RAGPipeline(retriever, RaisingEncoder(), generator)
    pipeline_result = pipeline.run("Question sans vecteur")
    record = {"question_id": "SMOKE_SYNTH_001", "condition": "rag_baseline", "latency_ms": {}}
    _apply_rag_baseline_result(record, pipeline_result)
    record["generation_status"] = _condition_generation_status(record)
    errors = []
    _collect_generation_error(errors, record)

    assert record["generation_status"] == "error"
    assert record["decision"] == "retrieval_error"
    assert record["error"]["class"] == "KeyError"
    assert "Traceback" in record["error"]["traceback"]
    assert errors[0]["error"] == record["error"]
    error_file = tmp_path / "generation.jsonl"
    _record_jsonl(error_file, record)
    saved = __import__("json").loads(error_file.read_text(encoding="utf-8"))
    assert saved["error"]["class"] == "KeyError"
    assert "no vector for Question sans vecteur" in saved["error"]["message"]

    publication = decide_publication_v2(generation_attempted=False, generation_status="retrieval_error",
        raw_response=None, finish_reason=None, truncated=False, attribution=None,
        guardrail_decision={"status": "retrieval_error", "reason_code": "retrieval_error"})
    service = Phase06G6DeliveryService(retriever=None, encoder=None, generator=None,
        scope_config={}, alias_config={}, config={"retriever": {"model_id": "bge", "revision": "r"},
                                                  "generator": {"model_id": "qwen", "revision": "g"}})
    guarded = service._result("Question sans vecteur", {"status": "retrieval_error"}, pipeline_result,
        publication, {}, pipeline_result.get("latency_ms"), pipeline_result.get("token_counts"))
    assert guarded["audit"]["pipeline_status"] == "retrieval_error"
    assert guarded["audit"]["error"]["traceback"] == pipeline_result["error"]["traceback"]
    assert guarded["public"]["display_kind"] == "technical_error"
    assert "erreur technique" in guarded["public"]["answer"].lower()


def test_smoke_cannot_be_reported_passed_when_any_expected_condition_failed():
    rows = [
        {"question_id": "SMOKE_SYNTH_001", "condition": "llm_only", "generation_attempted": True,
         "generation_succeeded": True, "generation_status": "success"},
        {"question_id": "SMOKE_SYNTH_001", "condition": "rag_baseline", "generation_attempted": False,
         "generation_succeeded": False, "generation_status": "error", "pipeline_status": "retrieval_error",
         "error": {"class": "KeyError", "message": "no vector"}},
        {"question_id": "SMOKE_SYNTH_001", "condition": "rag_guarded", "generation_attempted": True,
         "generation_succeeded": True, "generation_status": "success"},
    ]
    failures = _smoke_condition_failures(rows, [], "dev_smoke")
    assert len(failures) == 1
    assert failures[0]["condition"] == "rag_baseline"
    assert _smoke_condition_failures(rows, [], "final_test") == []
