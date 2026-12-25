import importlib.util
import hashlib
from pathlib import Path

import pytest
import yaml

from src.generation.rag_service import RAGService, RunMode


def test_operational_profile_matches_selected_components_and_modes():
    root = Path(__file__).resolve().parents[1]
    operational = yaml.safe_load((root / "configs/operational_rag.yaml").read_text(encoding="utf-8"))
    retriever = yaml.safe_load((root / "configs/selected_retriever.yaml").read_text(encoding="utf-8"))["primary"]
    generator = yaml.safe_load((root / "configs/selected_generator.yaml").read_text(encoding="utf-8"))["selected_generator"]
    assert operational["retriever"]["model_id"] == retriever["model_id"] == "BAAI/bge-m3"
    assert operational["retriever"]["revision"] == retriever["revision"]
    assert operational["generator"]["primary"]["model_id"] == generator["model_id"]
    assert operational["generator"]["primary"]["revision"] == generator["revision"]
    assert operational["prompt"]["selected_variant"] == "P0"
    assert {m.value for m in RunMode} == {"llm_only", "rag_baseline_p0", "rag_guarded"}
    assert operational["guardrails"]["candidate_combined_policy_enabled"] is False


def test_unavailable_generator_returns_explicit_non_simulated_contract():
    service = RAGService(retriever=None, encoder=None, generator=None)
    result = service.run("Question technique", RunMode.LLM_ONLY)
    assert result["public"]["status"] == "generator_unavailable"
    assert result["public"]["answer"] is None
    assert result["audit"]["raw_answer"] is None
    assert result["audit"]["models"]["generator"] is None


def test_service_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unsupported RAG mode"):
        RAGService(None, None, None).run("question", "unregistered")


def test_guarded_out_of_scope_question_is_blocked_before_generation():
    from src.generation.guardrails import GuardrailEngine

    class NeverCalled:
        model_id = "fake"
        revision = "test"

        def count_input_tokens(self, question, context):
            raise AssertionError("Blocked request must not build a context")

        def generate(self, question, context):
            raise AssertionError("Blocked request must not call the generator")

    class Retriever:
        def verify_encoder(self, encoder):
            return None

    class Encoder:
        model_id = "fake"
        revision = "test"
        dimension = 1

    service = RAGService(Retriever(), Encoder(), NeverCalled(), guardrails=GuardrailEngine())
    result = service.run("Quels sont mes droits de consommateur ?", RunMode.RAG_GUARDED)
    assert result["public"]["status"] == "out_of_scope"
    assert result["public"]["answer"] is None
    assert result["audit"]["generation_attempted"] is False


def test_output_importer_checks_safe_bundle_member_names():
    path = Path(__file__).resolve().parents[1] / "scripts/48_import_integrated_rag_bundle.py"
    spec = importlib.util.spec_from_file_location("phase06f_importer_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.safe_name("nested/result.jsonl")
    for bad in ("../outside", "/absolute", "nested\\outside"):
        with pytest.raises(ValueError, match="Unsafe ZIP"):
            module.safe_name(bad)


def test_input_preparer_does_not_open_combined_dev_test_questions():
    path = Path(__file__).resolve().parents[1] / "scripts/47_prepare_integrated_rag_bundle.py"
    source = path.read_text(encoding="utf-8")
    assert "retrieval_questions.jsonl" not in source
    assert '"SMOKE_LAB_01"' in source and '"SMOKE_OOS_01"' in source


def test_eligible_corpus_sha_comes_from_real_embedding_manifest():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/operational_rag.yaml").read_text(encoding="utf-8"))
    # The effective YAML stores artifact hashes under retriever.artifacts;
    # the eligible-subset hash is recorded by the versioned embedding manifest.
    assert "artifacts" not in config["dataset"]
    script = root / "scripts/47_prepare_integrated_rag_bundle.py"
    spec = importlib.util.spec_from_file_location("phase06f_bundle_preparer_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest_path = root / module.EMBEDDING_MANIFEST
    eligible_path = root / module.DATA_FILES[3]
    expected = module.eligible_sha_from_manifest(manifest_path)
    actual = hashlib.sha256(eligible_path.read_bytes()).hexdigest()
    assert expected == actual
