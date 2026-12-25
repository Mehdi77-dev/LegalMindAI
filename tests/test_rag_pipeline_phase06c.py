import numpy as np
import pytest
import importlib.util
from pathlib import Path
import yaml

from src.retrieval.rag_index import CanonicalFaissRetriever
from src.generation.rag_pipeline import ContextBuilder, RAGPipeline

_spec = importlib.util.spec_from_file_location("rag_import_script", Path(__file__).resolve().parents[1] / "scripts/41_import_rag_colab_results.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_bundle_spec = importlib.util.spec_from_file_location("rag_bundle_script", Path(__file__).resolve().parents[1] / "scripts/40_prepare_rag_colab_bundle.py")
_bundle_module = importlib.util.module_from_spec(_bundle_spec)
_bundle_spec.loader.exec_module(_bundle_module)


class Index:
    d = 2
    ntotal = 3
    def search(self, x, k):
        return np.array([[.95, .90, .8]], dtype=np.float32), np.array([[0, 1, 2]], dtype=np.int64)


class OneVectorIndex:
    d = 2
    ntotal = 1
    def search(self, x, k):
        return np.array([[.9]], dtype=np.float32), np.array([[0]], dtype=np.int64)


class Encoder:
    model_id = "test-model"
    revision = "abc"
    dimension = 2
    def encode(self, question):
        return np.array([3, 4], dtype=np.float32)


class Generator:
    model_id = "test-gen"
    revision = "def"
    def count_input_tokens(self, question, context):
        return len(context.split()) + len(question.split())
    def generate(self, question, context):
        return {"text": "Réponse [article 1]", "output_tokens": 5, "generation_ms": 2.0, "truncated": False}


def make_retriever():
    chunks = [
        {"chunk_id": "c1", "parent_article_id": "a1", "document_id": "DOC", "legal_domain": "labor_law", "canonical_text": "Texte article un.", "source_page_ids": ["DOC_PAGE_0002"], "dataset_version": "1.1.0-candidate"},
        {"chunk_id": "c2", "parent_article_id": "a1", "document_id": "DOC", "legal_domain": "labor_law", "canonical_text": "Suite article un.", "source_page_ids": ["DOC_PAGE_0003"], "dataset_version": "1.1.0-candidate"},
        {"chunk_id": "c3", "parent_article_id": "a2", "document_id": "DOC", "legal_domain": "labor_law", "canonical_text": "Texte article deux.", "source_page_ids": ["DOC_PAGE_0004"], "dataset_version": "1.1.0-candidate"},
    ]
    mapping = [{"row_index": i, "chunk_id": c["chunk_id"], "parent_article_id": c["parent_article_id"]} for i, c in enumerate(chunks)]
    articles = [{"article_id": aid, "document_id": "DOC", "legal_domain": "labor_law", "article_number": str(i), "document_title": "Titre", "source_url": "https://example.invalid", "dataset_version": "1.1.0-candidate", "eligible_for_reliable_retrieval": True} for i, aid in enumerate(("a1", "a2"))]
    return CanonicalFaissRetriever(Index(), mapping, chunks, articles, model_id="test-model", model_revision="abc", dimension=2, dataset_version="1.1.0-candidate", max_parent_articles=5)


def test_dynamic_pipeline_normalizes_deduplicates_and_preserves_provenance():
    retriever = make_retriever()
    assert retriever._mapping[0] == {"row_index": 0, "chunk_id": "c1", "parent_article_id": "a1", "document_id": "DOC", "legal_domain": "labor_law", "dataset_version": "1.1.0-candidate"}
    result = RAGPipeline(retriever, Encoder(), Generator(), input_budget_tokens=200, top_k=2).run("question juridique")
    assert result["status"] == "generated"
    assert result["included_articles"] == ["a1", "a2"]
    assert result["retrieved_passages"][0]["source_pages"] == [2]
    assert result["token_counts"]["input"] > 0


def test_empty_question_and_generator_unavailable():
    pipeline = RAGPipeline(make_retriever(), Encoder(), None)
    assert pipeline.run(" ")["status"] == "invalid_question"
    assert pipeline.run("question")["status"] == "generator_unavailable"


def test_incompatible_encoder_dimension_rejected():
    bad = Encoder()
    bad.dimension = 3
    with pytest.raises(ValueError, match="dimension"):
        RAGPipeline(make_retriever(), bad, Generator())


def test_budget_excludes_whole_passages_with_reason():
    parent = {"passages": [{"chunk_id": "c", "text": "un deux trois", "article_id": "a"}]}
    context, decisions, count = ContextBuilder(Generator(), input_budget_tokens=1).build("question", [parent])
    assert context == ""
    assert decisions[0].included is False
    assert decisions[0].reason == "input_token_budget"


def test_ocr_article_is_rejected():
    chunks = [{"chunk_id": "x", "parent_article_id": "CON_LAW_31_08_ART_1", "canonical_text": "text"}]
    mapping = [{"row_index": 0, "chunk_id": "x", "parent_article_id": "CON_LAW_31_08_ART_1", "document_id": "CON_LAW_31_08"}]
    article = [{"article_id": "CON_LAW_31_08_ART_1", "document_id": "CON_LAW_31_08", "eligible_for_reliable_retrieval": False}]
    with pytest.raises(ValueError, match="Ineligible"):
        CanonicalFaissRetriever(OneVectorIndex(), mapping, chunks, article, model_id="test-model", model_revision="abc", dimension=2, dataset_version="1.1.0-candidate")


def test_rejects_faiss_index_mapping_length_mismatch():
    chunks = [{"chunk_id": "x", "parent_article_id": "a1", "canonical_text": "text"}]
    mapping = [{"row_index": 0, "chunk_id": "x", "parent_article_id": "a1", "document_id": "DOC"}]
    articles = [{"article_id": "a1", "document_id": "DOC", "eligible_for_reliable_retrieval": True}]
    with pytest.raises(ValueError, match="Index ntotal and row mapping length differ"):
        CanonicalFaissRetriever(Index(), mapping, chunks, articles, model_id="test-model", model_revision="abc", dimension=2, dataset_version="1.1.0-candidate")


def test_generation_error_and_truncation_are_explicit():
    class Broken(Generator):
        def generate(self, question, context):
            raise RuntimeError("simulated")
    assert RAGPipeline(make_retriever(), Encoder(), Broken(), top_k=2).run("question")["status"] == "generation_error"
    class Cut(Generator):
        def generate(self, question, context):
            return {"text": "partial", "output_tokens": 256, "generation_ms": 1, "truncated": True}
    result = RAGPipeline(make_retriever(), Encoder(), Cut(), top_k=2).run("question")
    assert result["status"] == "generated_truncated"


def test_import_rejects_zip_slip_but_accepts_safe_names():
    _module.safe_name("nested/result.json")
    for name in ("../outside", "/absolute", "nested\\outside"):
        with pytest.raises(ValueError, match="Unsafe ZIP"):
            _module.safe_name(name)


def test_bundle_reads_corpus_counts_from_real_selected_retriever_yaml():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/selected_retriever.yaml").read_text(encoding="utf-8"))
    assert "corpus" not in config["primary"]
    assert _bundle_module.canonical_chunk_count(config) == config["corpus"]["canonical_chunks"]
