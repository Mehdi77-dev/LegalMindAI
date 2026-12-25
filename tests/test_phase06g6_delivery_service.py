from __future__ import annotations

from pathlib import Path

import yaml

from src.generation.rag_service_phase06g6 import Phase06G6DeliveryService, _configured_prompt

ROOT = Path(__file__).resolve().parents[1]
SCOPE = yaml.safe_load((ROOT / "configs/corpus_scope_phase06g6.yaml").read_text(encoding="utf-8"))


class FakeEncoder:
    model_id = "BAAI/bge-m3"
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    dimension = 1

    def encode(self, question):
        import numpy as np
        return np.asarray([1.0], dtype=np.float32)


class FakeGenerator:
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    revision = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    max_new_tokens = 512
    system_prompt = "P0 test double"

    def count_input_tokens(self, question, context):
        return 20

    def generate(self, question, context):
        return {"text": "Selon l'article 22, le salarié restitue le bien. [[SOURCE:SRC:LAB_LAW_65_99_ART_0022]]",
                "output_tokens": 16, "generation_ms": 12.0, "truncated": False}


class FakeRetriever:
    dimension = 1

    def __init__(self, item):
        self.item = item

    def verify_encoder(self, encoder):
        assert encoder.model_id == "BAAI/bge-m3"

    def search(self, vector, top_k):
        return {"results": [{"article_id": self.item["article_id"], "passages": [self.item]}]}


def config():
    return {"profile_id": "legalmind_phase06g6_delivery_candidate_v1",
            "retriever": {"model_id": "BAAI/bge-m3", "revision": FakeEncoder.revision,
                          "dimension": 1, "top_k_parent_articles": 5},
            "generator": {"model_id": FakeGenerator.model_id, "revision": FakeGenerator.revision,
                          "max_new_tokens": 512, "system": FakeGenerator.system_prompt},
            "context": {"input_budget_tokens": 2048}}


def passage():
    return {"article_id": "LAB_LAW_65_99_ART_0022", "article_number": "22", "document_id": "LAB_LAW_65_99",
            "document_title": "Code du travail", "chunk_id": "LAB_LAW_65_99_ART_0022__C000",
            "source_id": "SRC:LAB_LAW_65_99_ART_0022", "text": "Article 22. Le salarié doit restituer le bien.",
            "source_pages": [20], "source_url": "https://example.test/labor.pdf",
            "dataset_version": "1.1.0-candidate", "similarity_score": 0.72}


def test_service_integrates_scope_block_and_displays_abstention_without_generation():
    service = Phase06G6DeliveryService(None, None, FakeGenerator(), SCOPE,
        {"documents": {}}, config())
    result = service.run("En droit pénal marocain, quelle peine s'applique au vol simple ?")
    assert result["audit"]["generation_attempted"] is False
    assert result["public"]["status"] == "out_of_scope"
    assert result["public"]["legal_answer_allowed"] is False
    assert result["public"]["answer"]
    assert result["audit"]["latency_ms"] == {
        "query_encoding": None,
        "faiss_search_and_hydration": None,
        "generation": None,
        "pipeline_total": None,
    }
    assert result["audit"]["token_counts"] == {"input": None, "output": None}


def test_service_integrates_dynamic_retrieval_generation_and_publication_contract():
    item = passage()
    service = Phase06G6DeliveryService(FakeRetriever(item), FakeEncoder(), FakeGenerator(),
        SCOPE, {"documents": {"LAB_LAW_65_99": {"aliases": ["Code du travail"]}}}, config())
    result = service.run("Que doit faire le salarié concernant le bien confié par l'employeur ?")
    assert result["audit"]["generation_attempted"] is True
    assert result["audit"]["policy_version"] == "phase06g6_publication_v2"
    assert result["public"]["legal_answer_allowed"] is True
    assert result["public"]["citations"][0]["article_id"] == item["article_id"]
    assert result["audit"]["raw_response"] == result["public"]["answer"]


def test_delivery_config_reads_p0_from_generator_system():
    candidate = yaml.safe_load((ROOT / "configs/phase06g6_delivery_candidate.yaml").read_text(encoding="utf-8"))
    assert _configured_prompt(candidate) == candidate["generator"]["system"]


def test_delivery_config_rejects_missing_prompt_at_canonical_path():
    import pytest

    with pytest.raises(ValueError, match="generator.system"):
        _configured_prompt({"prompt": {"system": "legacy misplaced prompt"}})


def test_clarification_and_context_or_retrieval_errors_keep_absent_measurements_explicit():
    blocked = Phase06G6DeliveryService(None, None, FakeGenerator(), SCOPE,
        {"documents": {}}, config()).run("Et alors ?")
    assert blocked["public"]["status"] == "clarification_required"
    assert blocked["audit"]["generation_attempted"] is False
    assert blocked["audit"]["latency_ms"]["generation"] is None
    assert blocked["audit"]["token_counts"] == {"input": None, "output": None}

    class EmptyRetriever(FakeRetriever):
        def search(self, vector, top_k):
            return {"results": []}

    context_missing = Phase06G6DeliveryService(EmptyRetriever(passage()), FakeEncoder(), FakeGenerator(),
        SCOPE, {"documents": {}}, config()).run("Que doit faire le salarié ?")
    assert context_missing["public"]["status"] == "insufficient_context"
    assert context_missing["audit"]["generation_attempted"] is False
    assert context_missing["audit"]["latency_ms"]["query_encoding"] is not None
    assert context_missing["audit"]["latency_ms"]["generation"] is None

    class BrokenRetriever(FakeRetriever):
        def search(self, vector, top_k):
            raise RuntimeError("synthetic retrieval failure")

    retrieval_error = Phase06G6DeliveryService(BrokenRetriever(passage()), FakeEncoder(), FakeGenerator(),
        SCOPE, {"documents": {}}, config()).run("Que doit faire le salarié ?")
    assert retrieval_error["public"]["status"] == "retrieval_error"
    assert retrieval_error["public"]["display_kind"] == "technical_error"
    assert "erreur technique" in retrieval_error["public"]["answer"].lower()
    assert retrieval_error["public"]["legal_answer_allowed"] is False
    assert retrieval_error["audit"]["generation_attempted"] is False
    assert retrieval_error["audit"]["latency_ms"]["generation"] is None
    assert retrieval_error["audit"]["token_counts"] == {"input": None, "output": None}
