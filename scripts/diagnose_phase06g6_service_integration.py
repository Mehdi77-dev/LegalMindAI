"""Print real Phase 6G.6 service decisions for the existing integration fixture."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEST_PATH = ROOT / "tests/test_phase06g6_delivery_service.py"
spec = importlib.util.spec_from_file_location("phase06g6_delivery_test_fixture", TEST_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load integration fixture: {TEST_PATH}")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)

from src.generation.phase06g6_evaluation import evaluate_record
from src.generation.rag_pipeline import RAGPipeline


def main() -> None:
    question = "Que doit faire le salarié concernant le bien confié par l'employeur ?"
    passage = fixture.passage()
    retriever = fixture.FakeRetriever(passage)
    encoder = fixture.FakeEncoder()
    generator = fixture.FakeGenerator()

    pre = fixture.Phase06G6DeliveryService(
        retriever, encoder, generator, fixture.SCOPE,
        {"documents": {"LAB_LAW_65_99": {"aliases": ["Code du travail"]}}},
        fixture.config(),
    )
    scope = pre.scope_config
    from src.generation.guardrails_v3_experimental import ExperimentalGuardrailsV3
    precheck_without_context = ExperimentalGuardrailsV3(scope).precheck(question)
    pipeline_result = RAGPipeline(retriever, encoder, generator, input_budget_tokens=2048,
                                  top_k=5, guardrail_engine=None).run(question)
    evaluated = evaluate_record(
        question, pipeline_result["retrieved_passages"],
        generation_attempted=True, generation_status="generated",
        raw_response=pipeline_result["answer"], finish_reason=None,
        truncated=pipeline_result["truncated"], scope_config=scope,
        alias_config=pre.alias_config,
    )
    final = pre.run(question)

    print(json.dumps({
        "fixture_question": question,
        "fixture_passage": passage,
        "raw_response": pipeline_result["answer"],
        "precheck_without_context": precheck_without_context,
        "pipeline_status": pipeline_result["status"],
        "pipeline_passages": pipeline_result["retrieved_passages"],
        "citation_audit": evaluated["citation_audit"],
        "attribution": evaluated["attribution"],
        "postcheck": evaluated["guardrail_decision"],
        "publication": evaluated["publication"],
        "service_public": final["public"],
        "service_audit": final["audit"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
