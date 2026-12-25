from __future__ import annotations

import json
from pathlib import Path
import yaml

from src.generation.citation_attribution import audit_document_attribution
from src.generation.publication_contract import decide_publication


ALIASES = {
    "documents": {
        "OBL_DOC_1913": {"aliases": ["Code des Obligations et des Contrats", "DOC"], "retrieval_eligible": True},
        "NOT_IN_ELIGIBLE_CORPUS_FAMILY": {"aliases": ["Code de la famille marocain", "Code de la famille"], "retrieval_eligible": False},
    }
}

DOC_ART_4 = {
    "article_id": "OBL_DOC_1913_ART_0004",
    "article_number": "4",
    "document_id": "OBL_DOC_1913",
    "document_title": "Code des Obligations et des Contrats",
    "chunk_id": "OBL_DOC_1913_ART_0004__C000",
    "source_id": "SRC:OBL_DOC_1913_ART_0004",
}


def test_document_alias_contradiction_is_detected_without_rewriting_text() -> None:
    raw = "Selon l'article 4 du Code de la famille marocain, le mineur peut..."
    result = audit_document_attribution(raw, [DOC_ART_4], ALIASES)
    assert result["status"] == "contradictory_document_attribution"
    assert result["raw_response"] == raw
    assert result["automatic_document_replacement"] is False
    assert result["document_attribution_conflicts"][0]["source"]["document_id"] == "OBL_DOC_1913"


def test_matching_document_alias_resolves_to_canonical_source() -> None:
    raw = "Selon l'article 4 du Code des Obligations et des Contrats, ..."
    result = audit_document_attribution(raw, [DOC_ART_4], ALIASES)
    assert result["status"] == "source_known"
    assert result["article_number_resolution"][0]["document_attribution_status"] == "explicit_match"


def test_explicit_document_alias_disambiguates_shared_article_number() -> None:
    labor_article_4 = {
        "article_id": "LAB_LAW_65_99_ART_0004", "article_number": "4",
        "document_id": "LAB_LAW_65_99", "document_title": "Code du travail",
        "source_id": "SRC:LAB_LAW_65_99_ART_0004",
    }
    aliases = {"documents": {**ALIASES["documents"],
        "LAB_LAW_65_99": {"aliases": ["Code du travail"], "retrieval_eligible": True}}}
    both = [DOC_ART_4, labor_article_4]
    no_document = audit_document_attribution("Selon l'article 4, ...", both, aliases)
    assert no_document["status"] == "ambiguous_reference"
    explicit_doc = audit_document_attribution("Selon l'article 4 du DOC, ...", both, aliases)
    # Attribution identifies the DOC candidate; the citation validator still
    # reports a numeric citation ambiguity because no canonical source ID exists.
    assert explicit_doc["status"] == "ambiguous_reference"
    assert explicit_doc["article_number_resolution"][0]["document_attribution_status"] == "explicit_match"
    assert explicit_doc["article_number_resolution"][0]["resolved_sources"][0]["document_id"] == "OBL_DOC_1913"


def test_unknown_article_number_is_not_treated_as_resolved() -> None:
    result = audit_document_attribution("Selon l'article 999 du DOC, ...", [DOC_ART_4], ALIASES)
    assert result["status"] == "unresolved_reference"


def test_truncated_response_is_preserved_but_not_published() -> None:
    raw = "L'employeur doit remettre le certificat dans un délai de"
    attribution = {"status": "source_known"}
    result = decide_publication(
        generation_attempted=True, generation_status="generated", raw_response=raw,
        finish_reason=None, truncated=True, attribution=attribution,
    )
    assert result["decision"] == "truncated_response"
    assert result["publication_allowed"] is False
    assert result["published_response"] is None
    assert result["raw_response"] == raw
    assert result["raw_preserved_when_blocked"] is True


def test_pre_generation_out_of_scope_is_explicit_abstention() -> None:
    result = decide_publication(
        generation_attempted=False, generation_status="not_attempted", raw_response=None,
        finish_reason=None, truncated=False, attribution=None,
        guardrail_decision={"status": "out_of_scope", "reason_code": "domain_outside_reliable_corpus"},
    )
    assert result["decision"] == "out_of_scope"
    assert result["publication_allowed"] is False
    assert result["published_response"] is None
    assert result["abstention_or_clarification_message"]


def test_generator_unavailable_is_not_confused_with_generation_error() -> None:
    result = decide_publication(
        generation_attempted=False, generation_status="generator_unavailable", raw_response=None,
        finish_reason=None, truncated=False, attribution=None,
        guardrail_decision={"status": "generator_unavailable", "reason_code": "no_inference_provider"},
    )
    assert result["decision"] == "generator_unavailable"
    assert "indisponible" in result["abstention_or_clarification_message"]
    assert not result["publication_allowed"]


def test_structural_source_does_not_claim_legal_validation() -> None:
    raw = "Selon l'article 4 du Code des Obligations et des Contrats, ..."
    result = decide_publication(
        generation_attempted=True, generation_status="generated", raw_response=raw,
        finish_reason="stop", truncated=False,
        attribution=audit_document_attribution(raw, [DOC_ART_4], ALIASES),
        guardrail_decision={"status": "structurally_cited_unverified"},
    )
    assert result["publication_allowed"] is True
    assert result["published_response"] == raw
    assert result["semantic_support_assessed"] is False
    assert result["warnings"]


def test_partial_answer_is_not_silently_trimmed_and_not_published() -> None:
    raw = "Le délai est de huit jours. Une autre affirmation sans source."
    result = decide_publication(
        generation_attempted=True, generation_status="generated", raw_response=raw,
        finish_reason="stop", truncated=False, attribution={"status": "source_known"},
        guardrail_decision={"status": "partial_answer", "reason_code": "citation_coverage_heuristic"},
    )
    assert result["publication_allowed"] is False
    assert result["published_response"] is None
    assert result["raw_response"] == raw


def test_g0_g1_configuration_differs_only_by_output_limit() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/phase06g5_g0_g1_confirmation.yaml").read_text(encoding="utf-8"))
    assert cfg["generator"]["model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert cfg["generator"]["precision"] == "fp16"
    assert cfg["generator"]["do_sample"] is False
    assert cfg["generator"]["max_new_tokens"] == {"G0": 256, "G1": 512}
    assert cfg["context"]["prompt_id"] == "phase06b_rag_reference"
    assert cfg["context"]["prompt_revision"] == "phase06b_notebook_09_RAG_SYSTEM"
    assert cfg["context"]["same_passage_ids_for_g0_g1"] is True
    assert cfg["guardrails"]["cosine_threshold_enabled"] is False


def test_pending_16_question_file_is_not_research_test_or_annotation_payload() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "data/evaluation/candidates/phase06g5_g0_g1_dev16_candidate.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 16
    assert len({r["question_id"] for r in rows}) == 16
    assert all(r["split"] == "dev_candidate" and r["annotation_status"] == "pending" for r in rows)
    assert sum(r["answerable"] is True for r in rows) == 12
    assert sum(r["answerable"] is False for r in rows) == 4
