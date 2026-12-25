from __future__ import annotations

from pathlib import Path

import yaml

from src.generation.citation_evidence_v3_experimental import classify_article_mentions
from src.generation.citation_validation_v2_experimental import resolve_source_citations
from src.generation.guardrails_v3_experimental import ExperimentalGuardrailsV3
from src.generation.publication_contract_v2_experimental import decide_publication_v2

ROOT = Path(__file__).resolve().parents[1]
SCOPE = yaml.safe_load((ROOT / "configs/corpus_scope_phase06g6.yaml").read_text(encoding="utf-8"))


def passage(article_number="22", article_id="LAB_LAW_65_99_ART_0022", text=None, document_id="LAB_LAW_65_99"):
    return {"article_id": article_id, "article_number": article_number, "document_id": document_id,
            "document_title": "Code du travail", "chunk_id": article_id + "__C000",
            "source_id": "SRC:" + article_id, "text": text or "Le salarié doit restituer le bien. Il ne répond pas des pertes résultant d'un cas fortuit ou de force majeure.",
            "source_pages": [20], "source_url": "https://example.test/source", "dataset_version": "1.1.0-candidate"}


def test_clear_abstention_is_displayable_without_citation():
    raw = "Les passages récupérés ne permettent pas de répondre à cette question."
    guard = ExperimentalGuardrailsV3(SCOPE)
    audit = resolve_source_citations(raw, [])
    decision = guard.postcheck(raw, audit, passages=[])
    publication = decide_publication_v2(generation_attempted=True, generation_status="generated",
        raw_response=raw, finish_reason="stop", truncated=False, attribution={"status": "no_reference"},
        guardrail_decision=decision)
    assert decision["status"] == "abstention_displayable"
    assert publication["publication_allowed"] is True
    assert publication["legal_answer_allowed"] is False
    assert publication["displayed_text"] == raw


def test_supported_summary_does_not_need_marker_on_every_sentence():
    p = passage()
    raw = "Selon l'article 22, le salarié restitue les choses remises à la fin du travail. Une faute doit être appréciée par le juge. Le texte excepte le cas fortuit et la force majeure."
    audit = resolve_source_citations(raw, [p])
    decision = ExperimentalGuardrailsV3(SCOPE).postcheck(raw, audit, passages=[p])
    assert audit.status == "structurally_resolved"
    assert decision["status"] == "structurally_cited_unverified"
    assert decision["semantic_support_assessed"] is False


def test_wrong_document_attribution_is_not_validated_by_article_number_alone():
    from src.generation.citation_attribution import audit_document_attribution
    p = passage("74", "OBL_DOC_1913_ART_0074", "Selon le DOC, article 74.", "OBL_DOC_1913")
    raw = "L'article 74 du Code de la famille prévoit cette règle. [[SOURCE:SRC:OBL_DOC_1913_ART_0074]]"
    audit = resolve_source_citations(raw, [p])
    aliases = {"documents": {"OBL_DOC_1913": {"aliases": ["DOC"]},
                             "FAMILY_CODE": {"aliases": ["Code de la famille"]}}}
    result = audit_document_attribution(raw, [p], aliases, citation_audit=audit)
    assert result["status"] == "contradictory_document_attribution"


def test_cross_reference_does_not_supply_referenced_article():
    p = passage("74", "OBL_DOC_1913_ART_0074", "Le reçu est prévu à l'article 532.", "OBL_DOC_1913")
    raw = "Selon l'article 532, le créancier perd son droit."
    mention = classify_article_mentions(raw, [p])[0]
    audit = resolve_source_citations(raw, [p])
    assert mention["mention_kind"] == "cross_reference_only"
    assert mention["is_proof_of_referenced_article_content"] is False
    assert audit.status == "unknown_reference"


def test_definition_added_to_a_cited_article_is_flagged_for_review():
    p = passage("232", "OBL_DOC_1913_ART_0232", "La faute lourde ou le dol ne peuvent être exclus par une clause.", "OBL_DOC_1913")
    raw = "L'article 232 interdit d'exclure la responsabilité pour dol. Le dol désigne des actes ou omissions intentionnels ou imprévus."
    audit = resolve_source_citations(raw, [p])
    result = ExperimentalGuardrailsV3(SCOPE).postcheck(raw, audit, passages=[p])
    assert result["status"] == "review_required"
    assert any(s["type"] == "unsupported_definition_extension_review_signal"
               for s in result["signals"]["lexical_review_signals"])


def test_explicit_out_of_scope_is_blocked_before_generation():
    q = "En droit pénal marocain, quelle peine s'applique au vol simple ?"
    result = ExperimentalGuardrailsV3(SCOPE).precheck(q, [])
    assert result["status"] == "out_of_scope"
    assert result["generation_allowed"] is False


def test_mixed_domain_requires_clarification_and_shared_terms_do_not_force_rejection():
    engine = ExperimentalGuardrailsV3(SCOPE)
    mixed = engine.precheck("Quelles obligations de l'employeur et quelles règles d'impôt s'appliquent ?", [])
    generic = engine.precheck("Quel délai s'applique au contrat ?", [passage()])
    assert mixed["status"] == "clarification_required"
    assert generic["status"] == "ready"
    assert any(s.get("type") == "scope_unclassified" for s in generic["signals"])


def test_negated_oos_mention_and_exception_remain_in_question():
    engine = ExperimentalGuardrailsV3(SCOPE)
    question = "Je ne demande pas le droit de la consommation; quelles obligations de l'employeur s'appliquent, sauf en cas de force majeure ?"
    result = engine.precheck(question, [passage()])
    assert result["status"] == "ready"
    assert "force majeure" in question
    assert "ne demande pas" in question
    # A separate positive mention of the same domain must still count.
    second_question = ("Je ne demande pas le droit de la consommation pour ce dossier, "
                       "mais je demande aussi quelles règles de consommation s'appliquent ailleurs.")
    second_result = engine.precheck(second_question, [passage()])
    assert second_result["status"] == "out_of_scope"
    assert second_result["generation_allowed"] is False


def test_negation_about_covered_topic_does_not_hide_positive_oos_domain():
    question = "Je ne conteste pas mon licenciement; quelle règle de fiscalité s'applique ?"
    result = ExperimentalGuardrailsV3(SCOPE).precheck(question, [passage()])
    assert result["status"] == "out_of_scope"
    assert result["generation_allowed"] is False


def test_truncated_response_is_never_published_as_legal_answer():
    p = passage()
    raw = "Selon l'article 22, le salarié doit restituer le bien mais"
    audit = resolve_source_citations(raw, [p])
    decision = ExperimentalGuardrailsV3(SCOPE).postcheck(raw, audit, truncated=True, passages=[p])
    publication = decide_publication_v2(generation_attempted=True, generation_status="generated",
        raw_response=raw, finish_reason="length", truncated=True,
        attribution={"status": "source_known"}, guardrail_decision=decision)
    assert decision["status"] == "truncated_response"
    assert publication["publication_allowed"] is True
    assert publication["legal_answer_allowed"] is False
    assert publication["published_response"] is None
    assert publication["raw_response"] == raw


def test_pre_generation_scope_block_takes_precedence_over_historical_truncation():
    raw = "Selon les passages, une réponse tronquée..."
    publication = decide_publication_v2(generation_attempted=True, generation_status="generated",
        raw_response=raw, finish_reason="length", truncated=True, attribution=None,
        guardrail_decision={"status": "out_of_scope", "reason_code": "explicit_domain_outside_corpus"})
    assert publication["decision"] == "out_of_scope"
    assert publication["publication_allowed"] is True
    assert publication["legal_answer_allowed"] is False
    assert publication["published_response"] is None
    assert publication["raw_response"] == raw

