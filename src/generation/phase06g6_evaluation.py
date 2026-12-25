"""Small orchestration for the experimental 6G.6 retrospective policy."""
from __future__ import annotations

from typing import Any

from src.generation.citation_attribution import audit_document_attribution
from src.generation.citation_validation_v2_experimental import resolve_source_citations
from src.generation.citation_evidence_v3_experimental import classify_article_mentions
from src.generation.guardrails_v3_experimental import ExperimentalGuardrailsV3
from src.generation.publication_contract_v2_experimental import decide_publication_v2


def evaluate_record(question: str, passages: list[dict[str, Any]], *, generation_attempted: bool,
                    generation_status: str, raw_response: str | None, finish_reason: str | None,
                    truncated: bool, scope_config: dict[str, Any], alias_config: dict[str, Any]) -> dict[str, Any]:
    guard = ExperimentalGuardrailsV3(scope_config)
    pre = guard.precheck(question, passages)
    audit = resolve_source_citations(raw_response or "", passages, allow_deterministic_repair=False) if generation_attempted else None
    attribution = audit_document_attribution(raw_response or "", passages, alias_config, citation_audit=audit) if audit else None
    if not generation_attempted:
        decision = pre
    elif audit is None:
        decision = {"status": "generation_error", "reason_code": "generation_attempt_missing_audit", "signals": []}
    else:
        decision = guard.postcheck(raw_response or "", audit, truncated=truncated, passages=passages)
        if not pre.get("generation_allowed", False):
            decision = {**pre, "status": pre.get("status"), "signals": {"precheck": pre.get("signals", []), "postcheck": decision}}
        elif attribution and attribution.get("status") in {"contradictory_document_attribution", "ambiguous_reference", "unresolved_reference"}:
            decision = {**decision, "status": "invalid_citations", "reason_code": "document_attribution_not_reliable",
                        "signals": {**(decision.get("signals") or {}), "document_attribution": attribution}}
    publication = decide_publication_v2(generation_attempted=generation_attempted,
        generation_status=generation_status, raw_response=raw_response, finish_reason=finish_reason,
        truncated=truncated, attribution=attribution, guardrail_decision=decision)
    return {"precheck": pre, "citation_audit": audit.to_dict() if audit else None,
            "citation_mentions": classify_article_mentions(raw_response or "", passages) if audit else [],
            "attribution": attribution, "guardrail_decision": decision, "publication": publication}
