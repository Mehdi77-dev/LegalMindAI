"""Explicit 6G.6 display contract; raw generated text is never rewritten."""
from __future__ import annotations

from typing import Any

POLICY_VERSION = "phase06g6_publication_v2"
DISPLAY = {
    "out_of_scope": "Cette question est hors du périmètre documentaire fiable de l’assistant.",
    "clarification_required": "La question nécessite une précision avant toute recherche documentaire.",
    "insufficient_context": "Les passages récupérés ne suffisent pas à étayer une réponse juridique.",
    "invalid_citations": "Les références générées ne peuvent pas être reliées sans ambiguïté aux passages fournis.",
    "review_required": "La réponse contient un élément qui nécessite une vérification avant affichage.",
    "truncated_response": "La réponse a été interrompue et n’est pas affichée comme réponse juridique.",
    "generation_error": "La génération n’a pas abouti; aucune réponse juridique n’est disponible.",
    "retrieval_error": "Une erreur technique a interrompu la recherche documentaire; aucune réponse n’a été générée.",
    "generator_unavailable": "Le générateur est indisponible.",
    "invalid_question": "La question est vide ou invalide.",
}
_PRE_GENERATION_BLOCKS = {"out_of_scope", "clarification_required", "insufficient_context", "invalid_question"}


def decide_publication_v2(*, generation_attempted: bool, generation_status: str, raw_response: str | None,
                          finish_reason: str | None, truncated: bool, attribution: dict[str, Any] | None,
                          guardrail_decision: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = None if raw_response is None else str(raw_response)
    guard = guardrail_decision or {}
    reasons: list[str] = []
    semantic_status = str(guard.get("status", ""))
    if not generation_attempted:
        decision = str(guard.get("status") or generation_status or "generation_error")
        reasons.append(str(guard.get("reason_code") or "generation_not_attempted"))
        displayed = DISPLAY.get(decision, DISPLAY["insufficient_context"])
        kind = ("clarification" if decision == "clarification_required" else
                "technical_error" if decision in {"retrieval_error", "generation_error"} else "abstention")
        allowed = True
        legal_allowed = False
        published = None
    elif semantic_status in _PRE_GENERATION_BLOCKS:
        decision = semantic_status
        displayed = DISPLAY.get(decision, DISPLAY["insufficient_context"])
        kind = "clarification" if decision == "clarification_required" else "abstention"
        reasons.append(str(guard.get("reason_code") or "pre_generation_block"))
        allowed, legal_allowed, published = True, False, None
    elif generation_status != "generated" or not raw or not raw.strip():
        decision, displayed, kind = "generation_error", DISPLAY["generation_error"], "abstention"
        reasons.append("generation_failed_or_empty")
        allowed, legal_allowed, published = True, False, None
    elif truncated or semantic_status == "truncated_response":
        decision, displayed, kind = "truncated_response", DISPLAY["truncated_response"], "abstention"
        reasons.append("generation_limit_reached")
        allowed, legal_allowed, published = True, False, None
    elif semantic_status == "abstention_displayable":
        decision, displayed, kind = "abstention_displayable", raw, "model_abstention"
        reasons.append(str(guard.get("reason_code") or "explicit_non_answer"))
        allowed, legal_allowed, published = True, False, None
    elif semantic_status in {"out_of_scope", "clarification_required", "insufficient_context", "invalid_citations", "review_required", "generation_error", "invalid_question"}:
        decision = semantic_status
        displayed = DISPLAY.get(decision, DISPLAY["insufficient_context"])
        kind = "clarification" if decision == "clarification_required" else "abstention"
        reasons.append(str(guard.get("reason_code") or "guardrail_block"))
        allowed, legal_allowed, published = True, False, None
    else:
        attr = attribution or {}
        attr_status = str(attr.get("status", "no_reference"))
        if attr_status in {"contradictory_document_attribution", "ambiguous_reference", "unresolved_reference"}:
            decision, displayed, kind = "invalid_citations", DISPLAY["invalid_citations"], "abstention"
            reasons.append("document_attribution_not_reliable")
            allowed, legal_allowed, published = True, False, None
        elif attr_status != "source_known":
            decision, displayed, kind = "insufficient_context", DISPLAY["insufficient_context"], "abstention"
            reasons.append("no_source_resolved")
            allowed, legal_allowed, published = True, False, None
        else:
            decision = "partial_answer_allowed_with_limit" if semantic_status == "partial_answer_allowed" else "answer_allowed_unverified"
            displayed, kind = raw, "legal_answer"
            reasons.append("structure_checked_semantic_support_not_assessed")
            allowed, legal_allowed, published = True, True, raw
            if decision == "partial_answer_allowed_with_limit":
                displayed = raw + "\n\nLimite : les passages disponibles ne permettent pas de traiter tous les aspects de la question."
    return {"policy_version": POLICY_VERSION, "generation_attempted": bool(generation_attempted),
            "generation_status": generation_status, "raw_response": raw, "finish_reason": finish_reason,
            "truncated": bool(truncated), "decision": decision, "reason_codes": reasons,
            "publication_allowed": bool(allowed), "legal_answer_allowed": bool(legal_allowed),
            "published_response": published, "displayed_text": displayed, "display_kind": kind,
            "abstention_or_clarification_message": displayed if kind in {"abstention", "clarification", "model_abstention"} else None,
            "guardrail_signals": guard.get("signals", {}), "semantic_support_assessed": False,
            "raw_preserved_when_blocked": bool(raw is not None and not legal_allowed)}
