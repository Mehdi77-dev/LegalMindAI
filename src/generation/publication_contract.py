"""Explicit, conservative publication contract for generated legal answers."""
from __future__ import annotations

from typing import Any

POLICY_VERSION = "phase06g5_publication_policy_v1"

_MESSAGES = {
    "out_of_scope": "Cette question est hors du périmètre documentaire fiable de l’assistant.",
    "clarification_required": "La question nécessite une précision avant toute recherche documentaire.",
    "insufficient_context": "Les passages récupérés ne suffisent pas à étayer une réponse complète.",
    "invalid_citations": "Les références générées ne peuvent pas être reliées de façon fiable aux sources récupérées.",
    "truncated_response": "La réponse a été interrompue par la limite de génération et n’est pas affichée comme réponse juridique.",
    "generation_error": "La génération n’a pas abouti; aucune réponse juridique n’est disponible.",
    "generator_unavailable": "Le générateur est indisponible; aucune réponse juridique n’a été générée.",
    "partial_answer": "Les éléments disponibles ne permettent pas de publier une réponse complète et suffisamment justifiée.",
    "invalid_question": "La question est vide ou invalide.",
}


def decide_publication(
    *,
    generation_attempted: bool,
    generation_status: str,
    raw_response: str | None,
    finish_reason: str | None,
    truncated: bool,
    attribution: dict[str, Any] | None,
    guardrail_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Decide whether to display the unmodified response; never edits text."""
    raw = None if raw_response is None else str(raw_response)
    guard = guardrail_decision or {}
    reasons: list[str] = []
    display_message: str | None = None
    allowed = False

    if not generation_attempted:
        code = str(guard.get("status") or generation_status or "generation_error")
        reason = str(guard.get("reason_code") or "generation_not_attempted")
        display_message = _MESSAGES.get(code, _MESSAGES["insufficient_context"])
        reasons.append(reason)
        decision = code
    elif generation_status != "generated":
        decision = "generation_error"
        reasons.append("generation_status_not_successful")
        display_message = _MESSAGES[decision]
    elif not raw or not raw.strip():
        decision = "generation_error"
        reasons.append("empty_response")
        display_message = _MESSAGES[decision]
    elif truncated:
        decision = "truncated_response"
        reasons.append("generation_limit_reached")
        display_message = _MESSAGES[decision]
    else:
        attribution = attribution or {}
        attr_status = str(attribution.get("status", "no_reference"))
        if attr_status in {"contradictory_document_attribution", "ambiguous_reference", "unresolved_reference"}:
            decision = "invalid_citations"
            reasons.append(f"attribution_{attr_status}")
            display_message = _MESSAGES[decision]
        elif guard.get("status") in {"out_of_scope", "clarification_required", "insufficient_context", "invalid_citations", "partial_answer", "truncated_response", "generation_error", "invalid_question"}:
            decision = str(guard["status"])
            reasons.append(str(guard.get("reason_code") or "guardrail_policy_block"))
            display_message = _MESSAGES.get(decision, _MESSAGES["insufficient_context"])
        elif attr_status != "source_known":
            decision = "insufficient_context"
            reasons.append("no_resolved_source")
            display_message = _MESSAGES[decision]
        else:
            decision = "structurally_cited_unverified"
            allowed = True
            reasons.append("structural_checks_passed_semantic_support_not_assessed")

    published = raw if allowed else None
    warnings = []
    if allowed:
        warnings.append("Les sources sont résolues structurellement; le soutien sémantique et la validité juridique ne sont pas vérifiés.")
    return {
        "policy_version": POLICY_VERSION,
        "generation_attempted": bool(generation_attempted),
        "generation_status": generation_status,
        "raw_response": raw,
        "finish_reason": finish_reason,
        "truncated": bool(truncated),
        "decision": decision,
        "reason_codes": reasons,
        "checks": ["generation_state", "nonempty", "truncation", "source_attribution", "guardrail_decision"],
        "publication_allowed": allowed,
        "published_response": published,
        "abstention_or_clarification_message": display_message,
        "warnings": warnings,
        "semantic_support_assessed": False,
        "raw_preserved_when_blocked": bool(raw is not None and not allowed),
    }
