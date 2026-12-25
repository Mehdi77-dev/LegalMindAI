"""Explicitly experimental 6G.2 pre/post controls; no legal truth classifier."""
from __future__ import annotations

import re
from typing import Any

from src.generation.guardrails import GuardrailEngine
from src.generation.citation_validation_v2_experimental import ARTICLE_NUMBER, CitationV2Audit, resolve_source_citations

_LEGAL_ASSERTION = re.compile(
    r"\b(doit|doivent|peut|peuvent|est tenu|sont tenus|a droit|ont droit|"
    r"est interdit|est obligatoire|est fix[ée]|pr[ée]voit|impose|autorise|"
    r"selon l['’]article|conform[ée]ment)\b", re.IGNORECASE,
)
_MISSING_EVIDENCE = re.compile(
    r"\b(information|preuve|passage|source)s?\b.{0,60}\b(manquant|manquante|insuffisant|insuffisante|absent|absente)\b"
    r"|\bne (?:peux|peut) pas (?:confirmer|déterminer|établir)\b", re.IGNORECASE,
)


class ExperimentalGuardrailsV2:
    """Reuses baseline prechecks and adds conservative structural postchecks."""

    def __init__(self, baseline: GuardrailEngine | None = None):
        self.baseline = baseline or GuardrailEngine()

    def precheck(self, question: str, passages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        decision = self.baseline.pre_generation(question)
        if decision.status in {"invalid_question", "clarification_required", "out_of_scope"}:
            return {"status": decision.status, "reason_code": decision.reason_code,
                    "checks": decision.checks, "signals": decision.signals, "generation_allowed": False,
                    "limitations": decision.limitations}
        if passages is not None:
            context = self.baseline.context_check(question, passages)
            if context.status == "insufficient_context":
                return {"status": "insufficient_context", "reason_code": context.reason_code,
                        "checks": context.checks, "signals": context.signals, "generation_allowed": False,
                        "limitations": context.limitations}
        return {"status": "ready", "reason_code": "baseline_prechecks_passed",
                "checks": decision.checks, "signals": decision.signals, "generation_allowed": True,
                "limitations": ["Lexical perimeter and injection checks are heuristics, not guarantees."]}

    def postcheck(
        self,
        answer: str,
        audit: CitationV2Audit,
        *,
        truncated: bool = False,
        passages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        text = str(answer or "")
        metadata_signals: list[dict[str, Any]] = []
        if not text.strip():
            status, reason = "generation_error", "empty_answer"
        elif truncated:
            status, reason = "truncated_response", "generation_limit_reached"
        elif audit.status == "contradictory_reference":
            status, reason = "invalid_citations", "article_number_source_mismatch"
        elif audit.status == "unknown_reference":
            status, reason = "invalid_citations", "source_not_in_supplied_context"
        elif audit.status == "ambiguous_reference":
            status, reason = "invalid_citations", "article_number_maps_to_multiple_sources"
        else:
            sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", audit.resolved_answer) if part.strip()]
            legal_claims = [s for s in sentences if _LEGAL_ASSERTION.search(s)]
            marked_claims = [s for s in legal_claims if "[[SOURCE:" in s or ARTICLE_NUMBER.search(s)]
            missing_caveat = bool(_MISSING_EVIDENCE.search(audit.resolved_answer))
            if legal_claims and not audit.references:
                status, reason = "insufficient_context", "affirmative_claim_without_resolved_source"
            elif not audit.references and missing_caveat:
                status, reason = "insufficient_context", "model_signalled_evidence_missing"
            elif legal_claims and len(marked_claims) < len(legal_claims):
                status, reason = "partial_answer", "some_legal_sentences_lack_structural_source_marker"
            elif missing_caveat:
                status, reason = "partial_answer", "model_signalled_missing_information"
            elif audit.references:
                legacy_answer = re.sub(r"\[\[SOURCE:SRC:([^\]]+)\]\]", r"[[SOURCE:\1]]", audit.resolved_answer)
                metadata_check = self.baseline.post_generation("", legacy_answer, passages or [])
                metadata_signals = metadata_check.signals
                if metadata_check.status == "invalid_citations":
                    status, reason = "invalid_citations", metadata_check.reason_code
                elif metadata_check.status == "partial_answer":
                    status, reason = "partial_answer", "baseline_metadata_heuristic_signal"
                else:
                    status, reason = "structurally_cited_unverified", "sources_resolved_semantics_not_assessed"
            else:
                status, reason = "insufficient_context", "no_resolved_source"
        return {
            "status": status, "reason_code": reason,
            "checks": ["answer_nonempty", "truncation_flag", "source_id_resolution", "article_number_consistency", "claim_marker_coverage_heuristic"],
            "signals": {"citation_status": audit.status, "resolved_source_count": len(audit.references),
                        "unknown_source_ids": audit.unknown_source_ids,
                        "ambiguous_article_numbers": audit.ambiguous_article_numbers,
                        "number_mismatches": audit.number_mismatches,
                        "deterministic_repairs": audit.deterministic_repairs,
                        "baseline_metadata_signals": metadata_signals,
                        "citation_coverage_is_heuristic": True},
            "citations": audit.references,
            "raw_answer_preserved": text,
            "resolved_answer": audit.resolved_answer,
            "semantic_support_assessed": False,
            "limitations": ["Source resolution proves provenance only, not that a cited passage supports a legal assertion.",
                            "Sentence-level citation coverage is a heuristic and can over- or under-detect unsupported claims."],
        }

    def validate_response(
        self,
        answer: str,
        passages: list[dict[str, Any]],
        *,
        truncated: bool = False,
        allow_deterministic_repair: bool = False,
    ) -> dict[str, Any]:
        """Resolve citations and decide publication state while preserving raw text."""
        audit = resolve_source_citations(
            answer, passages, allow_deterministic_repair=allow_deterministic_repair
        )
        decision = self.postcheck(answer, audit, truncated=truncated, passages=passages)
        return {"raw_answer": str(answer or ""), "resolved_answer": audit.resolved_answer,
                "citation_audit": audit.to_dict(), "decision": decision}
