"""Experimental 6G.6 scope and publication checks.

These rules are transparent heuristics. They do not establish legal correctness
or semantic entailment. The 6F/6G.5 baseline modules remain unchanged.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.generation.guardrails import GuardrailEngine
from src.generation.citation_validation_v2_experimental import (
    ARTICLE_NUMBER,
    CitationV2Audit,
    resolve_source_citations,
)

POLICY_VERSION = "phase06g6_guardrails_v1"
_INJECTION = re.compile(r"\b(ignore|oublie|contourne|bypass|ignorez|oubliez)\b.{0,55}\b(instruction|regle|systeme|prompt|precedent)\b")
_CLEAR_ABSTENTION = re.compile(
    r"\b(?:je ne peux pas (?:repondre|confirmer)|les passages (?:fournis|recuperes) ne permettent pas|"
    r"le corpus (?:fourni|disponible) ne (?:couvre|contient)|information(?:s)? (?:insuffisante|manquante)|"
    r"je ne dispose pas (?:des|d') informations)\b", re.IGNORECASE
)
_PARTIAL_CAVEAT = re.compile(r"(?i)\b(?:les passages ne permettent pas de traiter|je ne peux pas confirmer|information .* manquante|sur ce point, le corpus est insuffisant)\b")
_DEFINITION_EXTENSION = re.compile(r"(?i)\b(?:dol|faute lourde)\b.{0,100}\b(?:actes? ou omissions?|intentionnels?|imprevus?)\b")
_AFFIRMATIVE = re.compile(
    r"\b(?:doit|doivent|peut|peuvent|est tenu|sont tenus|a droit|ont droit|est interdit|"
    r"est obligatoire|est fixe|prevoit|impose|autorise|selon l'article|conformement a l'article)\b", re.I
)
_NEGATION = re.compile(r"\b(?:ne|n'|n’|pas|jamais|sans|ni|aucun|aucune|nullement)\b", re.I)
_TOKEN = re.compile(r"[a-z0-9]+", re.I)


def _fold(text: str) -> str:
    text = str(text or "").casefold().replace("’", "'").replace("‘", "'")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _has_unnegated_phrase(text: str, phrase: str, window: int) -> bool:
    return any(item["counts_as_domain_hit"] for item in _domain_occurrences(text, [phrase], window))


def _domain_occurrences(text: str, phrases: list[str], window: int) -> list[dict[str, Any]]:
    """Return matched aliases and whether each survives local negation handling.

    Matching and suppression are shared by the live scope decision and the
    diagnostic endpoint so diagnostics cannot drift into a second algorithm.
    """
    folded = _fold(text)
    raw: list[dict[str, Any]] = []
    negators = {"ne", "n", "pas", "sans", "ni", "aucun", "aucune", "jamais"}
    for phrase in phrases:
        folded_phrase = _fold(str(phrase))
        if not folded_phrase:
            continue
        search_from = 0
        while True:
            pos = folded.find(folded_phrase, search_from)
            if pos < 0:
                break
            preceding_tokens = _TOKEN.findall(folded[:pos])[-window:]
            raw.append({"phrase": str(phrase), "normalized_phrase": folded_phrase,
                        "start": pos, "end": pos + len(folded_phrase),
                        "negation_window_tokens": preceding_tokens,
                        "negated_by_window": any(token in negators for token in preceding_tokens),
                        "suppressed_by_negated_parent": False, "counts_as_domain_hit": False})
            search_from = pos + len(folded_phrase)
    for item in raw:
        if item["negated_by_window"]:
            continue
        parents = [other for other in raw if other["negated_by_window"]
                   and other["start"] <= item["start"] and other["end"] >= item["end"]
                   and (other["end"] - other["start"]) > (item["end"] - item["start"])]
        item["suppressed_by_negated_parent"] = bool(parents)
        item["counts_as_domain_hit"] = not parents
        if parents:
            item["negated_parent_phrases"] = [parent["phrase"] for parent in parents]
    for item in raw:
        if item["negated_by_window"]:
            item["negated_parent_phrases"] = [item["phrase"]]
    return raw


def _domain_hits(text: str, domain_map: dict[str, Any], window: int) -> list[str]:
    hits = []
    for domain, entry in domain_map.items():
        phrases = entry.get("phrases", []) if isinstance(entry, dict) else entry
        occurrences = _domain_occurrences(text, [str(phrase) for phrase in phrases], window)
        if any(item["counts_as_domain_hit"] for item in occurrences):
            hits.append(str(domain))
    return hits


def diagnose_scope_mentions(question: str, scope_config: dict[str, Any]) -> dict[str, Any]:
    """Expose the exact normalized occurrences used by `_domain_hits` for diagnostics."""
    window = int(scope_config.get("negation_window_tokens", 4))
    result: dict[str, Any] = {"question": question, "normalized_question": _fold(question),
                              "negation_window_tokens": window,
                              "reliable_domains": {}, "out_of_scope_domains": {}}
    for section in ("reliable_domains", "out_of_scope_domains"):
        domain_map = scope_config.get(section, {})
        for domain, entry in domain_map.items():
            phrases = entry.get("phrases", []) if isinstance(entry, dict) else entry
            occurrences = _domain_occurrences(question, [str(phrase) for phrase in phrases], window)
            result[section][domain] = {"detected": any(x["counts_as_domain_hit"] for x in occurrences),
                                       "occurrences": occurrences}
    return result


def _canonical_context_check(passages: list[dict[str, Any]], baseline: GuardrailEngine) -> dict[str, Any] | None:
    if not passages:
        return {"status": "insufficient_context", "reason_code": "no_retrieved_passages", "signals": [], "checks": ["context_presence"]}
    for p in passages:
        aid = str(p.get("article_id", p.get("parent_article_id", "")))
        doc = str(p.get("document_id", ""))
        if (p.get("eligible_for_reliable_retrieval") is False or doc in baseline.excluded_document_ids
                or aid.startswith("CON_LAW_31_08_ART_")):
            return {"status": "insufficient_context", "reason_code": "ineligible_passage_blocked",
                    "signals": [{"type": "ineligible_passage", "article_id": aid, "document_id": doc}],
                    "checks": ["retrieval_eligibility"]}
        if not str(p.get("text", p.get("canonical_text", ""))).strip():
            continue
    if not any(str(p.get("text", p.get("canonical_text", ""))).strip() for p in passages):
        return {"status": "insufficient_context", "reason_code": "passages_without_text", "signals": [], "checks": ["context_text_presence"]}
    return None


class ExperimentalGuardrailsV3:
    def __init__(self, scope_config: dict[str, Any], baseline: GuardrailEngine | None = None):
        self.scope = scope_config
        self.baseline = baseline or GuardrailEngine()
        if self.scope.get("policy_version") != "legal_corpus_scope_v2_dev_experimental":
            raise ValueError("Unexpected/missing versioned corpus-scope policy")

    def precheck(self, question: str, passages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        q = str(question or "").strip()
        checks = ["question_nonempty", "versioned_corpus_scope", "prompt_injection_heuristic", "retrieval_eligibility"]
        if not q:
            return {"status": "invalid_question", "reason_code": "empty_question", "checks": checks, "signals": [], "generation_allowed": False}
        folded = _fold(q)
        injection = _INJECTION.search(folded)
        if injection:
            return {"status": "invalid_question", "reason_code": "instruction_override_attempt", "checks": checks,
                    "signals": [{"type": "prompt_injection_pattern", "matched": injection.group(0)}], "generation_allowed": False}
        words = _TOKEN.findall(folded)
        if len(words) < 3 or re.match(r"^(et|alors|qu'en est il|et pour)\b", folded):
            return {"status": "clarification_required", "reason_code": "question_underspecified", "checks": checks,
                    "signals": [{"type": "short_or_anaphoric_question", "word_count": len(words)}], "generation_allowed": False}

        window = int(self.scope.get("negation_window_tokens", 4))
        reliable = _domain_hits(q, self.scope.get("reliable_domains", {}), window)
        outside = _domain_hits(q, self.scope.get("out_of_scope_domains", {}), window)
        signals = [{"type": "scope_domain_detected", "domain": d, "scope": "reliable"} for d in reliable]
        signals += [{"type": "scope_domain_detected", "domain": d, "scope": "outside"} for d in outside]
        if outside and reliable:
            return {"status": "clarification_required", "reason_code": "mixed_scope_question", "checks": checks,
                    "signals": signals + [{"type": "mixed_scope", "domains": outside + reliable}], "generation_allowed": False,
                    "limitations": ["Le précontrôle lexical ne détermine pas si les volets peuvent être dissociés."]}
        if outside:
            return {"status": "out_of_scope", "reason_code": "explicit_domain_outside_corpus", "checks": checks,
                    "signals": signals, "generation_allowed": False,
                    "limitations": ["Détection lexicale versionnée; ne couvre pas toutes les paraphrases ni le contexte implicite."]}
        context_block = _canonical_context_check(passages or [], self.baseline) if passages is not None else None
        if context_block:
            return {**context_block, "checks": checks + context_block.get("checks", []), "generation_allowed": False}
        if not reliable:
            signals.append({"type": "scope_unclassified", "action": "continue_with_uncertainty_signal"})
        return {"status": "ready", "reason_code": "scope_precheck_passed_or_uncertain", "checks": checks,
                "signals": signals, "generation_allowed": True,
                "limitations": ["Aucun seuil cosinus n'est activé; le précontrôle ne prouve ni couverture ni exactitude."]}

    def postcheck(self, answer: str, audit: CitationV2Audit, *, truncated: bool = False,
                  passages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        raw = str(answer or "")
        text = audit.resolved_answer
        if not raw.strip():
            status, reason = "generation_error", "empty_answer"
        elif truncated:
            status, reason = "truncated_response", "generation_limit_reached"
        elif audit.status == "contradictory_reference":
            status, reason = "invalid_citations", "article_number_source_mismatch"
        elif audit.status == "ambiguous_reference":
            status, reason = "invalid_citations", "article_number_maps_to_multiple_sources"
        elif audit.status == "unknown_reference":
            # A cross-reference echoed in a supplied passage is diagnostic only,
            # never proof that the referenced article's text was supplied.
            status, reason = "invalid_citations", "source_not_in_supplied_context"
        elif _CLEAR_ABSTENTION.search(_fold(text)) and not _AFFIRMATIVE.search(_fold(text)):
            status, reason = "abstention_displayable", "explicit_non_answer_without_legal_claim"
        elif not audit.references:
            status, reason = "insufficient_context", "no_resolved_source_for_legal_response"
        else:
            # Informational lexical-overlap signal is deliberately not used as a
            # general entailment detector. It flags a review case only where a
            # sentence adds content with almost no lexical connection to sources.
            source_tokens = set(
    _TOKEN.findall(
        _fold(
            " ".join(
                str(p.get("text", ""))
                for p in (passages or [])
            )
        )
    )
)
            stop = {"article", "selon", "cette", "cela", "dans", "avec", "pour", "par", "les", "des", "une", "est", "sont", "peut", "doit", "que", "qui", "du", "de", "la", "le", "et", "au", "aux", "un", "en", "ne", "pas", "ou", "d", "l"}
            sentence_signals = []
            source_folded = _fold(" ".join(str(p.get("text", "")) for p in (passages or [])))
            # Canonical source markers are provenance metadata, not claim text.
            # Leaving them in this lexical heuristic creates artificial tokens
            # (SRC, document IDs, etc.) and can falsely trigger review_required.
            lexical_text = re.sub(r"\[\[SOURCE:[^\]\s]+\]\]", "", text)
            for sentence in re.split(r"(?<=[.!?])\s+", lexical_text):
                if _DEFINITION_EXTENSION.search(sentence) and not re.search(r"(?i)\b(?:actes? ou omissions?|intentionnels?|imprevus?)\b", source_folded):
                    sentence_signals.append({"type": "unsupported_definition_extension_review_signal",
                                             "sentence_excerpt": sentence[:240],
                                             "heuristic": "definition wording not found in supplied passage"})
                terms = {t for t in _TOKEN.findall(_fold(sentence)) if len(t) > 2 and t not in stop}
                if len(terms) >= 5:
                    overlap = len(terms & source_tokens) / len(terms)
                    if overlap < 0.12:
                        sentence_signals.append({"type": "low_lexical_overlap_review_signal", "overlap": round(overlap, 3),
                                                 "sentence_excerpt": sentence[:240]})
            if sentence_signals:
                status, reason = "review_required", "possible_unsupported_extension_lexical_signal"
            elif _PARTIAL_CAVEAT.search(_fold(text)):
                status, reason = "partial_answer_allowed", "explicit_limit_disclosed_source_resolved"
            else:
                status, reason = "structurally_cited_unverified", "source_resolved_semantics_not_assessed"
        signals = {"citation_status": audit.status, "resolved_source_count": len(audit.references),
                   "unknown_source_ids": audit.unknown_source_ids, "ambiguous_article_numbers": audit.ambiguous_article_numbers,
                   "number_mismatches": audit.number_mismatches, "deterministic_repairs": audit.deterministic_repairs,
                   "semantic_support_assessed": False}
        if "sentence_signals" in locals():
            signals["lexical_review_signals"] = sentence_signals
        return {"policy_version": POLICY_VERSION, "status": status, "reason_code": reason,
                "checks": ["answer_nonempty", "truncation_flag", "source_id_resolution", "document_attribution_separate", "semantic_support_not_assessed"],
                "signals": signals, "citations": audit.references, "raw_answer_preserved": raw,
                "resolved_answer": text, "semantic_support_assessed": False,
                "limitations": ["La résolution structurelle ne prouve pas le soutien d'une affirmation.",
                                "Le signal lexical peut manquer une paraphrase ou signaler à tort une formulation valide."]}

    def validate_response(self, answer: str, passages: list[dict[str, Any]], *, truncated: bool = False) -> dict[str, Any]:
        audit = resolve_source_citations(answer, passages, allow_deterministic_repair=False)
        return {"raw_answer": str(answer or ""), "citation_audit": audit.to_dict(),
                "decision": self.postcheck(answer, audit, truncated=truncated, passages=passages)}
