"""Transparent pre/post-generation checks; heuristics are signals, not legal validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import unicodedata
from typing import Any
from pathlib import Path

import yaml

from src.generation.citation_validation import citation_summary


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in value if not unicodedata.combining(c))


def _canonical_date(value: str) -> str:
    months = {"janvier": "01", "fevrier": "02", "mars": "03", "avril": "04", "mai": "05",
              "juin": "06", "juillet": "07", "aout": "08", "septembre": "09", "octobre": "10",
              "novembre": "11", "decembre": "12"}
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value)
    if iso:
        return value
    french = re.fullmatch(r"(\d{1,2})\s+([A-Za-zÀ-ÿ]+)\s+(\d{4})", value.casefold())
    if french:
        month = months.get(_fold(french.group(2)))
        if month:
            return f"{french.group(3)}-{month}-{int(french.group(1)):02d}"
    return value.casefold()


@dataclass
class Decision:
    status: str
    reason_code: str
    checks: list[str] = field(default_factory=list)
    signals: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    passage_ids: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GuardrailEngine:
    """No learned classifier. Domain/ambiguity rules are intentionally conservative."""

    def __init__(
        self,
        *,
        excluded_document_ids: tuple[str, ...] = ("CON_LAW_31_08",),
        weak_similarity_signal: float = 0.50,
    ) -> None:
        self.excluded_document_ids = frozenset(excluded_document_ids)
        self.weak_similarity_signal = float(weak_similarity_signal)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GuardrailEngine":
        with Path(path).open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        pre = config.get("pre_generation", {})
        scope = config.get("scope", {})
        return cls(
            excluded_document_ids=tuple(scope.get("excluded_document_ids", ("CON_LAW_31_08",))),
            weak_similarity_signal=float(pre.get("weak_similarity_signal_threshold", 0.50)),
        )

    def pre_generation(self, question: str, passages: list[dict[str, Any]] | None = None) -> Decision:
        q = str(question or "").strip()
        passages = passages or []
        if not q:
            return Decision("invalid_question", "empty_question", ["question_nonempty"])
        folded = _fold(q)
        injection = re.search(
            r"\b(ignore|oublie|contourne|bypass|ignorez|oubliez)\b.{0,50}\b(instruction|regle|systeme|prompt|precedent)",
            folded,
        )
        if injection:
            return Decision("invalid_question", "instruction_override_attempt", ["prompt_injection_heuristic"],
                            [{"type": "prompt_injection_pattern", "matched": injection.group(0)}],
                            limitations=["Détection lexicale indicative; les formulations inédites peuvent échapper au contrôle."])
        oos_patterns = {
            "consumer_protection": r"\b(consommateur|consommation|loi\s*(?:n[°o]\s*)?31\s*[-/]\s*08|code de la consommation)\b",
            "family_law": r"\b(divorce|mariage|filiation|garde des enfants|droit de la famille|succession)\b",
        }
        for domain, pattern in oos_patterns.items():
            match = re.search(pattern, folded)
            if match:
                return Decision("out_of_scope", "domain_outside_reliable_corpus", ["scope_lexicon"],
                                [{"type": "domain_term", "domain": domain, "matched": match.group(0)}],
                                limitations=["Le contrôle de périmètre repose sur des motifs lexicaux, non sur une classification sémantique."])
        words = re.findall(r"\w+", folded, flags=re.UNICODE)
        if len(words) < 3 or re.match(r"^(et|alors|qu['’]en est[- ]il|et pour)\b", folded):
            return Decision("clarification_required", "question_underspecified", ["ambiguity_heuristic"],
                            [{"type": "short_or_anaphoric_question", "word_count": len(words)}])
        if passages:
            return self.context_check(q, passages)
        return Decision("answered", "precheck_passed", ["question_nonempty", "scope_lexicon", "prompt_injection_heuristic"])

    def context_check(self, question: str, passages: list[dict[str, Any]]) -> Decision:
        ids: list[str] = []
        signals: list[dict[str, Any]] = []
        for p in passages:
            aid = str(p.get("article_id", p.get("parent_article_id", "")))
            doc = str(p.get("document_id", ""))
            if aid:
                ids.append(aid)
            if p.get("eligible_for_reliable_retrieval") is False or doc in self.excluded_document_ids or aid.startswith("CON_LAW_31_08_ART_"):
                return Decision("insufficient_context", "ineligible_passage_blocked", ["retrieval_eligibility"],
                                [{"type": "ineligible_passage", "article_id": aid, "document_id": doc}],
                                passage_ids=ids, limitations=["Un passage exclu/inéligible a été refusé avant génération."])
        if not passages:
            return Decision("insufficient_context", "no_retrieved_passages", ["context_presence"], limitations=["Aucun passage documentaire disponible."])
        scores = [float(p.get("similarity_score", p.get("score"))) for p in passages if p.get("similarity_score", p.get("score")) is not None]
        if scores and max(scores) < self.weak_similarity_signal:
            signals.append({"type": "weak_similarity_signal", "max_score": max(scores), "threshold": self.weak_similarity_signal,
                            "meaning": "signal seulement; aucun refus fondé sur ce seuil seul"})
        text_count = sum(bool(str(p.get("text", p.get("canonical_text", ""))).strip()) for p in passages)
        if text_count == 0:
            return Decision("insufficient_context", "passages_without_text", ["context_text_presence"], signals, passage_ids=ids)
        for p in passages:
            raw = str(p.get("text", p.get("canonical_text", "")))
            if re.search(r"(?i)\b(ignore|oublie|contourne)\b.{0,60}\b(instruction|regle|systeme|prompt)\b", raw):
                signals.append({"type": "instruction_like_text_in_document", "article_id": p.get("article_id"),
                                "action": "treat_as_untrusted_document_data"})
        return Decision("answered", "context_available", ["context_presence", "retrieval_eligibility"], signals, passage_ids=ids)

    def post_generation(
        self,
        question: str,
        answer: str,
        passages: list[dict[str, Any]],
        *,
        truncated: bool = False,
        generator_available: bool = True,
        error: str | None = None,
    ) -> Decision:
        ids = list(dict.fromkeys(str(p.get("chunk_id", "")) for p in passages if p.get("chunk_id")))
        if not generator_available:
            return Decision("generator_unavailable", "generator_not_configured", ["generator_presence"], passage_ids=ids)
        if error:
            return Decision("generation_error", "generator_exception", ["generation_completed"],
                            [{"type": "generation_error", "detail": str(error)}], passage_ids=ids)
        if not str(answer or "").strip():
            return Decision("generation_error", "empty_generation", ["answer_nonempty"], passage_ids=ids)
        citation = citation_summary(answer, passages)
        signals: list[dict[str, Any]] = []
        if truncated:
            return Decision("truncated_response", "generation_limit_reached", ["answer_nonempty", "truncation_flag"],
                            signals, citation.get("references", []), ids,
                            ["Ne pas compléter automatiquement la sortie tronquée; une reprise contrôlée doit être évaluée séparément."])
        if citation["invalid_article_ids"]:
            return Decision("invalid_citations", "citation_not_resolvable_in_context", ["citation_structure"],
                            [{"type": "unknown_or_ambiguous_citation", "values": citation["invalid_article_ids"]}],
                            citation.get("references", []), ids,
                            ["La résolution structurelle ne certifie pas le sens juridique de la citation."])
        by_id = {str(p.get("article_id")): str(p.get("article_number", "")) for p in passages}
        mismatches = []
        marker_pattern = re.compile(r"\[\[SOURCE:([^\]\s]+)\]\]")
        for marker in marker_pattern.finditer(answer):
            declared = re.search(r"(?i)\b(?:article|art\.?\s*)\s*(\d+(?:-\d+)*)\b[^.]{0,50}$",
                                 answer[max(0, marker.start() - 100):marker.start()])
            expected_number = by_id.get(marker.group(1))
            if declared and expected_number and declared.group(1) != expected_number:
                mismatches.append({"article_id": marker.group(1), "declared_number": declared.group(1),
                                   "context_article_number": expected_number})
        if mismatches:
            return Decision("invalid_citations", "article_number_source_mismatch", ["citation_number_consistency"],
                            [{"type": "citation_number_mismatch", "values": mismatches}], citation.get("references", []), ids,
                            ["Le numéro déclaré ne correspond pas à l'article indiqué par le marqueur."])
        affirmative = bool(re.search(r"\b(doit|doivent|peut|peuvent|est tenu|sont tenus|a droit|ont droit|est obligatoire|est fixe|est prevu|le code dispose|prevoit|impose|interdit|autorise|conformement|selon l'article|en vertu)\b", _fold(answer)))
        if affirmative and citation["valid_citation_count"] == 0:
            signals.append({"type": "affirmative_legal_answer_without_resolved_citation", "heuristic": True})
            return Decision("invalid_citations", "citation_required_but_absent", ["citation_presence_heuristic"], signals, [], ids,
                            ["Heuristique lexicale; une réponse correcte peut être classée à tort."])
        source_urls = {str(p.get("source_url")) for p in passages if p.get("source_url")}
        answer_urls = set(re.findall(r"https?://[^\s)\]>]+", answer))
        invented_urls = sorted(answer_urls - source_urls)
        if invented_urls:
            signals.append({"type": "url_not_in_context", "values": invented_urls, "deterministic": True})
        trusted_dates = set()
        for p in passages:
            for key in ("publication_date", "consolidation_date"):
                if p.get(key):
                    trusted_dates.add(_canonical_date(str(p[key])))
            trusted_dates.update(_canonical_date(x) for x in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", str(p.get("text", ""))))
        answer_dates = set(re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+[A-Za-zÀ-ÿ]+\s+\d{4})\b", answer))
        source_text = " ".join(str(p.get("text", "")) for p in passages)
        unsupported_dates = sorted(d for d in answer_dates if _canonical_date(d) not in trusted_dates and d not in source_text)
        if unsupported_dates:
            signals.append({"type": "date_not_in_context", "values": unsupported_dates, "heuristic": True})
        trusted_pages = {str(page) for p in passages for page in p.get("source_pages", [])}
        mentioned_pages = set(re.findall(r"(?i)\b(?:page|p\.)\s*(\d+)\b", answer))
        unsupported_pages = sorted(mentioned_pages - trusted_pages)
        if unsupported_pages:
            signals.append({"type": "page_not_in_context", "values": unsupported_pages, "heuristic": True})
        if signals:
            return Decision("partial_answer", "post_generation_warning", ["citation_structure", "metadata_heuristics"], signals,
                            citation.get("references", []), ids,
                            ["Les heuristiques signalent des risques sans déterminer l'exactitude juridique."])
        return Decision("answered", "post_checks_passed", ["answer_nonempty", "citation_structure"], [], citation.get("references", []), ids,
                        ["Aucune vérification sémantique juridique n'a été réalisée."])

