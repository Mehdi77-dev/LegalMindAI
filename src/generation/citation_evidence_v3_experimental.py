"""Classify citation identity versus cross-reference mentions (not entailment)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.generation.citation_validation_v2_experimental import ARTICLE_NUMBER

_CROSSREF = re.compile(r"(?i)\b(?:renvoi|renvoie|renvois|prevu|prevoit|mentionne|mention|ci-dessus|ci-apres|conformement aux dispositions de)\b")
_ASSERTIVE = re.compile(r"(?i)\b(?:selon|en vertu de|dispose que|prevoit que|l'article\s+\d+\s+(?:impose|interdit|autorise|permet|exige|dispose))\b")


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text or "").casefold().replace("’", "'"))
    return "".join(ch for ch in value if not unicodedata.combining(ch))


def classify_article_mentions(answer: str, passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    supplied = {str(p.get("article_number", "")).strip().casefold(): p for p in passages if str(p.get("article_number", "")).strip()}
    corpus_text = " ".join(str(p.get("text", p.get("canonical_text", ""))) for p in passages)
    mentions = []
    for match in ARTICLE_NUMBER.finditer(str(answer or "")):
        number = match.group(1).strip().casefold()
        if number in supplied:
            kind = "supplied_article"
            source = supplied[number]
        else:
            source = None
            context_mentions = [m for m in ARTICLE_NUMBER.finditer(corpus_text) if m.group(1).strip().casefold() == number]
            if context_mentions:
                # A reference in another article is not the referenced article's text.
                sample = corpus_text[max(0, context_mentions[0].start()-100):context_mentions[0].end()+100]
                kind = "cross_reference_only" if _CROSSREF.search(_fold(sample)) else "number_echo_in_context"
            else:
                kind = "not_present_in_context"
        answer_text = str(answer or "")
        sentence_start = max(answer_text.rfind(".", 0, match.start()), answer_text.rfind("?", 0, match.start()), answer_text.rfind("!", 0, match.start())) + 1
        sentence_end_candidates = [i for i in (answer_text.find(".", match.end()), answer_text.find("?", match.end()), answer_text.find("!", match.end())) if i >= 0]
        sentence = answer_text[sentence_start:min(sentence_end_candidates)+1 if sentence_end_candidates else len(answer_text)]
        mentions.append({"article_number": match.group(1), "mention_kind": kind,
                         "source_article_id": source.get("article_id") if source else None,
                         "source_document_id": source.get("document_id") if source else None,
                         "asserted_as_authority": bool(_ASSERTIVE.search(_fold(sentence))),
                         "is_proof_of_referenced_article_content": kind == "supplied_article"})
    return mentions
