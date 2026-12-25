"""Deterministic source-ID resolution for the opt-in Phase 6G.2 path.

Resolution checks structure and provenance only. It does not assess whether a
source semantically supports a claim. Numeric citation repair is allowed only
when an explicit article-number reference maps to exactly one context source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

SOURCE_MARKER = re.compile(r"\[\[SOURCE:([^\]\s]+)\]\]")
ARTICLE_NUMBER = re.compile(
    r"\b(?:article|art\.?)[ \t]*(?:n[°o][ \t]*)?(\d+(?:-\d+)*(?:[ \t]*(?:bis|ter|quater))?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CitationV2Audit:
    status: str
    raw_answer: str
    resolved_answer: str
    references: list[dict[str, Any]] = field(default_factory=list)
    unknown_source_ids: list[str] = field(default_factory=list)
    ambiguous_article_numbers: list[str] = field(default_factory=list)
    number_mismatches: list[dict[str, str]] = field(default_factory=list)
    deterministic_repairs: list[dict[str, str]] = field(default_factory=list)
    semantic_support_assessed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "raw_answer": self.raw_answer,
            "resolved_answer": self.resolved_answer, "references": self.references,
            "unknown_source_ids": self.unknown_source_ids,
            "ambiguous_article_numbers": self.ambiguous_article_numbers,
            "number_mismatches": self.number_mismatches,
            "deterministic_repairs": self.deterministic_repairs,
            "semantic_support_assessed": self.semantic_support_assessed,
        }


def resolve_source_citations(answer: str, passages: list[dict[str, Any]], *, allow_deterministic_repair: bool = False) -> CitationV2Audit:
    raw = str(answer or "")
    by_source: dict[str, dict[str, Any]] = {}
    number_sources: dict[str, dict[str, dict[str, Any]]] = {}
    metadata: dict[str, tuple[str, str, str, str]] = {}
    for p in passages:
        aid = str(p.get("article_id", "")).strip()
        if not aid:
            continue
        sid = str(p.get("source_id") or f"SRC:{aid}")
        if sid != f"SRC:{aid}":
            raise ValueError(f"Non-canonical source_id for article {aid}: {sid}")
        chunk_id = str(p.get("chunk_id", ""))
        passage_id = str(p.get("passage_id") or f"PASS:{chunk_id}")
        if chunk_id and passage_id != f"PASS:{chunk_id}":
            raise ValueError(f"Non-canonical passage_id for chunk {chunk_id}: {passage_id}")
        entry = {
            "source_id": sid, "article_id": aid, "article_number": str(p.get("article_number", "")),
            "document_id": p.get("document_id"), "document_title": p.get("document_title"),
            "chunk_id": chunk_id, "passage_id": passage_id,
            "chunk_ids": [chunk_id] if chunk_id else [], "passage_ids": [passage_id] if chunk_id else [],
            "source_pages": list(p.get("source_pages", []) or []), "source_url": p.get("source_url"),
            "dataset_version": p.get("dataset_version"),
        }
        fingerprint = (str(entry["article_number"]), str(entry["document_id"]), str(entry["source_url"]), str(entry["dataset_version"]))
        if sid in by_source and metadata[sid] != fingerprint:
            raise ValueError(f"Conflicting provenance for source identifier {sid}")
        if sid in by_source:
            existing = by_source[sid]
            for key in ("chunk_ids", "passage_ids", "source_pages"):
                existing[key] = list(dict.fromkeys(existing[key] + entry[key]))
        else:
            by_source[sid] = entry
        metadata[sid] = fingerprint
        number = str(entry["article_number"]).strip().casefold()
        if number:
            number_sources.setdefault(number, {})[sid] = by_source[sid]
    # Support canonical source IDs and legacy raw article_ids, but resolve both
    # to the same trusted metadata record.
    alias = dict(by_source)
    for sid, entry in by_source.items():
        alias[entry["article_id"]] = entry

    unknown: list[str] = []
    references: list[dict[str, Any]] = []
    marker_spans: list[tuple[int, int, str, dict[str, Any]]] = []
    for match in SOURCE_MARKER.finditer(raw):
        supplied = match.group(1)
        entry = alias.get(supplied)
        if entry is None:
            unknown.append(supplied)
        else:
            marker_spans.append((match.start(), match.end(), supplied, entry))
            if entry not in references:
                references.append(entry)

    mismatches: list[dict[str, str]] = []
    for start, _, supplied, entry in marker_spans:
        prefix = raw[max(0, start - 120):start]
        refs = list(ARTICLE_NUMBER.finditer(prefix))
        if refs:
            declared = refs[-1].group(1).strip().casefold()
            actual = str(entry.get("article_number", "")).strip().casefold()
            if actual and declared != actual:
                mismatches.append({"source_id": str(entry["source_id"]), "supplied_id": supplied,
                                   "declared_article_number": declared, "source_article_number": actual})

    numeric_matches: list[tuple[re.Match[str], dict[str, Any]]] = []
    ambiguous: list[str] = []
    unknown_numbers: list[str] = []
    # The article-reference pattern cannot match canonical source IDs. Work on
    # original text so offsets for an approved repair are exact.
    marker_clean = raw
    for match in ARTICLE_NUMBER.finditer(marker_clean):
        number = match.group(1).strip().casefold()
        matches = list(number_sources.get(number, {}).values())
        if len(matches) == 1:
            numeric_matches.append((match, matches[0]))
            if matches[0] not in references:
                references.append(matches[0])
        elif len(matches) > 1:
            ambiguous.append(match.group(1))
        else:
            unknown_numbers.append(match.group(1))

    repaired = raw
    repairs: list[dict[str, str]] = []
    if allow_deterministic_repair and not mismatches:
        additions: list[tuple[int, str, str, str]] = []
        already_marked_source_ids = {entry["source_id"] for _, _, _, entry in marker_spans}
        for match, entry in numeric_matches:
            sid = str(entry["source_id"])
            # A number alone is not a certain repair: it could refer to an
            # article in another code. Require the same local phrase to name
            # the trusted document title or ID as well as a unique number.
            window = marker_clean[max(0, match.start() - 100):min(len(marker_clean), match.end() + 80)].casefold()
            labels = [str(entry.get("document_title") or "").strip().casefold(),
                      str(entry.get("document_id") or "").strip().casefold()]
            document_named = any(label and label in window for label in labels)
            if sid not in already_marked_source_ids and document_named:
                additions.append((match.end(), sid, match.group(1), entry["article_id"]))
        for pos, sid, number, aid in reversed(additions):
            marker = f" [[SOURCE:{sid}]]"
            repaired = repaired[:pos] + marker + repaired[pos:]
            repairs.append({"article_number": number, "article_id": aid, "source_id": sid,
                            "rule": "unique_article_number_and_named_document_in_supplied_context"})
        repairs.reverse()
        if repairs:
            for item in repairs:
                entry = by_source[item["source_id"]]
                if entry not in references:
                    references.append(entry)

    if mismatches:
        status = "contradictory_reference"
    elif unknown or unknown_numbers:
        status = "unknown_reference"
    elif ambiguous:
        status = "ambiguous_reference"
    elif references or repairs:
        status = "structurally_resolved"
    else:
        status = "no_citation"
    return CitationV2Audit(status, raw, repaired, references, list(dict.fromkeys(unknown + [f"article_number:{n}" for n in unknown_numbers])),
                          list(dict.fromkeys(ambiguous)), mismatches, repairs)
