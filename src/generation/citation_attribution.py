"""Deterministic document-attribution checks for canonical source citations.

This module checks identity/provenance only. It does not establish that a
passage semantically supports a claim.
"""
from __future__ import annotations

import re
from typing import Any

from src.generation.citation_validation_v2_experimental import (
    ARTICLE_NUMBER,
    CitationV2Audit,
    resolve_source_citations,
)


def _alias_targets(config: dict[str, Any]) -> list[tuple[str, str, bool]]:
    result: list[tuple[str, str, bool]] = []
    for document_id, entry in config.get("documents", {}).items():
        eligible = entry.get("retrieval_eligible") is not False
        for alias in entry.get("aliases", []):
            if str(alias).strip():
                result.append((str(alias).strip(), str(document_id), eligible))
    return sorted(result, key=lambda item: len(item[0]), reverse=True)


def audit_document_attribution(
    raw_response: str,
    passages: list[dict[str, Any]],
    alias_config: dict[str, Any],
    *,
    citation_audit: CitationV2Audit | None = None,
) -> dict[str, Any]:
    """Resolve source IDs and compare explicit document names to source metadata.

    No source name or number is rewritten. The full raw response is returned.
    """
    raw = str(raw_response or "")
    audit = citation_audit or resolve_source_citations(raw, passages)
    by_number: dict[str, list[dict[str, Any]]] = {}
    by_source: dict[str, dict[str, Any]] = {}
    for passage in passages:
        article_id = str(passage.get("article_id", "")).strip()
        if not article_id:
            continue
        source_id = str(passage.get("source_id") or f"SRC:{article_id}")
        entry = {
            "source_id": source_id,
            "article_id": article_id,
            "article_number": str(passage.get("article_number", "")).strip(),
            "document_id": str(passage.get("document_id", "")).strip(),
            "document_title": str(passage.get("document_title", "")).strip(),
        }
        by_source[source_id] = entry
        number = entry["article_number"].casefold()
        if number:
            by_number.setdefault(number, []).append(entry)

    aliases = _alias_targets(alias_config)
    observations: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for match in ARTICLE_NUMBER.finditer(raw):
        number = match.group(1).casefold()
        candidates = by_number.get(number, [])
        start = max(raw.rfind(".", 0, match.start()), raw.rfind("?", 0, match.start()), raw.rfind("!", 0, match.start())) + 1
        ends = [index for index in (raw.find(".", match.end()), raw.find("?", match.end()), raw.find("!", match.end())) if index >= 0]
        end = min(ends) + 1 if ends else len(raw)
        sentence = raw[start:end]
        named: list[dict[str, Any]] = []
        for alias, target_id, eligible in aliases:
            if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", sentence, re.IGNORECASE):
                item = {"alias": alias, "document_id": target_id, "retrieval_eligible": eligible}
                if item not in named:
                    named.append(item)
        # A number shared by several documents is resolvable only when the
        # same sentence explicitly names exactly one of those canonical docs.
        named_targets = {item["document_id"] for item in named}
        narrowed = [candidate for candidate in candidates if candidate["document_id"] in named_targets]
        if len(candidates) > 1 and len(named_targets) == 1 and len(narrowed) == 1:
            candidates = narrowed
        if not candidates:
            observation = {
                "article_number": match.group(1), "source_status": "not_resolved",
                "document_attribution_status": "unresolved_article_number",
                "named_documents": named, "resolved_sources": [],
            }
        elif len(candidates) > 1:
            observation = {
                "article_number": match.group(1), "source_status": "known_but_ambiguous",
                "document_attribution_status": "ambiguous_source", "named_documents": named,
                "resolved_sources": candidates,
            }
        else:
            source = candidates[0]
            mismatched = [item for item in named if item["document_id"] != source["document_id"]]
            observation = {
                "article_number": match.group(1), "source_status": "known",
                "article_number_status": "resolved",
                "document_attribution_status": "contradiction" if mismatched else ("explicit_match" if named else "not_explicitly_named"),
                "named_documents": named, "resolved_sources": [source],
            }
            if mismatched:
                conflict = {"article_number": match.group(1), "source": source, "named_documents": mismatched}
                key = (match.start(), source["source_id"])
                if key not in seen:
                    conflicts.append(conflict)
                    seen.add(key)
        observations.append(observation)

    explicit_sources = [
        by_source[item["source_id"]]
        for item in audit.references
        if isinstance(item, dict) and item.get("source_id") in by_source
    ]
    if conflicts:
        overall = "contradictory_document_attribution"
    elif audit.status == "ambiguous_reference" or any(x.get("document_attribution_status") == "ambiguous_source" for x in observations):
        overall = "ambiguous_reference"
    elif audit.status == "unknown_reference" or any(x.get("document_attribution_status") == "unresolved_article_number" for x in observations):
        overall = "unresolved_reference"
    elif explicit_sources or observations:
        overall = "source_known"
    else:
        overall = "no_reference"
    return {
        "status": overall,
        "raw_response": raw,
        "source_status": "known" if explicit_sources else ("not_resolved" if overall != "no_reference" else "not_present"),
        "article_number_resolution": observations,
        "document_attribution_conflicts": conflicts,
        "resolved_sources": explicit_sources,
        "citation_audit_status": audit.status,
        "semantic_support_assessed": False,
        "automatic_document_replacement": False,
    }
