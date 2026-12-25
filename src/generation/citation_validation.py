"""Parser for source markers emitted by legal prompt variants."""
from __future__ import annotations

from typing import Any

from src.generation.legal_prompts import validate_citations


def citation_summary(answer: str, context_passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve canonical source markers to trusted context metadata.

    Structural validity only confirms that an ID was supplied in context. It
    does not verify the legal meaning of the sentence that carries the marker.
    """
    return validate_citations(answer, context_passages)
