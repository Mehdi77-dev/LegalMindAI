"""Utilitaires de tokenisation contrôlée et de chunking juridique traçable.

Conçus pour fonctionner avec tout tokenizer Hugging Face (``AutoTokenizer``)
ou un tokenizer léger hors-ligne lors des tests unitaires, sans jamais
tronquer silencieusement le texte juridique.
"""

from __future__ import annotations

import re
from typing import Any, Protocol


CHUNKING_VERSION = "1.0.0"

REQUIRED_CHUNK_FIELDS = (
    "chunk_id",
    "parent_article_id",
    "document_id",
    "legal_domain",
    "article_number",
    "chunk_index",
    "chunk_text",
    "token_count",
    "tokenizer_id",
    "source_page_ids",
    "source_fragments",
    "source_sha256",
    "start_offset",
    "end_offset",
    "chunking_strategy",
    "chunking_version",
)


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]: ...


def format_article_header(document_id: str, legal_domain: str, article_number: str) -> str:
    """Construit l'en-tête normalisé de contexte juridique."""
    return f"[{document_id} | {legal_domain} | Art. {article_number}]"


def build_model_input_text(body_text: str, prefix: str = "", header: str = "") -> str:
    """Assemble le préfixe modèle, l'en-tête de métadonnées et le texte source."""
    parts = [p for p in (header.strip(), body_text.strip()) if p]
    combined = "\n".join(parts)
    return f"{prefix}{combined}" if prefix else combined


def count_tokens_exact(
    tokenizer: TokenizerLike,
    text: str,
    max_limit: int | None = None,
) -> tuple[int, bool]:
    """Compte les tokens réels avec ``truncation=False`` (aucune troncature silencieuse)."""
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    except TypeError:
        token_ids = tokenizer.encode(text, add_special_tokens=True)
    count = len(token_ids)
    exceeds = max_limit is not None and count > max_limit
    return count, exceeds


def make_chunk_id(parent_article_id: str, strategy: str, chunk_index: int) -> str:
    """Génère un identifiant déterministe et stable pour un chunk."""
    clean_strategy = re.sub(r"[^a-zA-Z0-9_]+", "_", strategy).strip("_").lower()
    return f"{parent_article_id}__{clean_strategy}__C{chunk_index:03d}"


def _split_atomic_units(text: str) -> list[tuple[int, int, str]]:
    """Découpe le texte en unités atomiques (paragraphes, alinéas, phrases) avec offsets exacts."""
    units: list[tuple[int, int, str]] = []
    # 1. Paragraphes (\n\n) ou retours à la ligne simples suivis d'un alinéa / liste numérotée
    cursor = 0
    for block_match in re.finditer(r"[^\n]+(?:\n(?!\s*(?:\d+[°.)]|[-•]|[a-z]\)))[^\n]+)*", text):
        start, end = block_match.start(), block_match.end()
        block = block_match.group(0)
        if block.strip():
            units.append((start, end, block))
        cursor = end
    if not units and text.strip():
        units.append((0, len(text), text))
    return units


def _split_by_sentences_with_offsets(text: str, base_offset: int) -> list[tuple[int, int, str]]:
    """Sous-découpe un bloc trop long par frontières de phrases en préservant les offsets."""
    spans: list[tuple[int, int, str]] = []
    last = 0
    for m in re.finditer(r"(?<=[.;:!?])\s+(?=[A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ0-9«\"(])", text):
        part = text[last : m.start()]
        if part.strip():
            spans.append((base_offset + last, base_offset + m.start(), part))
        last = m.end()
    tail = text[last:]
    if tail.strip():
        spans.append((base_offset + last, base_offset + len(text), tail))
    return spans or [(base_offset, base_offset + len(text), text)]


def _hard_split_words_with_offsets(
    text: str,
    base_offset: int,
    tokenizer: TokenizerLike,
    max_body_tokens: int,
) -> list[tuple[int, int, str]]:
    """Ultime repli sur frontières de mots si une phrase unique dépasse ``max_body_tokens``."""
    words = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]
    if not words:
        return [(base_offset, base_offset + len(text), text)]

    segments: list[tuple[int, int, str]] = []
    idx = 0
    while idx < len(words):
        end_idx = idx + 1
        while end_idx <= len(words):
            candidate = text[words[idx][0] : words[end_idx - 1][1]]
            tok_count, _ = count_tokens_exact(tokenizer, candidate)
            if tok_count > max_body_tokens and end_idx > idx + 1:
                end_idx -= 1
                break
            if tok_count > max_body_tokens:
                break
            end_idx += 1
        else:
            end_idx = len(words)
        seg_start = words[idx][0]
        seg_end = words[end_idx - 1][1]
        segments.append((base_offset + seg_start, base_offset + seg_end, text[seg_start:seg_end]))
        idx = end_idx
    return segments


def chunk_article_text(
    article_text: str,
    tokenizer: TokenizerLike,
    max_tokens: int,
    overlap_tokens: int = 64,
    strategy: str = "legal_structure_aware",
    prefix: str = "",
    header: str = "",
) -> list[dict[str, Any]]:
    """Découpe un texte d'article selon ``strategy`` sans jamais dépasser ``max_tokens``."""
    if not article_text or not article_text.strip():
        raise ValueError("Impossible de découper un texte d'article vide.")

    overhead_text = build_model_input_text("", prefix=prefix, header=header)
    overhead_tokens, _ = count_tokens_exact(tokenizer, overhead_text)
    max_body_tokens = max(16, max_tokens - overhead_tokens)

    full_input = build_model_input_text(article_text, prefix=prefix, header=header)
    full_tokens, exceeds = count_tokens_exact(tokenizer, full_input, max_limit=max_tokens)

    if not exceeds:
        return [
            {
                "chunk_index": 0,
                "body_text": article_text,
                "chunk_text": full_input,
                "token_count": full_tokens,
                "start_offset": 0,
                "end_offset": len(article_text),
            }
        ]

    if strategy == "whole_article_strict":
        raise ValueError(
            f"L'article dépasse max_tokens={max_tokens} ({full_tokens} tokens) avec stratégie whole_article_strict."
        )

    if strategy == "fixed_token_overlap":
        raw_units = _hard_split_words_with_offsets(article_text, 0, tokenizer, max_body_tokens)
    else:
        # Stratégie respectant paragraphes / alinéas / phrases
        atomic = _split_atomic_units(article_text)
        raw_units = []
        for u_start, u_end, u_txt in atomic:
            u_tok, _ = count_tokens_exact(tokenizer, u_txt)
            if u_tok <= max_body_tokens:
                raw_units.append((u_start, u_end, u_txt))
            else:
                for s_start, s_end, s_txt in _split_by_sentences_with_offsets(u_txt, u_start):
                    s_tok, _ = count_tokens_exact(tokenizer, s_txt)
                    if s_tok <= max_body_tokens:
                        raw_units.append((s_start, s_end, s_txt))
                    else:
                        raw_units.extend(_hard_split_words_with_offsets(s_txt, s_start, tokenizer, max_body_tokens))

    # Regroupement glouton des unités avec chevauchement contrôlé
    chunks: list[dict[str, Any]] = []
    i = 0
    while i < len(raw_units):
        cur_start = raw_units[i][0]
        j = i + 1
        while j <= len(raw_units):
            candidate_body = article_text[cur_start : raw_units[j - 1][1]]
            cand_full = build_model_input_text(candidate_body, prefix=prefix, header=header)
            cand_tok, exceeds_cand = count_tokens_exact(tokenizer, cand_full, max_limit=max_tokens)
            if exceeds_cand and j > i + 1:
                j -= 1
                break
            if exceeds_cand:
                break
            j += 1
        else:
            j = len(raw_units)

        seg_end = raw_units[j - 1][1]
        body = article_text[cur_start:seg_end]
        full_chunk = build_model_input_text(body, prefix=prefix, header=header)
        tok_count, _ = count_tokens_exact(tokenizer, full_chunk, max_limit=max_tokens)

        chunks.append(
            {
                "chunk_index": len(chunks),
                "body_text": body,
                "chunk_text": full_chunk,
                "token_count": tok_count,
                "start_offset": cur_start,
                "end_offset": seg_end,
            }
        )
        if j >= len(raw_units):
            break

        # Calcul du chevauchement en reculant d'au plus overlap_tokens
        if overlap_tokens > 0 and j > i + 1:
            back = j - 1
            while back > i + 1:
                ov_body = article_text[raw_units[back - 1][0] : seg_end]
                ov_tok, _ = count_tokens_exact(tokenizer, ov_body)
                if ov_tok > overlap_tokens:
                    break
                back -= 1
            i = max(i + 1, back)
        else:
            i = j

    return chunks
