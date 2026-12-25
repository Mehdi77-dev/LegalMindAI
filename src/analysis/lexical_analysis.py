"""Analyse lexicale adaptée au français juridique (Phase 4).

Effectue une tokenisation légère préservant les accents et les négations,
sans modifier le dataset et sans stemming destructif.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

# Tokenisation légère préservant les lettres accentuées françaises et l'apostrophe
FRENCH_TOKEN_RE = re.compile(r"[a-zàâäéèêëîïôöùûüçœæ]+(?:-[a-zàâäéèêëîïôöùûüçœæ]+)?", re.IGNORECASE)


def tokenize_french_legal(
    text: str,
    stopwords: set[str] | None = None,
    min_length: int = 2,
) -> list[str]:
    """Tokenise un texte français juridique en préservant accents et négations."""
    if not text:
        return []
    sw = stopwords or set()
    tokens: list[str] = []
    for match in FRENCH_TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        if len(tok) < min_length:
            continue
        if tok in sw:
            continue
        tokens.append(tok)
    return tokens


def compute_lexical_stats_for_texts(
    texts: list[str],
    stopwords: set[str] | None = None,
    top_n: int = 20,
) -> dict[str, Any]:
    """Calcule vocabulaire, TTR, unigrammes, bigrammes et trigrammes."""
    unigram_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()
    trigram_counts: Counter[str] = Counter()
    total_tokens = 0

    for text in texts:
        tokens = tokenize_french_legal(text, stopwords=stopwords)
        total_tokens += len(tokens)
        unigram_counts.update(tokens)
        if len(tokens) >= 2:
            bigram_counts.update(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))
        if len(tokens) >= 3:
            trigram_counts.update(
                f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}" for i in range(len(tokens) - 2)
            )

    vocab_size = len(unigram_counts)
    ttr = round(vocab_size / total_tokens, 5) if total_tokens else 0.0
    return {
        "total_tokens": total_tokens,
        "vocabulary_size": vocab_size,
        "type_token_ratio": ttr,
        "ttr_caveat": "Le TTR dépend fortement de la taille du corpus et ne doit pas être comparé directement entre ensembles de tailles très différentes.",
        "top_unigrams": [{"term": t, "count": c} for t, c in unigram_counts.most_common(top_n)],
        "top_bigrams": [{"term": t, "count": c} for t, c in bigram_counts.most_common(top_n)],
        "top_trigrams": [{"term": t, "count": c} for t, c in trigram_counts.most_common(top_n)],
    }


def run_lexical_analysis(
    df: pd.DataFrame,
    stopwords: set[str],
    top_n: int = 20,
) -> dict[str, Any]:
    """Exécute l'analyse lexicale sur le corpus complet, éligible et par domaine."""
    if df.empty:
        return {"full_corpus": compute_lexical_stats_for_texts([], stopwords, top_n)}

    results: dict[str, Any] = {
        "full_corpus": compute_lexical_stats_for_texts(
            df["cleaned_article_text"].fillna("").tolist(), stopwords=stopwords, top_n=top_n
        ),
        "eligible_corpus": compute_lexical_stats_for_texts(
            df[df["eligible_for_reliable_retrieval"]]["cleaned_article_text"].fillna("").tolist(),
            stopwords=stopwords,
            top_n=top_n,
        ),
        "by_domain": {},
    }

    for domain, sub in df.groupby("legal_domain", sort=True):
        results["by_domain"][str(domain)] = compute_lexical_stats_for_texts(
            sub["cleaned_article_text"].fillna("").tolist(), stopwords=stopwords, top_n=top_n
        )

    return results
