"""Étude préparatoire indicative au chunking et aux embeddings (Phase 4).

Toutes les mesures de tokens sont des ESTIMATIONS indicatives (non exactes),
sans téléchargement ni chargement de tokenizer de modèle.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def estimate_tokens_heuristic(
    df: pd.DataFrame,
    words_to_tokens_factor: float = 1.45,
    chars_to_tokens_divisor: float = 4.0,
) -> pd.DataFrame:
    """Ajoute des estimations indicatives de tokens sur une copie du DataFrame."""
    out = df.copy()
    if out.empty:
        out["est_tokens_word_based"] = pd.Series(dtype="int64")
        out["est_tokens_char_based"] = pd.Series(dtype="int64")
        return out

    out["est_tokens_word_based"] = (out["word_count"].astype(float) * words_to_tokens_factor).apply(math.ceil)
    out["est_tokens_char_based"] = (out["character_count"].astype(float) / chars_to_tokens_divisor).apply(math.ceil)
    return out


def analyze_chunking_budgets(
    df_tokens: pd.DataFrame,
    budgets: list[int],
    scope_label: str = "full_corpus",
) -> pd.DataFrame:
    """Évalue la couverture et le nombre indicatif de segments pour chaque budget."""
    total = len(df_tokens)
    rows: list[dict[str, Any]] = []
    if total == 0:
        for b in budgets:
            rows.append(
                {
                    "scope": scope_label,
                    "budget_tokens": b,
                    "articles_total": 0,
                    "articles_single_chunk": 0,
                    "pct_single_chunk": 0.0,
                    "articles_need_split": 0,
                    "pct_need_split": 0.0,
                    "indicative_total_chunks": 0,
                }
            )
        return pd.DataFrame(rows)

    est = df_tokens["est_tokens_word_based"]
    for b in budgets:
        single = int((est <= b).sum())
        need_split = total - single
        chunks = int(est.apply(lambda t: max(1, math.ceil(t / b))).sum())
        rows.append(
            {
                "scope": scope_label,
                "budget_tokens": int(b),
                "articles_total": total,
                "articles_single_chunk": single,
                "pct_single_chunk": round((single / total) * 100.0, 2),
                "articles_need_split": need_split,
                "pct_need_split": round((need_split / total) * 100.0, 2),
                "indicative_total_chunks": chunks,
            }
        )
    return pd.DataFrame(rows)
