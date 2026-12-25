"""Tests unitaires pour ``src.analysis.chunking_analysis``."""

from __future__ import annotations

import pandas as pd

from src.analysis.chunking_analysis import analyze_chunking_budgets, estimate_tokens_heuristic


def test_token_estimation_and_budget_analysis() -> None:
    df = pd.DataFrame(
        [
            {"article_id": "A1", "word_count": 100, "character_count": 600},
            {"article_id": "A2", "word_count": 400, "character_count": 2400},
        ]
    )
    df_tok = estimate_tokens_heuristic(df, words_to_tokens_factor=1.45, chars_to_tokens_divisor=4.0)
    assert list(df_tok["est_tokens_word_based"]) == [145.0, 580.0]
    assert list(df_tok["est_tokens_char_based"]) == [150.0, 600.0]

    budgets_df = analyze_chunking_budgets(df_tok, budgets=[256, 512, 1024], scope_label="full_corpus")
    assert len(budgets_df) == 3
    row_512 = budgets_df[budgets_df["budget_tokens"] == 512].iloc[0]
    assert row_512["articles_need_split"] == 1
    assert row_512["pct_need_split"] == 50.0
