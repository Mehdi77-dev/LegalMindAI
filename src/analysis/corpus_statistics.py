"""Statistiques descriptives, textuelles et complétude des métadonnées (Phase 4).

Analyse séparément :
- A. Le dataset complet (2 150 articles)
- B. Le sous-corpus éligible au retrieval fiable (1 944 articles)
- C. Le sous-corpus exclu / révision OCR (206 articles)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

ABROGATION_RE = re.compile(r"\b(?:abrog[ée]e?s?|supprim[ée]e?s?)\b", re.IGNORECASE)


def count_paragraphs(text: str) -> int:
    """Compte les paragraphes séparés par au moins une ligne vide (définition documentée)."""
    if not text or not text.strip():
        return 0
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    return len(blocks)


def compute_article_text_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Enrichit une copie du DataFrame avec les métriques textuelles par article."""
    out = df.copy()
    if out.empty:
        for col in ("line_count", "paragraph_count", "pages_spanned", "avg_word_length"):
            out[col] = pd.Series(dtype="float64" if col == "avg_word_length" else "int64")
        return out

    texts = out["cleaned_article_text"].fillna("")
    out["line_count"] = texts.apply(lambda t: len([ln for ln in t.splitlines() if ln.strip()]))
    out["paragraph_count"] = texts.apply(count_paragraphs)
    out["pages_spanned"] = (out["page_end"] - out["page_start"] + 1).astype(int)

    def _avg_wlen(t: str) -> float:
        words = t.split()
        if not words:
            return 0.0
        return round(sum(len(w) for w in words) / len(words), 3)

    out["avg_word_length"] = texts.apply(_avg_wlen)
    return out


def compute_numeric_distribution(series: pd.Series) -> dict[str, float]:
    """Calcule min, max, moyenne, médiane, écart-type et percentiles P5..P99."""
    if series.empty:
        return {
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "p5": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }

    arr = series.to_numpy(dtype=float)
    q = np.percentile(arr, [5, 25, 50, 75, 90, 95, 99])
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
        "p5": round(float(q[0]), 2),
        "p25": round(float(q[1]), 2),
        "p50": round(float(q[2]), 2),
        "p75": round(float(q[3]), 2),
        "p90": round(float(q[4]), 2),
        "p95": round(float(q[5]), 2),
        "p99": round(float(q[6]), 2),
    }


def compute_descriptive_summary(
    df: pd.DataFrame,
    supplementary_count: int = 0,
) -> dict[str, Any]:
    """Calcule les statistiques descriptives séparées pour complet / éligible / exclu."""
    if df.empty:
        return {
            "total_articles": 0,
            "total_documents": 0,
            "total_domains": 0,
            "eligible_articles": 0,
            "excluded_articles": 0,
            "supplementary_segments": supplementary_count,
        }

    eligible_df = df[df["eligible_for_reliable_retrieval"]]
    excluded_df = df[~df["eligible_for_reliable_retrieval"]]

    def _subset_info(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {
                "article_count": 0,
                "document_count": 0,
                "domain_count": 0,
                "unique_source_pages": 0,
                "multipage_articles": 0,
                "suffix_articles": 0,
                "total_characters": 0,
                "total_words": 0,
                "by_domain": {},
                "by_document": {},
                "by_extraction_method": {},
                "by_verification_status": {},
            }
        unique_pages = {pid for pids in sub["source_page_ids"] for pid in pids}
        suffix_count = int(
            sub["article_number"]
            .astype(str)
            .str.contains(r"\b(?:bis|ter|quater|quinquies|sexies)\b", case=False, regex=True)
            .sum()
        )
        return {
            "article_count": int(len(sub)),
            "document_count": int(sub["document_id"].nunique()),
            "domain_count": int(sub["legal_domain"].nunique()),
            "unique_source_pages": len(unique_pages),
            "multipage_articles": int((sub["segmentation_status"] == "multipage").sum()),
            "suffix_articles": suffix_count,
            "total_characters": int(sub["character_count"].sum()),
            "total_words": int(sub["word_count"].sum()),
            "by_domain": {str(k): int(v) for k, v in sub["legal_domain"].value_counts().items()},
            "by_document": {str(k): int(v) for k, v in sub["document_id"].value_counts().items()},
            "by_extraction_method": {
                str(k): int(v) for k, v in sub["extraction_method"].value_counts().items()
            },
            "by_verification_status": {
                str(k): int(v) for k, v in sub["verification_status"].value_counts().items()
            },
        }

    excl_reasons = Counter(
        reason
        for reasons in excluded_df["retrieval_exclusion_reasons"]
        for reason in (list(reasons) if reasons is not None else [])
    )

    return {
        "full_corpus": _subset_info(df),
        "eligible_corpus": _subset_info(eligible_df),
        "excluded_corpus": _subset_info(excluded_df),
        "supplementary_segments": supplementary_count,
        "exclusion_reason_counts": dict(excl_reasons),
    }


def build_length_statistics_table(df_enriched: pd.DataFrame) -> pd.DataFrame:
    """Produit le tableau long des statistiques de longueur par portée et métrique."""
    metrics = [
        "character_count",
        "word_count",
        "line_count",
        "paragraph_count",
        "pages_spanned",
        "avg_word_length",
    ]
    scopes: list[tuple[str, pd.DataFrame]] = [
        ("corpus_complet", df_enriched),
        ("corpus_eligible", df_enriched[df_enriched["eligible_for_reliable_retrieval"]]),
        ("corpus_exclu_ocr", df_enriched[~df_enriched["eligible_for_reliable_retrieval"]]),
    ]
    for dom, sub in df_enriched.groupby("legal_domain", sort=True):
        scopes.append((f"domaine:{dom}", sub))
    for doc_id, sub in df_enriched.groupby("document_id", sort=True):
        scopes.append((f"document:{doc_id}", sub))

    rows: list[dict[str, Any]] = []
    for scope_name, sub in scopes:
        for metric in metrics:
            stats = compute_numeric_distribution(sub[metric])
            rows.append({"scope": scope_name, "metric": metric, **stats})
    return pd.DataFrame(rows)


def compute_domain_and_document_tables(df_enriched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcule les tableaux agrégés par domaine et par document."""
    def _agg(group_col: str) -> pd.DataFrame:
        rows = []
        for key, sub in df_enriched.groupby(group_col, sort=True):
            unique_pages = {pid for pids in sub["source_page_ids"] for pid in pids}
            rows.append(
                {
                    group_col: key,
                    "document_count": int(sub["document_id"].nunique()),
                    "article_count": int(len(sub)),
                    "eligible_articles": int(sub["eligible_for_reliable_retrieval"].sum()),
                    "excluded_articles": int((~sub["eligible_for_reliable_retrieval"]).sum()),
                    "source_page_count": len(unique_pages),
                    "multipage_articles": int((sub["segmentation_status"] == "multipage").sum()),
                    "total_characters": int(sub["character_count"].sum()),
                    "total_words": int(sub["word_count"].sum()),
                    "mean_chars": round(float(sub["character_count"].mean()), 2),
                    "median_chars": round(float(sub["character_count"].median()), 2),
                }
            )
        return pd.DataFrame(rows)

    return _agg("legal_domain"), _agg("document_id")


def compute_metadata_completeness(df: pd.DataFrame) -> pd.DataFrame:
    """Évalue la complétude et la nature des valeurs manquantes par champ."""
    fields = [
        ("document_id", "obligatoire"),
        ("legal_reference", "obligatoire"),
        ("article_number", "obligatoire"),
        ("article_title", "non_applicable_si_absent_source"),
        ("book", "hierarchie_absente_ou_non_applicable"),
        ("part", "hierarchie_absente_ou_non_applicable"),
        ("title", "hierarchie_absente_ou_non_applicable"),
        ("chapter", "hierarchie_absente_ou_non_applicable"),
        ("section", "hierarchie_absente_ou_non_applicable"),
        ("subsection", "hierarchie_absente_ou_non_applicable"),
        ("source_url", "obligatoire"),
        ("source_sha256", "obligatoire"),
        ("page_start", "obligatoire"),
        ("page_end", "obligatoire"),
        ("publication_date", "inconnue_sur_certains_decrets"),
        ("consolidation_date", "non_applicable_ou_inconnue"),
        ("version_status", "obligatoire"),
        ("verification_status", "obligatoire"),
        ("legal_currency_status", "obligatoire"),
    ]
    total = len(df)
    rows: list[dict[str, Any]] = []
    for field, category in fields:
        if field not in df.columns:
            non_null = 0
        else:
            non_null = int(df[field].notna().sum())
        null_count = total - non_null
        pct = round((non_null / total) * 100.0, 2) if total else 0.0
        rows.append(
            {
                "field": field,
                "total_records": total,
                "non_null_count": non_null,
                "null_count": null_count,
                "completeness_pct": pct,
                "null_interpretation": category,
            }
        )
    return pd.DataFrame(rows)


def identify_atypical_articles(
    df_enriched: pd.DataFrame,
    very_short_chars: int = 50,
    very_long_chars: int = 5000,
) -> dict[str, Any]:
    """Identifie les articles très courts, très longs, multipages longs et abrogations."""
    short_df = df_enriched[df_enriched["character_count"] < very_short_chars].sort_values("character_count")
    long_df = df_enriched[df_enriched["character_count"] > very_long_chars].sort_values("character_count", ascending=False)
    abrog_df = df_enriched[
        df_enriched["cleaned_article_text"].fillna("").apply(lambda t: bool(ABROGATION_RE.search(t)))
        & (df_enriched["character_count"] < 250)
    ]

    cols = ["article_id", "document_id", "legal_domain", "character_count", "word_count", "pages_spanned"]
    return {
        "very_short_count": int(len(short_df)),
        "very_short_samples": short_df[cols].head(10).to_dict(orient="records"),
        "very_long_count": int(len(long_df)),
        "very_long_samples": long_df[cols].head(10).to_dict(orient="records"),
        "short_abrogation_count": int(len(abrog_df)),
        "short_abrogation_samples": abrog_df[cols].head(10).to_dict(orient="records"),
    }
