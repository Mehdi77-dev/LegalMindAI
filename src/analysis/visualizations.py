"""Module de génération des visualisations pour l'analyse exploratoire (Phase 4).

Toutes les figures sont produites en mode non interactif (backend ``Agg``),
en français, et sauvegardées à 250 DPI par défaut avant fermeture explicite
avec ``plt.close(fig)`` pour maîtriser la consommation mémoire.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DOMAIN_LABELS_FR = {
    "labor_law": "Droit du travail",
    "obligations_contracts": "Obligations & Contrats",
    "consumer_protection": "Protection du consommateur",
}

DOMAIN_COLORS = {
    "labor_law": "#1f77b4",
    "obligations_contracts": "#2ca02c",
    "consumer_protection": "#ff7f0e",
}


def _domain_label(domain: str) -> str:
    return DOMAIN_LABELS_FR.get(str(domain), str(domain))


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_all_figures(
    df_enriched: pd.DataFrame,
    domain_df: pd.DataFrame,
    document_df: pd.DataFrame,
    completeness_df: pd.DataFrame,
    lexical_stats: dict[str, Any],
    chunking_df: pd.DataFrame,
    output_dir: Path,
    dpi: int = 250,
) -> list[str]:
    """Génère les 15 graphiques d'analyse exploratoire dans ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})

    generated: list[str] = []

    # 1. Articles par domaine
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = [_domain_label(d) for d in domain_df["legal_domain"]]
    colors = [DOMAIN_COLORS.get(d, "#4c78a8") for d in domain_df["legal_domain"]]
    bars = ax.bar(labels, domain_df["article_count"], color=colors)
    ax.set_title("Répartition des articles par domaine juridique")
    ax.set_ylabel("Nombre d'articles")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 15, f"{int(h)}", ha="center", va="bottom")
    generated.append(_save_fig(fig, output_dir / "01_articles_by_domain.png", dpi))

    # 2. Articles par document
    doc_to_domain = df_enriched.groupby("document_id")["legal_domain"].first().to_dict()
    doc_sorted = document_df.sort_values("article_count", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = [DOMAIN_COLORS.get(doc_to_domain.get(doc_id, ""), "#4c78a8") for doc_id in doc_sorted["document_id"]]
    bars = ax.barh(doc_sorted["document_id"], doc_sorted["article_count"], color=colors)
    ax.set_title("Nombre d'articles par document juridique")
    ax.set_xlabel("Nombre d'articles")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 10, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center")
    generated.append(_save_fig(fig, output_dir / "02_articles_by_document.png", dpi))

    # 3. Éligibles vs exclus
    eligible_count = int(df_enriched["eligible_for_reliable_retrieval"].sum())
    excluded_count = int(len(df_enriched) - eligible_count)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        ["Éligibles (retrieval fiable)", "Exclus (révision OCR requise)"],
        [eligible_count, excluded_count],
        color=["#2ca02c", "#d62728"],
    )
    ax.set_title("Éligibilité des articles au retrieval fiable")
    ax.set_ylabel("Nombre d'articles")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df_enriched) * 100.0) if len(df_enriched) else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2, h + 20, f"{int(h)} ({pct:.1f}%)", ha="center")
    generated.append(_save_fig(fig, output_dir / "03_eligible_vs_excluded.png", dpi))

    # 4. Méthode d'extraction
    method_counts = df_enriched["extraction_method"].fillna("inconnu").value_counts()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(method_counts.index.astype(str), method_counts.values, color=["#1f77b4", "#ff7f0e", "#7f7f7f"][: len(method_counts)])
    ax.set_title("Répartition des articles par méthode d'extraction")
    ax.set_ylabel("Nombre d'articles")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 20, f"{int(h)}", ha="center")
    generated.append(_save_fig(fig, output_dir / "04_extraction_method_distribution.png", dpi))

    # 5. Histogramme caractères (tronqué P99 pour lisibilité avec annotation max)
    chars = df_enriched["character_count"].astype(float)
    p99_c = float(np.percentile(chars, 99)) if len(chars) else 1000.0
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.hist(chars.clip(upper=p99_c), bins=40, color="#1f77b4", edgecolor="white", alpha=0.85)
    ax.axvline(float(chars.median()), color="#d62728", linestyle="--", label=f"Médiane : {chars.median():.0f} car.")
    ax.axvline(float(chars.mean()), color="#ff7f0e", linestyle=":", linewidth=2, label=f"Moyenne : {chars.mean():.0f} car.")
    ax.set_title(f"Distribution de la longueur des articles en caractères (tronquée à P99={p99_c:.0f})")
    ax.set_xlabel("Nombre de caractères")
    ax.set_ylabel("Fréquence")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "05_char_length_histogram.png", dpi))

    # 6. Histogramme mots (tronqué P99)
    words = df_enriched["word_count"].astype(float)
    p99_w = float(np.percentile(words, 99)) if len(words) else 300.0
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.hist(words.clip(upper=p99_w), bins=40, color="#2ca02c", edgecolor="white", alpha=0.85)
    ax.axvline(float(words.median()), color="#d62728", linestyle="--", label=f"Médiane : {words.median():.0f} mots")
    ax.axvline(float(words.mean()), color="#ff7f0e", linestyle=":", linewidth=2, label=f"Moyenne : {words.mean():.0f} mots")
    ax.set_title(f"Distribution de la longueur des articles en mots (tronquée à P99={p99_w:.0f})")
    ax.set_xlabel("Nombre de mots")
    ax.set_ylabel("Fréquence")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "06_word_length_histogram.png", dpi))

    # 7. Boxplot longueur en mots par domaine
    domains_order = [d for d in ["labor_law", "obligations_contracts", "consumer_protection"] if d in df_enriched["legal_domain"].values]
    data_by_domain = [df_enriched.loc[df_enriched["legal_domain"] == d, "word_count"].values for d in domains_order]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bp = ax.boxplot(data_by_domain, tick_labels=[_domain_label(d) for d in domains_order], patch_artist=True, showfliers=False)
    for patch, d in zip(bp["boxes"], domains_order):
        patch.set_facecolor(DOMAIN_COLORS.get(d, "#4c78a8"))
        patch.set_alpha(0.75)
    ax.set_title("Distribution du nombre de mots par domaine (sans valeurs extrêmes)")
    ax.set_ylabel("Nombre de mots")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "07_word_length_boxplot_by_domain.png", dpi))

    # 8. Articles multipages par domaine
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    mono_counts = [
        int(((df_enriched["legal_domain"] == d) & (df_enriched["pages_spanned"] == 1)).sum())
        for d in domains_order
    ]
    multi_counts = [
        int(((df_enriched["legal_domain"] == d) & (df_enriched["pages_spanned"] > 1)).sum())
        for d in domains_order
    ]
    x = np.arange(len(domains_order))
    ax.bar(x, mono_counts, label="Monopage", color="#4c78a8")
    ax.bar(x, multi_counts, bottom=mono_counts, label="Multipage (>1 page)", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels([_domain_label(d) for d in domains_order])
    ax.set_title("Répartition monopage vs multipage par domaine")
    ax.set_ylabel("Nombre d'articles")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "08_multipage_articles_proportion.png", dpi))

    # 9. Top 20 termes globaux
    top_terms = lexical_stats.get("full_corpus", {}).get("top_unigrams", [])[:20]
    fig, ax = plt.subplots(figsize=(9, 6))
    if top_terms:
        terms = [t["term"] for t in reversed(top_terms)]
        counts = [t["count"] for t in reversed(top_terms)]
        ax.barh(terms, counts, color="#1f77b4")
    ax.set_title("Top 20 des termes juridiques les plus fréquents (corpus global)")
    ax.set_xlabel("Occurrences")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "09_top_terms_global.png", dpi))

    # 10. Top 12 termes par domaine
    by_domain_lex = lexical_stats.get("by_domain", {})
    n_dom = max(1, len(domains_order))
    fig, axes = plt.subplots(1, n_dom, figsize=(5 * n_dom, 5.2), squeeze=False)
    for idx, d in enumerate(domains_order):
        ax_d = axes[0][idx]
        dom_terms = by_domain_lex.get(d, {}).get("top_unigrams", [])[:12]
        if dom_terms:
            t_labels = [t["term"] for t in reversed(dom_terms)]
            t_counts = [t["count"] for t in reversed(dom_terms)]
            ax_d.barh(t_labels, t_counts, color=DOMAIN_COLORS.get(d, "#4c78a8"))
        ax_d.set_title(_domain_label(d))
        ax_d.set_xlabel("Occurrences")
        ax_d.grid(axis="x", linestyle="--", alpha=0.4)
    fig.suptitle("Top 12 des termes par domaine juridique", fontsize=13)
    generated.append(_save_fig(fig, output_dir / "10_top_terms_by_domain.png", dpi))

    # 11. Top 15 bigrammes globaux
    top_bigrams = lexical_stats.get("full_corpus", {}).get("top_bigrams", [])[:15]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if top_bigrams:
        b_terms = [t["term"] for t in reversed(top_bigrams)]
        b_counts = [t["count"] for t in reversed(top_bigrams)]
        ax.barh(b_terms, b_counts, color="#9467bd")
    ax.set_title("Top 15 des bigrammes juridiques les plus fréquents")
    ax.set_xlabel("Occurrences")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "11_top_bigrams_global.png", dpi))

    # 12. Profondeur hiérarchique
    hierarchy_cols = [c for c in ["book", "part", "title", "chapter", "section", "subsection"] if c in df_enriched.columns]
    depth = df_enriched[hierarchy_cols].notna().sum(axis=1) if hierarchy_cols else pd.Series(0, index=df_enriched.index)
    depth_counts = depth.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(depth_counts.index.astype(str), depth_counts.values, color="#17becf")
    ax.set_title("Profondeur hiérarchique renseignée par article")
    ax.set_xlabel("Nombre de niveaux hiérarchiques renseignés")
    ax.set_ylabel("Nombre d'articles")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 15, f"{int(h)}", ha="center")
    generated.append(_save_fig(fig, output_dir / "12_hierarchy_depth_distribution.png", dpi))

    # 13. Complétude des métadonnées (champs principaux)
    comp_sorted = completeness_df.sort_values("completeness_pct", ascending=True).head(25)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    bars = ax.barh(comp_sorted["field"], comp_sorted["completeness_pct"], color="#4c78a8")
    ax.set_title("Complétude des métadonnées (25 champs les moins remplis ou sélectionnés)")
    ax.set_xlabel("Complétude (%)")
    ax.set_xlim(0, 110)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8)
    generated.append(_save_fig(fig, output_dir / "13_metadata_completeness_heatmap.png", dpi))

    # 14. Comparaison OCR vs extraction directe
    direct_words = df_enriched.loc[df_enriched["extraction_method"] != "tesseract_ocr_colab", "word_count"]
    ocr_words = df_enriched.loc[df_enriched["extraction_method"] == "tesseract_ocr_colab", "word_count"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bp = ax.boxplot(
        [direct_words.values, ocr_words.values],
        tick_labels=["Extraction directe\n(PDF textuels)", "Extraction OCR\n(Loi 31-08)"],
        patch_artist=True,
        showfliers=False,
    )
    bp["boxes"][0].set_facecolor("#2ca02c")
    bp["boxes"][1].set_facecolor("#ff7f0e")
    ax.set_title("Longueur en mots : extraction directe vs OCR (sans valeurs extrêmes)")
    ax.set_ylabel("Nombre de mots par article")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "14_ocr_vs_direct_quality.png", dpi))

    # 15. Analyse des budgets de chunking
    full_chunk = chunking_df[chunking_df["scope"] == "full_corpus"].sort_values("budget_tokens")
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    if not full_chunk.empty:
        x_b = full_chunk["budget_tokens"].astype(str)
        ax.plot(x_b, full_chunk["pct_need_split"], marker="o", linewidth=2, color="#d62728", label="À découper (> budget)")
        ax.plot(x_b, full_chunk["pct_single_chunk"], marker="s", linewidth=2, linestyle="--", color="#2ca02c", label="Tenant en 1 chunk (<= budget)")
    ax.set_title("Couverture des articles selon le budget de tokens (estimation mots × 1,45)")
    ax.set_xlabel("Budget maximal (tokens estimés)")
    ax.set_ylabel("Pourcentage d'articles (%)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    generated.append(_save_fig(fig, output_dir / "15_chunking_budget_analysis.png", dpi))

    return generated
