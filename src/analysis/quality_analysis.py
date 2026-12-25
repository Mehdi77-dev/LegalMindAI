"""Analyse de qualité, doublons exacts/quasi-doublons et anomalies (Phase 4)."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

import pandas as pd

OCR_SUSPECT_PATTERNS = [
    re.compile(r"\b(?:Mohammed\s+VD|promuiguée|BULELETIN|Particle|Atticle|sornmes|lemprunteur)\b"),
    re.compile(r"2\{\.000|\(7-4-201\s+1"),
]


def _normalize_light(text: str) -> str:
    """Normalisation légère pour détecter des doublons textuels quasi identiques."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _word_shingles(text: str, k: int = 5) -> set[str]:
    """Construit l'ensemble des k-shingles de mots d'un texte."""
    words = re.findall(r"[a-zàâäéèêëîïôöùûüç0-9]+", text.lower())
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def analyze_duplicates_and_quality(
    df: pd.DataFrame,
    shingle_size: int = 5,
    jaccard_threshold: float = 0.85,
    min_words_for_shingles: int = 15,
    very_short_chars: int = 50,
) -> dict[str, Any]:
    """Détecte doublons exacts, quasi-doublons (shingles/Jaccard) et anomalies."""
    if df.empty:
        return {
            "exact_duplicates": [],
            "normalized_duplicates": [],
            "same_number_same_doc": [],
            "near_duplicates": [],
            "anomalies": [],
        }

    # 1. Doublons exacts par SHA-256 du texte nettoyé
    by_exact: dict[str, list[str]] = defaultdict(list)
    by_norm: dict[str, list[str]] = defaultdict(list)
    by_doc_num: dict[tuple[str, str], list[str]] = defaultdict(list)

    for row in df.itertuples(index=False):
        txt = row.cleaned_article_text or ""
        exact_h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        norm_h = hashlib.sha256(_normalize_light(txt).encode("utf-8")).hexdigest()
        by_exact[exact_h].append(row.article_id)
        by_norm[norm_h].append(row.article_id)
        by_doc_num[(row.document_id, str(row.article_number))].append(row.article_id)

    exact_dups = [{"sha256": h, "article_ids": ids} for h, ids in by_exact.items() if len(ids) > 1]
    norm_dups = [{"sha256": h, "article_ids": ids} for h, ids in by_norm.items() if len(ids) > 1]
    same_num = [
        {"document_id": doc, "article_number": num, "article_ids": ids}
        for (doc, num), ids in by_doc_num.items()
        if len(ids) > 1
    ]

    # 2. Quasi-doublons légers par shingles + index inversé (évite O(N^2) complet)
    shingle_sets: dict[str, set[str]] = {}
    shingle_index: dict[str, list[str]] = defaultdict(list)
    for row in df.itertuples(index=False):
        if int(row.word_count) < min_words_for_shingles:
            continue
        sh = _word_shingles(row.cleaned_article_text or "", k=shingle_size)
        if not sh:
            continue
        shingle_sets[row.article_id] = sh
        # Indexer sur un sous-ensemble déterministe de shingles rares/échantillonnés
        for token in sorted(sh)[::3]:
            shingle_index[token].append(row.article_id)

    candidate_pairs: set[tuple[str, str]] = set()
    for ids in shingle_index.values():
        if 1 < len(ids) <= 25:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = sorted((ids[i], ids[j]))
                    candidate_pairs.add((a, b))

    near_dups: list[dict[str, Any]] = []
    for a, b in sorted(candidate_pairs):
        sa, sb = shingle_sets[a], shingle_sets[b]
        inter = len(sa & sb)
        union = len(sa | sb)
        jacc = round(inter / union, 4) if union else 0.0
        if jacc >= jaccard_threshold:
            near_dups.append({"article_id_a": a, "article_id_b": b, "jaccard": jacc})

    # 3. Anomalies de qualité (Unicode, OCR, textes courts, pages incohérentes)
    anomalies: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        txt = row.cleaned_article_text or ""
        if "\ufffd" in txt:
            anomalies.append(
                {
                    "article_id": row.article_id,
                    "document_id": row.document_id,
                    "anomaly_type": "unicode_replacement_char",
                    "severity": "blocking" if row.eligible_for_reliable_retrieval else "isolated_ocr",
                    "cause": "Caractère de remplacement Unicode U+FFFD détecté.",
                }
            )
        if int(row.page_end) < int(row.page_start):
            anomalies.append(
                {
                    "article_id": row.article_id,
                    "document_id": row.document_id,
                    "anomaly_type": "inconsistent_page_range",
                    "severity": "blocking",
                    "cause": f"page_end ({row.page_end}) < page_start ({row.page_start}).",
                }
            )
        if int(row.character_count) < very_short_chars:
            anomalies.append(
                {
                    "article_id": row.article_id,
                    "document_id": row.document_id,
                    "anomaly_type": "very_short_article",
                    "severity": "informational",
                    "cause": f"Article court ({row.character_count} caractères) — peut être légitime (ex. abrogation).",
                }
            )
        if row.extraction_method == "tesseract_ocr_colab":
            matched_ocr = [p.pattern for p in OCR_SUSPECT_PATTERNS if p.search(txt)]
            if matched_ocr:
                anomalies.append(
                    {
                        "article_id": row.article_id,
                        "document_id": row.document_id,
                        "anomaly_type": "known_ocr_artifact",
                        "severity": "isolated_ocr",
                        "cause": f"Artefact OCR connu détecté (déjà exclu du retrieval fiable) : {matched_ocr[0]}",
                    }
                )

    return {
        "exact_duplicates": exact_dups,
        "normalized_duplicates": norm_dups,
        "same_number_same_doc": same_num,
        "near_duplicates": near_dups,
        "anomalies": anomalies,
    }
