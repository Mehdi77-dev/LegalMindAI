"""Deterministic BM25 and parent-level RRF for LegalMind retrieval."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


TOKEN_RE = re.compile(
    r"\d+(?:[-./]\d+)*|[^\W\d_]+(?:['’][^\W\d_]+)*",
    re.UNICODE,
)
NEGATIONS = {"ne", "n", "pas", "point", "aucun", "aucune", "jamais", "sans", "ni", "interdit", "interdite", "nul", "nulle"}


def tokenize_french_legal(text: str) -> list[str]:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [token for token in TOKEN_RE.findall(normalized) if token]


@dataclass(frozen=True)
class BM25Hit:
    parent_article_id: str
    score: float


class BM25Index:
    def __init__(self, chunks: Iterable[dict], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.k1, self.b = float(k1), float(b)
        self.docs: dict[str, Counter[str]] = {}
        self.parent: dict[str, str] = {}
        for row in chunks:
            cid = str(row["chunk_id"])
            if cid in self.docs:
                raise ValueError(f"Duplicate chunk_id: {cid}")
            self.docs[cid] = Counter(tokenize_french_legal(row["canonical_text"]))
            self.parent[cid] = str(row["parent_article_id"])
        self.lengths = {cid: sum(tf.values()) for cid, tf in self.docs.items()}
        self.avgdl = sum(self.lengths.values()) / max(1, len(self.lengths))
        df = Counter(term for tf in self.docs.values() for term in tf)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, top_k: int = 100) -> list[BM25Hit]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        terms = tokenize_french_legal(query)
        scores: dict[str, float] = defaultdict(float)
        for cid, tf in self.docs.items():
            dl = self.lengths[cid]
            norm = self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-12))
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    scores[self.parent[cid]] += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + norm)
        return [BM25Hit(aid, score) for aid, score in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]]


def rrf_fuse(rankings: Iterable[Iterable[str]], k: int = 60, top_k: int = 100) -> list[BM25Hit]:
    if k < 1 or top_k < 1:
        raise ValueError("k and top_k must be positive")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[str] = set()
        rank = 0
        for article_id in ranking:
            aid = str(article_id)
            if aid in seen:
                continue
            seen.add(aid)
            rank += 1
            scores[aid] += 1.0 / (k + rank)
    return [BM25Hit(aid, score) for aid, score in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]]
