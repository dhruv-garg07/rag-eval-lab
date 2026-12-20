"""A small, dependency-free (numpy only) Okapi BM25 index with an inverted list."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from .text import tokenize


class BM25Index:
    """Okapi BM25 (Robertson/Lucene idf variant) over pre-tokenised documents.

    Scoring walks only the postings of the query terms, so a query costs
    O(sum of posting lengths) instead of O(corpus size x query length).
    """

    def __init__(self, k1: float = 0.9, b: float = 0.4) -> None:
        # k1=0.9, b=0.4 are the Anserini/Pyserini defaults used for BEIR BM25 baselines.
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._doc_len = np.zeros(0, dtype=np.float32)
        self._avgdl = 0.0

    def __len__(self) -> int:
        return len(self.doc_ids)

    def fit(self, doc_ids: Sequence[str], texts: Sequence[str]) -> BM25Index:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have equal length")
        self.doc_ids = list(doc_ids)
        lists: dict[str, tuple[list[int], list[int]]] = {}
        lengths = np.zeros(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                idx, tfs = lists.setdefault(term, ([], []))
                idx.append(i)
                tfs.append(tf)
        self._postings = {
            t: (np.asarray(idx, dtype=np.int32), np.asarray(tfs, dtype=np.float32))
            for t, (idx, tfs) in lists.items()
        }
        self._doc_len = lengths
        self._avgdl = float(lengths.mean()) if len(lengths) else 0.0
        return self

    def idf(self, term: str) -> float:
        n = len(self.doc_ids)
        df = len(self._postings[term][0]) if term in self._postings else 0
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        """Dense score vector over all documents (zeros for non-matching docs)."""
        out = np.zeros(len(self.doc_ids), dtype=np.float32)
        if not self.doc_ids:
            return out
        norm = self.k1 * (1.0 - self.b + self.b * self._doc_len / max(self._avgdl, 1e-9))
        for term, qtf in Counter(tokenize(query)).items():
            post = self._postings.get(term)
            if post is None:
                continue
            idx, tf = post
            out[idx] += qtf * self.idf(term) * tf * (self.k1 + 1.0) / (tf + norm[idx])
        return out

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        s = self.scores(query)
        return [(self.doc_ids[i], float(s[i])) for i in top_k_indices(s, k) if s[i] > 0]


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest scores, sorted descending (stable for ties)."""
    if k <= 0 or scores.size == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(k, scores.size)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part], kind="stable")]
