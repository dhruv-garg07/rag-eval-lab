"""Retrieval pipelines. Every pipeline exposes the same two-method interface:

    pipeline.index(corpus)          # build whatever index it needs
    pipeline.search(query, k)       # -> ranked list of doc ids (best first)

Heavy components (embedding matrix, BM25 index, models) are shared through a
:class:`Components` cache so that e.g. ``hybrid`` re-uses exactly the same
dense index as ``naive``. That makes the comparison a clean ablation: each step
up the ladder changes one thing.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .bm25 import BM25Index, top_k_indices
from .data import Document
from .text import fixed_size_chunks

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import CrossEncoder, SentenceTransformer

log = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TUNED_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass
class Config:
    embed_model: str = DEFAULT_EMBED_MODEL
    rerank_model: str = DEFAULT_RERANK_MODEL
    chunk_words: int = 100  # naive fixed-size chunks, no overlap
    candidate_depth: int = 100  # how deep each first-stage retriever goes before fusion
    rerank_depth: int = 50  # hybrid top-N handed to the cross-encoder
    rrf_k: int = 60  # standard RRF constant (Cormack et al., 2009)
    device: str = "cpu"
    batch_size: int = 128
    # "tuned-dense": a retrieval-trained embedder of the same size class, used the way
    # its authors recommend (query instruction, whole-passage context up to 512 tokens).
    tuned_embed_model: str = DEFAULT_TUNED_EMBED_MODEL
    tuned_chunk_words: int = 350  # ~94% of FiQA docs fit in one chunk (median doc = 90 words)
    tuned_query_prefix: str = "Represent this sentence for searching relevant passages: "


# --------------------------------------------------------------------------- components


class DenseChunkIndex:
    """Fixed-size chunks -> bi-encoder embeddings -> cosine top-k, max-pooled to docs."""

    def __init__(
        self, model: SentenceTransformer, chunk_words: int, batch_size: int, query_prefix: str = ""
    ) -> None:
        self.model = model
        self.chunk_words = chunk_words
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.doc_ids: list[str] = []
        self._starts = np.zeros(0, dtype=np.int64)
        self._emb = np.zeros((0, 0), dtype=np.float32)
        self.num_chunks = 0

    def fit(self, corpus: Mapping[str, Document]) -> DenseChunkIndex:
        texts: list[str] = []
        starts: list[int] = []
        self.doc_ids = []
        for doc_id, doc in corpus.items():
            starts.append(len(texts))
            self.doc_ids.append(doc_id)
            texts.extend(c.text for c in fixed_size_chunks(doc_id, doc.full_text, self.chunk_words))
        self._starts = np.asarray(starts, dtype=np.int64)
        self.num_chunks = len(texts)
        log.info("Embedding %d chunks from %d docs", len(texts), len(self.doc_ids))
        self._emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
        return self

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        chunk_scores = self._emb @ q.astype(np.float32)
        doc_scores = np.maximum.reduceat(chunk_scores, self._starts)  # best chunk per doc
        return [(self.doc_ids[i], float(doc_scores[i])) for i in top_k_indices(doc_scores, k)]


@dataclass
class Components:
    """Lazily-built shared components, with build timings for the report."""

    cfg: Config
    corpus: Mapping[str, Document]
    build_seconds: dict[str, float] = field(default_factory=dict)
    _cache: dict[str, Any] = field(default_factory=dict)

    def _get(self, key: str, build: Callable[[], Any]) -> Any:
        if key not in self._cache:
            t0 = time.perf_counter()
            self._cache[key] = build()
            self.build_seconds[key] = time.perf_counter() - t0
        return self._cache[key]

    def bm25(self) -> BM25Index:
        ids = list(self.corpus)
        return self._get("bm25", lambda: BM25Index().fit(ids, [self.corpus[i].full_text for i in ids]))

    def dense(self) -> DenseChunkIndex:
        def build() -> DenseChunkIndex:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.cfg.embed_model, device=self.cfg.device)
            return DenseChunkIndex(model, self.cfg.chunk_words, self.cfg.batch_size).fit(self.corpus)

        return self._get("dense", build)

    def dense_tuned(self) -> DenseChunkIndex:
        def build() -> DenseChunkIndex:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.cfg.tuned_embed_model, device=self.cfg.device)
            model.max_seq_length = 512
            return DenseChunkIndex(
                model, self.cfg.tuned_chunk_words, self.cfg.batch_size, self.cfg.tuned_query_prefix
            ).fit(self.corpus)

        return self._get("dense_tuned", build)

    def reranker(self) -> CrossEncoder:
        def build() -> CrossEncoder:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(self.cfg.rerank_model, device=self.cfg.device, max_length=512)

        return self._get("reranker", build)


# --------------------------------------------------------------------------- pipelines


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists: score(d) = sum over lists of 1 / (k + rank_d), rank starting at 1."""
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Pipeline(ABC):
    name: str = "base"
    description: str = ""

    def __init__(self, components: Components) -> None:
        self.c = components

    @abstractmethod
    def index(self) -> None:
        """Build (or fetch from cache) every component this pipeline needs."""

    @abstractmethod
    def search(self, query: str, k: int) -> list[str]:
        """Return up to ``k`` doc ids, best first."""

    def components_used(self) -> list[str]:
        return []


class NaiveDense(Pipeline):
    name = "naive"
    description = "Fixed 100-word chunks + all-MiniLM-L6-v2, cosine top-k"

    def index(self) -> None:
        self.c.dense()

    def search(self, query: str, k: int) -> list[str]:
        return [d for d, _ in self.c.dense().search(query, k)]

    def components_used(self) -> list[str]:
        return ["dense"]


class BM25Pipeline(Pipeline):
    name = "bm25"
    description = "Okapi BM25 (k1=0.9, b=0.4) lexical baseline"

    def index(self) -> None:
        self.c.bm25()

    def search(self, query: str, k: int) -> list[str]:
        return [d for d, _ in self.c.bm25().search(query, k)]

    def components_used(self) -> list[str]:
        return ["bm25"]


class Hybrid(Pipeline):
    name = "hybrid"
    description = "BM25 + dense, fused with Reciprocal Rank Fusion (k=60)"

    def index(self) -> None:
        self.c.bm25()
        self.c.dense()

    def search(self, query: str, k: int) -> list[str]:
        depth = max(k, self.c.cfg.candidate_depth)
        lex = [d for d, _ in self.c.bm25().search(query, depth)]
        sem = [d for d, _ in self.c.dense().search(query, depth)]
        return [d for d, _ in reciprocal_rank_fusion([lex, sem], self.c.cfg.rrf_k)[:k]]

    def components_used(self) -> list[str]:
        return ["bm25", "dense"]


class HybridRerank(Hybrid):
    name = "hybrid+rerank"
    description = "Hybrid top-50 re-scored by cross-encoder ms-marco-MiniLM-L-6-v2"

    def index(self) -> None:
        super().index()
        self.c.reranker()

    def search(self, query: str, k: int) -> list[str]:
        depth = self.c.cfg.rerank_depth
        candidates = super().search(query, depth)
        if not candidates:
            return []
        pairs = [(query, self.c.corpus[d].full_text) for d in candidates]
        scores = np.asarray(self.c.reranker().predict(pairs, batch_size=64, show_progress_bar=False))
        order = np.argsort(-scores, kind="stable")
        return [candidates[i] for i in order][:k]

    def components_used(self) -> list[str]:
        return ["bm25", "dense", "reranker"]


class TunedDense(Pipeline):
    name = "tuned-dense"
    description = "bge-small-en-v1.5 (same 33M size class), query instruction, whole-passage chunks"

    def index(self) -> None:
        self.c.dense_tuned()

    def search(self, query: str, k: int) -> list[str]:
        return [d for d, _ in self.c.dense_tuned().search(query, k)]

    def components_used(self) -> list[str]:
        return ["dense_tuned"]


class TunedHybridRerank(Pipeline):
    name = "tuned-hybrid+rerank"
    description = "BM25 + tuned-dense via RRF, top-50 reranked by the cross-encoder"

    def index(self) -> None:
        self.c.bm25()
        self.c.dense_tuned()
        self.c.reranker()

    def search(self, query: str, k: int) -> list[str]:
        cfg = self.c.cfg
        lex = [d for d, _ in self.c.bm25().search(query, cfg.candidate_depth)]
        sem = [d for d, _ in self.c.dense_tuned().search(query, cfg.candidate_depth)]
        candidates = [d for d, _ in reciprocal_rank_fusion([lex, sem], cfg.rrf_k)[: cfg.rerank_depth]]
        if not candidates:
            return []
        pairs = [(query, self.c.corpus[d].full_text) for d in candidates]
        scores = np.asarray(self.c.reranker().predict(pairs, batch_size=64, show_progress_bar=False))
        return [candidates[i] for i in np.argsort(-scores, kind="stable")][:k]

    def components_used(self) -> list[str]:
        return ["bm25", "dense_tuned", "reranker"]


# The four core pipelines from the brief come first; the two "tuned-*" pipelines
# are the follow-up experiment an audit would run once the core ladder is measured.
PIPELINES: dict[str, type[Pipeline]] = {
    p.name: p
    for p in (NaiveDense, BM25Pipeline, Hybrid, HybridRerank, TunedDense, TunedHybridRerank)
}
