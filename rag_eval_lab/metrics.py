"""Information-retrieval metrics (nDCG@k, Recall@k, MRR@k).

Conventions follow trec_eval / BEIR:

* ``qrels`` map ``query_id -> {doc_id: graded_relevance}``; relevance <= 0 is
  treated as non-relevant.
* nDCG uses linear gain (``rel / log2(rank + 1)``), the same as trec_eval's
  ``ndcg_cut`` that BEIR reports. The ideal DCG is computed from *all* judged
  relevant documents for the query, not just the retrieved ones.
* Queries without any relevant document are skipped (they would make
  Recall/nDCG undefined).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

Qrels = Mapping[str, Mapping[str, int]]
Run = Mapping[str, Sequence[str]]  # query_id -> ranked doc ids (best first)


def _relevant(judgements: Mapping[str, int]) -> dict[str, int]:
    return {d: r for d, r in judgements.items() if r > 0}


def ndcg_at_k(ranked: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    """nDCG@k for a single query."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevant(judgements)
    if not rel:
        return 0.0
    dcg = sum(
        rel.get(doc_id, 0) / math.log2(rank + 2)
        for rank, doc_id in enumerate(ranked[:k])
    )
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    """Fraction of relevant documents that appear in the top-k."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevant(judgements)
    if not rel:
        return 0.0
    hits = len(set(ranked[:k]) & rel.keys())
    return hits / len(rel)


def mrr_at_k(ranked: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within the top-k (0 if none)."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevant(judgements)
    for rank, doc_id in enumerate(ranked[:k]):
        if doc_id in rel:
            return 1.0 / (rank + 1)
    return 0.0


@dataclass(frozen=True)
class MetricSummary:
    ndcg_10: float
    recall_10: float
    recall_50: float
    mrr_10: float
    num_queries: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "nDCG@10": self.ndcg_10,
            "Recall@10": self.recall_10,
            "Recall@50": self.recall_50,
            "MRR@10": self.mrr_10,
            "num_queries": self.num_queries,
        }


def evaluate(run: Run, qrels: Qrels) -> MetricSummary:
    """Macro-average all metrics over queries that have at least one relevant doc.

    Queries present in ``qrels`` but missing from ``run`` count as empty
    rankings (score 0), so a retriever cannot look better by skipping queries.
    """
    qids = [q for q, j in qrels.items() if _relevant(j)]
    if not qids:
        raise ValueError("qrels contain no relevant judgements")
    totals = [0.0, 0.0, 0.0, 0.0]
    for qid in qids:
        ranked = run.get(qid, [])
        j = qrels[qid]
        totals[0] += ndcg_at_k(ranked, j, 10)
        totals[1] += recall_at_k(ranked, j, 10)
        totals[2] += recall_at_k(ranked, j, 50)
        totals[3] += mrr_at_k(ranked, j, 10)
    n = len(qids)
    return MetricSummary(*(t / n for t in totals), num_queries=n)
