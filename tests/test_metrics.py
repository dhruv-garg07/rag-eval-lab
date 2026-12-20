import math

import pytest

from rag_eval_lab.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k

QRELS = {"d1": 1, "d2": 1, "d9": 0}


def test_ndcg_perfect_ranking_is_one() -> None:
    assert ndcg_at_k(["d1", "d2", "x"], QRELS, 10) == pytest.approx(1.0)


def test_ndcg_hand_computed() -> None:
    # relevant docs at ranks 2 and 4 -> DCG = 1/log2(3) + 1/log2(5); IDCG = 1 + 1/log2(3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at_k(["x", "d1", "y", "d2"], QRELS, 10) == pytest.approx(dcg / idcg)


def test_ndcg_graded_relevance() -> None:
    q = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], q, 10) == pytest.approx(1.0)
    worse = ndcg_at_k(["b", "a"], q, 10)
    assert worse == pytest.approx((1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))


def test_ndcg_cutoff_excludes_late_hits() -> None:
    assert ndcg_at_k(["x"] * 10 + ["d1"], QRELS, 10) == 0.0


def test_zero_relevance_judgement_is_not_relevant() -> None:
    assert recall_at_k(["d9"], QRELS, 10) == 0.0
    assert mrr_at_k(["d9", "d2"], QRELS, 10) == pytest.approx(0.5)


def test_recall() -> None:
    assert recall_at_k(["d1", "x"], QRELS, 10) == pytest.approx(0.5)
    assert recall_at_k(["x", "d1", "d2"], QRELS, 2) == pytest.approx(0.5)
    assert recall_at_k([], QRELS, 10) == 0.0


def test_recall_ignores_duplicates() -> None:
    assert recall_at_k(["d1", "d1"], QRELS, 10) == pytest.approx(0.5)


def test_mrr() -> None:
    assert mrr_at_k(["d1"], QRELS, 10) == 1.0
    assert mrr_at_k(["x", "x", "d2"], QRELS, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"] * 10 + ["d1"], QRELS, 10) == 0.0


@pytest.mark.parametrize("fn", [ndcg_at_k, recall_at_k, mrr_at_k])
def test_invalid_k(fn) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        fn(["d1"], QRELS, 0)


def test_evaluate_macro_average_and_missing_queries() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 0}}  # q3 has no relevant -> skipped
    run = {"q1": ["a"]}  # q2 missing -> counts as 0
    s = evaluate(run, qrels)
    assert s.num_queries == 2
    assert s.ndcg_10 == pytest.approx(0.5)
    assert s.recall_10 == pytest.approx(0.5)
    assert s.recall_50 == pytest.approx(0.5)
    assert s.mrr_10 == pytest.approx(0.5)


def test_evaluate_requires_relevant_docs() -> None:
    with pytest.raises(ValueError):
        evaluate({}, {"q": {"a": 0}})
