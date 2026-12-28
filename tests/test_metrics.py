import pytest

from chemretrieval.retrieval.metrics import (
    aggregate_metrics,
    hit_rate_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)


def test_recall_and_hit_rate():
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d", "z"}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert hit_rate_at_k(ranked, relevant, 2) == 1.0
    assert hit_rate_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, [], 4) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(ranked, relevant, 0)


def test_mrr():
    assert mean_reciprocal_rank(["a", "b"], {"b"}) == pytest.approx(0.5)
    assert mean_reciprocal_rank(["a", "b"], {"c"}) == 0.0


def test_aggregate_metrics_and_empty():
    rows = [{"recall@1": 0.0, "mrr": 0.5}, {"recall@1": 1.0, "mrr": 1.0}]
    agg = aggregate_metrics(rows)
    assert agg["n_queries"] == 2
    assert agg["mrr"] == pytest.approx(0.75)
    assert aggregate_metrics([]) == {"n_queries": 0}
