from app.evaluation import retrieval_metrics


def test_retrieval_metrics():
    metrics = retrieval_metrics(["a", "b", "c"], ["b", "c", "d"])
    assert metrics["precision_at_k"] == 2 / 3
    assert metrics["recall_at_k"] == 2 / 3
    assert metrics["mrr"] == 0.5
    assert metrics["hit_rate_at_k"] == 1.0


def test_empty_gold():
    assert retrieval_metrics(["a"], []) == {}
