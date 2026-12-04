import json
import time
from pathlib import Path
from collections import Counter
from app.pipeline import answer_question


def retrieval_metrics(retrieved_ids: list[str], gold_ids: list[str]) -> dict:
    if not gold_ids:
        return {}
    retrieved = retrieved_ids
    relevant = set(gold_ids)
    hits = [i for i, item in enumerate(retrieved, start=1) if item in relevant]
    true_positive = sum(1 for item in retrieved if item in relevant)
    return {
        "precision_at_k": true_positive / len(retrieved) if retrieved else 0.0,
        "recall_at_k": true_positive / len(relevant),
        "mrr": 1 / hits[0] if hits else 0.0,
        "hit_rate_at_k": 1.0 if hits else 0.0,
    }


def run_evaluation(dataset: Path, mode: str = "crag") -> dict:
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    results, route_pairs = [], []
    for row in rows:
        start = time.perf_counter()
        output = answer_question(row["question"], mode=mode)
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        local_ids = [
            source["metadata"].get("chunk_id")
            for source in output["sources"]
            if source["type"] == "local" and source.get("metadata", {}).get("chunk_id")
        ]
        record = {
            "question": row["question"],
            "predicted_route": output["route"],
            "expected_route": row.get("expected_route"),
            "answer": output["answer"],
            "sources": output["sources"],
            "latency_ms": elapsed,
            "retrieval_metrics": retrieval_metrics(local_ids, row.get("gold_chunk_ids", [])),
        }
        results.append(record)
        if row.get("expected_route"):
            route_pairs.append((row["expected_route"], output["route"]))

    labels = ["Correct", "Ambiguous", "Incorrect"]
    confusion = {actual: {pred: 0 for pred in labels} for actual in labels}
    for actual, predicted in route_pairs:
        if actual in confusion and predicted in confusion[actual]:
            confusion[actual][predicted] += 1
    correct = sum(confusion[label][label] for label in labels)
    total = len(route_pairs)
    summary = {
        "questions": len(results),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 2) if results else 0,
        "routing_accuracy": round(correct / total, 4) if total else None,
        "routing_labelled_examples": total,
        "false_correct_count": sum(
            1 for actual, predicted in route_pairs if actual != "Correct" and predicted == "Correct"
        ),
        "confusion_matrix": confusion if total else None,
    }
    return {"summary": summary, "results": results}
