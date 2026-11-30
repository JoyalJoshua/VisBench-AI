"""
VisBench AI — Scorer.

Assigns scores to individual evaluations and computes batch statistics.
"""

from __future__ import annotations

from typing import Any


class Scorer:
    """Score evaluation results."""

    @staticmethod
    def score_evaluation(check_result: dict[str, Any], latency_ms: float = 0) -> dict[str, Any]:
        """Add a numeric *score* field to *check_result*."""
        result = dict(check_result)
        if check_result.get("is_correct") is True:
            result["score"] = 1.0
        elif check_result.get("is_correct") is False:
            result["score"] = 0.0
        else:
            result["score"] = None
        result["latency_ms"] = latency_ms
        return result

    @staticmethod
    def calculate_batch_score(results: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate a list of scored evaluations."""
        total = len(results)
        correct = sum(1 for r in results if r.get("is_correct") is True)
        incorrect = sum(1 for r in results if r.get("is_correct") is False)
        invalid = total - correct - incorrect

        completed = correct + incorrect
        accuracy = (correct / completed * 100) if completed > 0 else 0.0

        latencies = [r.get("latency_ms", 0) for r in results if r.get("latency_ms")]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        return {
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "invalid": invalid,
            "accuracy": round(accuracy, 2),
            "avg_latency_ms": round(avg_latency, 2),
        }
