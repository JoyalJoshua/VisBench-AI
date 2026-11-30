"""
VisBench AI — Metrics calculator.

Computes accuracy, latency statistics, error distributions, and failure
rates from evaluation results.  Only completed evaluations are used for
the accuracy denominator.
"""

from __future__ import annotations

import statistics
from typing import Any


class MetricsCalculator:
    """Calculate benchmark metrics from result data."""

    @staticmethod
    def calculate_accuracy(results: list[dict[str, Any]]) -> float:
        """correct / (correct + incorrect), excluding invalid/error/timeout."""
        completed = [
            r for r in results
            if r.get("evaluation_status") in ("completed_correct", "completed_incorrect")
        ]
        if not completed:
            return 0.0
        correct = sum(1 for r in completed if r["evaluation_status"] == "completed_correct")
        return round(correct / len(completed) * 100, 2)

    @staticmethod
    def calculate_category_accuracy(results: list[dict[str, Any]]) -> dict[str, float]:
        cats: dict[str, dict[str, int]] = {}
        for r in results:
            cat = r.get("category", "unknown")
            status = r.get("evaluation_status", "")
            if status not in ("completed_correct", "completed_incorrect"):
                continue
            if cat not in cats:
                cats[cat] = {"correct": 0, "total": 0}
            cats[cat]["total"] += 1
            if status == "completed_correct":
                cats[cat]["correct"] += 1
        return {
            cat: round(d["correct"] / d["total"] * 100, 2) if d["total"] > 0 else 0.0
            for cat, d in cats.items()
        }

    @staticmethod
    def calculate_difficulty_accuracy(results: list[dict[str, Any]]) -> dict[str, float]:
        diffs: dict[str, dict[str, int]] = {}
        for r in results:
            diff = r.get("difficulty", "unknown")
            status = r.get("evaluation_status", "")
            if status not in ("completed_correct", "completed_incorrect"):
                continue
            if diff not in diffs:
                diffs[diff] = {"correct": 0, "total": 0}
            diffs[diff]["total"] += 1
            if status == "completed_correct":
                diffs[diff]["correct"] += 1
        return {
            diff: round(d["correct"] / d["total"] * 100, 2) if d["total"] > 0 else 0.0
            for diff, d in diffs.items()
        }

    @staticmethod
    def calculate_error_distribution(results: list[dict[str, Any]]) -> dict[str, int]:
        dist: dict[str, int] = {}
        for r in results:
            cat = r.get("error_category") or r.get("evaluation_status", "unknown")
            dist[cat] = dist.get(cat, 0) + 1
        return dist

    @staticmethod
    def calculate_latency_stats(results: list[dict[str, Any]]) -> dict[str, float]:
        latencies = [
            r["latency_ms"] for r in results
            if r.get("latency_ms") and r["latency_ms"] > 0
        ]
        if not latencies:
            return {"mean": 0, "median": 0, "p95": 0, "min": 0, "max": 0}
        latencies.sort()
        p95_idx = int(len(latencies) * 0.95)
        return {
            "mean": round(statistics.mean(latencies), 1),
            "median": round(statistics.median(latencies), 1),
            "p95": round(latencies[min(p95_idx, len(latencies) - 1)], 1),
            "min": round(min(latencies), 1),
            "max": round(max(latencies), 1),
        }

    @staticmethod
    def calculate_completion_rate(results: list[dict[str, Any]]) -> float:
        if not results:
            return 0.0
        completed = sum(
            1 for r in results
            if r.get("evaluation_status") in ("completed_correct", "completed_incorrect")
        )
        return round(completed / len(results) * 100, 2)

    @staticmethod
    def calculate_failure_rates(results: list[dict[str, Any]]) -> dict[str, float]:
        if not results:
            return {"api_error_rate": 0, "timeout_rate": 0, "invalid_rate": 0}
        total = len(results)
        api_errors = sum(1 for r in results if r.get("evaluation_status") == "api_error")
        timeouts = sum(1 for r in results if r.get("evaluation_status") == "timeout")
        invalids = sum(1 for r in results if r.get("evaluation_status") == "invalid_response")
        return {
            "api_error_rate": round(api_errors / total * 100, 2),
            "timeout_rate": round(timeouts / total * 100, 2),
            "invalid_rate": round(invalids / total * 100, 2),
        }
