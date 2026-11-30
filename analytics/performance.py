"""
VisBench AI — Performance analyzer.

Aggregates evaluation results into summary statistics for single runs
and cross-run overviews.  All numbers come from the database — nothing
is fabricated.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from database.db import DatabaseManager
from database.repositories import TaskRepository, RunRepository, ResultRepository


class PerformanceAnalyzer:
    """Compute performance metrics from stored evaluation results."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db
        self._tasks = TaskRepository(db)
        self._runs = RunRepository(db)
        self._results = ResultRepository(db)

    # ------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------
    def get_overview_stats(self) -> dict[str, Any]:
        total_tasks = self._tasks.count_tasks()
        all_runs = self._runs.get_all_runs()
        total_runs = len(all_runs)

        total_evals = 0
        total_correct = 0
        total_completed = 0
        for run in all_runs:
            for r in self._results.get_results_by_run(run.run_id):
                total_evals += 1
                if r.evaluation_status in ("completed_correct", "completed_incorrect"):
                    total_completed += 1
                if r.evaluation_status == "completed_correct":
                    total_correct += 1

        accuracy = (total_correct / total_completed * 100) if total_completed else 0.0

        return {
            "total_tasks": total_tasks,
            "total_runs": total_runs,
            "total_evaluations": total_evals,
            "overall_accuracy": round(accuracy, 2),
        }

    # ------------------------------------------------------------------
    # Category / difficulty performance
    # ------------------------------------------------------------------
    def get_category_performance(self, run_id: str | None = None) -> pd.DataFrame:
        rows = self._aggregate(run_id, group_field="category")
        if not rows:
            return pd.DataFrame(columns=["category", "total", "correct", "accuracy"])
        return pd.DataFrame(rows)

    def get_difficulty_performance(self, run_id: str | None = None) -> pd.DataFrame:
        rows = self._aggregate(run_id, group_field="difficulty")
        if not rows:
            return pd.DataFrame(columns=["difficulty", "total", "correct", "accuracy"])
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Error analysis
    # ------------------------------------------------------------------
    def get_error_analysis(self, run_id: str | None = None) -> pd.DataFrame:
        results = self._get_results(run_id)
        dist: dict[str, int] = {}
        for r in results:
            if r.evaluation_status == "completed_incorrect":
                cat = r.error_category or "unknown"
                dist[cat] = dist.get(cat, 0) + 1
        if not dist:
            return pd.DataFrame(columns=["error_category", "count", "percentage"])
        total = sum(dist.values())
        rows = [
            {"error_category": k, "count": v, "percentage": round(v / total * 100, 1)}
            for k, v in sorted(dist.items(), key=lambda x: x[1], reverse=True)
        ]
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Latency
    # ------------------------------------------------------------------
    def get_latency_analysis(self, run_id: str | None = None) -> dict[str, float]:
        results = self._get_results(run_id)
        latencies = [r.latency_ms for r in results if r.latency_ms and r.latency_ms > 0]
        if not latencies:
            return {"mean": 0, "median": 0, "p95": 0, "min": 0, "max": 0}
        latencies.sort()
        import statistics
        p95_idx = int(len(latencies) * 0.95)
        return {
            "mean": round(statistics.mean(latencies), 1),
            "median": round(statistics.median(latencies), 1),
            "p95": round(latencies[min(p95_idx, len(latencies) - 1)], 1),
            "min": round(min(latencies), 1),
            "max": round(max(latencies), 1),
        }

    # ------------------------------------------------------------------
    # Recent runs
    # ------------------------------------------------------------------
    def get_recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        runs = self._runs.get_all_runs()
        out: list[dict[str, Any]] = []
        for run in runs[-limit:]:
            results = self._results.get_results_by_run(run.run_id)
            n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
            n_completed = sum(
                1 for r in results
                if r.evaluation_status in ("completed_correct", "completed_incorrect")
            )
            acc = (n_correct / n_completed * 100) if n_completed else 0.0
            out.append({
                "run_id": run.run_id,
                "model_name": run.model_name,
                "provider": run.provider,
                "tasks": len(results),
                "accuracy": round(acc, 1),
                "status": run.status,
                "started_at": run.started_at,
            })
        return out

    # ------------------------------------------------------------------
    # Single-run summary
    # ------------------------------------------------------------------
    def get_run_summary(self, run_id: str) -> dict[str, Any]:
        results = self._results.get_results_by_run(run_id)
        correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
        incorrect = sum(1 for r in results if r.evaluation_status == "completed_incorrect")
        invalid = sum(1 for r in results if r.evaluation_status == "invalid_response")
        errors = sum(1 for r in results if r.evaluation_status in ("api_error", "timeout"))
        completed = correct + incorrect
        accuracy = (correct / completed * 100) if completed else 0.0
        return {
            "total_evaluated": len(results),
            "correct": correct,
            "incorrect": incorrect,
            "invalid": invalid,
            "errors": errors,
            "accuracy": round(accuracy, 2),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_results(self, run_id: str | None):
        if run_id:
            return self._results.get_results_by_run(run_id)
        # All results across all runs
        all_results = []
        for run in self._runs.get_all_runs():
            all_results.extend(self._results.get_results_by_run(run.run_id))
        return all_results

    def _aggregate(self, run_id: str | None, group_field: str) -> list[dict]:
        results = self._get_results(run_id)
        groups: dict[str, dict[str, int]] = {}
        for r in results:
            task = self._tasks.get_task(r.task_id)
            if not task:
                continue
            key = getattr(task, group_field, "unknown")
            if key not in groups:
                groups[key] = {"correct": 0, "total": 0}
            if r.evaluation_status in ("completed_correct", "completed_incorrect"):
                groups[key]["total"] += 1
                if r.evaluation_status == "completed_correct":
                    groups[key]["correct"] += 1
        return [
            {
                group_field: k,
                "total": d["total"],
                "correct": d["correct"],
                "accuracy": round(d["correct"] / d["total"] * 100, 1) if d["total"] else 0.0,
            }
            for k, d in sorted(groups.items())
        ]
