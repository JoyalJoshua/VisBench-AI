"""
VisBench AI — Model comparison.

Side-by-side comparison of evaluation runs across models.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from database.db import DatabaseManager
from database.repositories import TaskRepository, RunRepository, ResultRepository


class ModelComparison:
    """Compare AI model performance across evaluation runs."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db
        self._tasks = TaskRepository(db)
        self._runs = RunRepository(db)
        self._results = ResultRepository(db)

    def compare_models(self, run_ids: list[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for rid in run_ids:
            run = self._runs.get_run(rid)
            if not run:
                continue
            results = self._results.get_results_by_run(rid)
            correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
            completed = sum(
                1 for r in results
                if r.evaluation_status in ("completed_correct", "completed_incorrect")
            )
            errors = sum(
                1 for r in results
                if r.evaluation_status in ("api_error", "timeout", "invalid_response")
            )
            latencies = [r.latency_ms for r in results if r.latency_ms and r.latency_ms > 0]
            avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
            accuracy = (correct / completed * 100) if completed else 0.0
            error_rate = (errors / len(results) * 100) if results else 0.0
            rows.append({
                "model_name": run.model_name,
                "provider": run.provider,
                "run_id": rid[:12],
                "tasks_evaluated": len(results),
                "accuracy": round(accuracy, 1),
                "avg_latency_ms": round(avg_lat, 0),
                "error_rate": round(error_rate, 1),
            })
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def compare_by_category(self, run_ids: list[str]) -> pd.DataFrame:
        return self._compare_by(run_ids, "category")

    def compare_by_difficulty(self, run_ids: list[str]) -> pd.DataFrame:
        return self._compare_by(run_ids, "difficulty")

    def get_head_to_head(self, run_id_a: str, run_id_b: str) -> dict[str, Any]:
        results_a = {r.task_id: r for r in self._results.get_results_by_run(run_id_a)}
        results_b = {r.task_id: r for r in self._results.get_results_by_run(run_id_b)}
        common = set(results_a.keys()) & set(results_b.keys())
        if not common:
            return {"agreement_rate": 0, "disagreement_count": 0, "common_tasks": 0}
        agree = 0
        for tid in common:
            if results_a[tid].is_correct == results_b[tid].is_correct:
                agree += 1
        disagree = len(common) - agree
        return {
            "agreement_rate": round(agree / len(common) * 100, 1),
            "disagreement_count": disagree,
            "common_tasks": len(common),
        }

    # ------------------------------------------------------------------
    def _compare_by(self, run_ids: list[str], field: str) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for rid in run_ids:
            run = self._runs.get_run(rid)
            if not run:
                continue
            results = self._results.get_results_by_run(rid)
            groups: dict[str, dict[str, int]] = {}
            for r in results:
                task = self._tasks.get_task(r.task_id)
                if not task:
                    continue
                key = getattr(task, field, "unknown")
                if key not in groups:
                    groups[key] = {"correct": 0, "total": 0}
                if r.evaluation_status in ("completed_correct", "completed_incorrect"):
                    groups[key]["total"] += 1
                    if r.evaluation_status == "completed_correct":
                        groups[key]["correct"] += 1
            for k, d in sorted(groups.items()):
                acc = round(d["correct"] / d["total"] * 100, 1) if d["total"] else 0.0
                rows.append({
                    "model_name": run.model_name,
                    field: k,
                    "accuracy": acc,
                    "total": d["total"],
                })
        return pd.DataFrame(rows) if rows else pd.DataFrame()
