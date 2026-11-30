"""
VisBench AI — Repository layer.

Thin data-access objects that sit between the application logic and SQLite.
All queries use parameterized statements.
"""

from __future__ import annotations

import json
from typing import Any

from .db import DatabaseManager
from .models import Task, AnswerKey, ModelRun, EvaluationResult


# ======================================================================
# Task Repository
# ======================================================================
class TaskRepository:
    """CRUD operations for tasks and answer keys."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    # ---- tasks ----
    def save_task(self, task: Task) -> None:
        conn = self._db.get_connection()
        conn.execute(
            """INSERT OR REPLACE INTO tasks
               (task_id, category, difficulty, question, image_path,
                answer_type, seed, generator_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                task.task_id, task.category, task.difficulty, task.question,
                task.image_path, task.answer_type, task.seed,
                task.generator_version, task.created_at,
            ),
        )
        conn.commit()

    def get_task(self, task_id: str) -> Task | None:
        conn = self._db.get_connection()
        row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        return Task.from_row(row) if row else None

    def get_all_tasks(self) -> list[Task]:
        conn = self._db.get_connection()
        rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC").fetchall()
        return [Task.from_row(r) for r in rows]

    def get_tasks_by_category(self, category: str) -> list[Task]:
        conn = self._db.get_connection()
        rows = conn.execute(
            "SELECT * FROM tasks WHERE category = ? ORDER BY created_at DESC",
            (category,),
        ).fetchall()
        return [Task.from_row(r) for r in rows]

    def get_tasks_by_difficulty(self, difficulty: str) -> list[Task]:
        conn = self._db.get_connection()
        rows = conn.execute(
            "SELECT * FROM tasks WHERE difficulty = ? ORDER BY created_at DESC",
            (difficulty,),
        ).fetchall()
        return [Task.from_row(r) for r in rows]

    def count_tasks(self) -> int:
        conn = self._db.get_connection()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM tasks").fetchone()
        return row["cnt"] if row else 0

    # ---- answer keys ----
    def save_answer_key(self, key: AnswerKey) -> None:
        meta_json = json.dumps(key.source_metadata) if isinstance(key.source_metadata, dict) else key.source_metadata
        conn = self._db.get_connection()
        conn.execute(
            """INSERT OR REPLACE INTO task_answer_keys
               (task_id, ground_truth, source_metadata, validation_status)
               VALUES (?, ?, ?, ?)""",
            (key.task_id, key.ground_truth, meta_json, key.validation_status),
        )
        conn.commit()

    def get_answer_key(self, task_id: str) -> AnswerKey | None:
        conn = self._db.get_connection()
        row = conn.execute(
            "SELECT * FROM task_answer_keys WHERE task_id = ?", (task_id,)
        ).fetchone()
        return AnswerKey.from_row(row) if row else None


# ======================================================================
# Run Repository
# ======================================================================
class RunRepository:
    """CRUD operations for model runs."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_run(self, run: ModelRun) -> None:
        cfg_json = json.dumps(run.config) if isinstance(run.config, dict) else run.config
        conn = self._db.get_connection()
        conn.execute(
            """INSERT INTO model_runs
               (run_id, model_name, provider, dataset_version,
                started_at, completed_at, status, config)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run.run_id, run.model_name, run.provider,
                run.dataset_version, run.started_at, run.completed_at,
                run.status, cfg_json,
            ),
        )
        conn.commit()

    def update_run(self, run: ModelRun) -> None:
        cfg_json = json.dumps(run.config) if isinstance(run.config, dict) else run.config
        conn = self._db.get_connection()
        conn.execute(
            """UPDATE model_runs
               SET model_name = ?, provider = ?, dataset_version = ?,
                   started_at = ?, completed_at = ?, status = ?, config = ?
               WHERE run_id = ?""",
            (
                run.model_name, run.provider, run.dataset_version,
                run.started_at, run.completed_at, run.status, cfg_json,
                run.run_id,
            ),
        )
        conn.commit()

    def get_run(self, run_id: str) -> ModelRun | None:
        conn = self._db.get_connection()
        row = conn.execute("SELECT * FROM model_runs WHERE run_id = ?", (run_id,)).fetchone()
        return ModelRun.from_row(row) if row else None

    def get_all_runs(self) -> list[ModelRun]:
        conn = self._db.get_connection()
        rows = conn.execute("SELECT * FROM model_runs ORDER BY started_at DESC").fetchall()
        return [ModelRun.from_row(r) for r in rows]

    def get_runs_by_model(self, model_name: str) -> list[ModelRun]:
        conn = self._db.get_connection()
        rows = conn.execute(
            "SELECT * FROM model_runs WHERE model_name = ? ORDER BY started_at DESC",
            (model_name,),
        ).fetchall()
        return [ModelRun.from_row(r) for r in rows]


# ======================================================================
# Result Repository
# ======================================================================
class ResultRepository:
    """CRUD operations for evaluation results."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def save_result(self, result: EvaluationResult) -> None:
        conn = self._db.get_connection()
        conn.execute(
            """INSERT OR REPLACE INTO evaluation_results
               (result_id, run_id, task_id, ai_response,
                normalized_response, is_correct, evaluation_status,
                error_category, latency_ms, scored_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.result_id, result.run_id, result.task_id,
                result.ai_response, result.normalized_response,
                int(result.is_correct) if result.is_correct is not None else None,
                result.evaluation_status, result.error_category,
                result.latency_ms, result.scored_at,
            ),
        )
        conn.commit()

    def get_results_by_run(self, run_id: str) -> list[EvaluationResult]:
        conn = self._db.get_connection()
        rows = conn.execute(
            "SELECT * FROM evaluation_results WHERE run_id = ? ORDER BY scored_at",
            (run_id,),
        ).fetchall()
        return [EvaluationResult.from_row(r) for r in rows]

    def get_results_by_task(self, task_id: str) -> list[EvaluationResult]:
        conn = self._db.get_connection()
        rows = conn.execute(
            "SELECT * FROM evaluation_results WHERE task_id = ? ORDER BY scored_at",
            (task_id,),
        ).fetchall()
        return [EvaluationResult.from_row(r) for r in rows]

    def get_accuracy_by_run(self, run_id: str) -> float:
        results = self.get_results_by_run(run_id)
        completed = [r for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect")]
        if not completed:
            return 0.0
        correct = sum(1 for r in completed if r.evaluation_status == "completed_correct")
        return correct / len(completed) * 100

    def get_accuracy_by_category(self, run_id: str) -> dict[str, float]:
        conn = self._db.get_connection()
        rows = conn.execute(
            """SELECT t.category, er.evaluation_status
               FROM evaluation_results er
               JOIN tasks t ON er.task_id = t.task_id
               WHERE er.run_id = ?""",
            (run_id,),
        ).fetchall()
        cats: dict[str, dict[str, int]] = {}
        for row in rows:
            cat = row["category"]
            status = row["evaluation_status"]
            if cat not in cats:
                cats[cat] = {"correct": 0, "total": 0}
            if status in ("completed_correct", "completed_incorrect"):
                cats[cat]["total"] += 1
                if status == "completed_correct":
                    cats[cat]["correct"] += 1
        return {
            cat: (d["correct"] / d["total"] * 100) if d["total"] > 0 else 0.0
            for cat, d in cats.items()
        }

    def get_accuracy_by_difficulty(self, run_id: str) -> dict[str, float]:
        conn = self._db.get_connection()
        rows = conn.execute(
            """SELECT t.difficulty, er.evaluation_status
               FROM evaluation_results er
               JOIN tasks t ON er.task_id = t.task_id
               WHERE er.run_id = ?""",
            (run_id,),
        ).fetchall()
        diffs: dict[str, dict[str, int]] = {}
        for row in rows:
            diff = row["difficulty"]
            status = row["evaluation_status"]
            if diff not in diffs:
                diffs[diff] = {"correct": 0, "total": 0}
            if status in ("completed_correct", "completed_incorrect"):
                diffs[diff]["total"] += 1
                if status == "completed_correct":
                    diffs[diff]["correct"] += 1
        return {
            diff: (d["correct"] / d["total"] * 100) if d["total"] > 0 else 0.0
            for diff, d in diffs.items()
        }

    def count_results(self) -> int:
        conn = self._db.get_connection()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM evaluation_results").fetchone()
        return row["cnt"] if row else 0
