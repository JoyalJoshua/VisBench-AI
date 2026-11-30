"""
VisBench AI — Test suite for database layer.
"""

import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from database.db import DatabaseManager
from database.models import Task, AnswerKey, ModelRun, EvaluationResult
from database.repositories import TaskRepository, RunRepository, ResultRepository


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "test.db")
        manager = DatabaseManager(db_path=db_path)
        manager.initialize_database()
        yield manager
        manager.close()


class TestDatabaseInit:
    def test_creates_tables(self, db):
        conn = db.get_connection()
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        names = {t["name"] for t in tables}
        assert "tasks" in names
        assert "task_answer_keys" in names
        assert "model_runs" in names
        assert "evaluation_results" in names

    def test_foreign_keys_enabled(self, db):
        conn = db.get_connection()
        result = conn.execute("PRAGMA foreign_keys").fetchone()
        assert result[0] == 1


class TestTaskRepository:
    def test_save_and_get(self, db):
        repo = TaskRepository(db)
        task = Task(task_id="T1", category="bar_chart", difficulty="easy",
                    question="Q?", image_path="img.png", seed=42,
                    generator_version="1.0.0")
        repo.save_task(task)
        result = repo.get_task("T1")
        assert result is not None
        assert result.task_id == "T1"
        assert result.category == "bar_chart"

    def test_count_tasks(self, db):
        repo = TaskRepository(db)
        assert repo.count_tasks() == 0
        repo.save_task(Task(task_id="T1", category="a", difficulty="easy",
                            question="Q", image_path="p", seed=1, generator_version="1"))
        assert repo.count_tasks() == 1

    def test_save_and_get_answer_key(self, db):
        repo = TaskRepository(db)
        repo.save_task(Task(task_id="T1", category="a", difficulty="easy",
                            question="Q", image_path="p", seed=1, generator_version="1"))
        key = AnswerKey(task_id="T1", ground_truth="Furniture",
                        source_metadata={"values": [1, 2, 3]}, validation_status="valid")
        repo.save_answer_key(key)
        result = repo.get_answer_key("T1")
        assert result is not None
        assert result.ground_truth == "Furniture"
        assert result.source_metadata["values"] == [1, 2, 3]

    def test_get_nonexistent_task(self, db):
        repo = TaskRepository(db)
        assert repo.get_task("NOPE") is None

    def test_filter_by_category(self, db):
        repo = TaskRepository(db)
        repo.save_task(Task(task_id="T1", category="bar_chart", difficulty="easy",
                            question="Q", image_path="p", seed=1, generator_version="1"))
        repo.save_task(Task(task_id="T2", category="pie_chart", difficulty="easy",
                            question="Q", image_path="p", seed=2, generator_version="1"))
        bars = repo.get_tasks_by_category("bar_chart")
        assert len(bars) == 1
        assert bars[0].task_id == "T1"


class TestRunRepository:
    def test_create_and_get(self, db):
        repo = RunRepository(db)
        run = ModelRun(run_id="R1", model_name="Mock", provider="mock")
        repo.create_run(run)
        result = repo.get_run("R1")
        assert result is not None
        assert result.model_name == "Mock"

    def test_update_run(self, db):
        repo = RunRepository(db)
        run = ModelRun(run_id="R1", model_name="Mock", provider="mock", status="running")
        repo.create_run(run)
        run.status = "completed"
        repo.update_run(run)
        result = repo.get_run("R1")
        assert result.status == "completed"


class TestResultRepository:
    def test_save_and_get(self, db):
        task_repo = TaskRepository(db)
        run_repo = RunRepository(db)
        result_repo = ResultRepository(db)

        task_repo.save_task(Task(task_id="T1", category="a", difficulty="easy",
                                 question="Q", image_path="p", seed=1, generator_version="1"))
        run_repo.create_run(ModelRun(run_id="R1", model_name="M", provider="mock"))

        result = EvaluationResult(result_id="RES1", run_id="R1", task_id="T1",
                                   ai_response="Furniture", is_correct=True,
                                   evaluation_status="completed_correct", latency_ms=100)
        result_repo.save_result(result)

        results = result_repo.get_results_by_run("R1")
        assert len(results) == 1
        assert results[0].is_correct is True

    def test_accuracy_by_run(self, db):
        task_repo = TaskRepository(db)
        run_repo = RunRepository(db)
        result_repo = ResultRepository(db)

        for i in range(3):
            task_repo.save_task(Task(task_id=f"T{i}", category="a", difficulty="easy",
                                     question="Q", image_path="p", seed=i, generator_version="1"))
        run_repo.create_run(ModelRun(run_id="R1", model_name="M", provider="mock"))

        result_repo.save_result(EvaluationResult(
            result_id="RES0", run_id="R1", task_id="T0",
            evaluation_status="completed_correct", is_correct=True))
        result_repo.save_result(EvaluationResult(
            result_id="RES1", run_id="R1", task_id="T1",
            evaluation_status="completed_incorrect", is_correct=False))
        result_repo.save_result(EvaluationResult(
            result_id="RES2", run_id="R1", task_id="T2",
            evaluation_status="completed_correct", is_correct=True))

        accuracy = result_repo.get_accuracy_by_run("R1")
        assert abs(accuracy - 66.67) < 0.1

    def test_unique_constraint(self, db):
        task_repo = TaskRepository(db)
        run_repo = RunRepository(db)
        result_repo = ResultRepository(db)

        task_repo.save_task(Task(task_id="T1", category="a", difficulty="easy",
                                 question="Q", image_path="p", seed=1, generator_version="1"))
        run_repo.create_run(ModelRun(run_id="R1", model_name="M", provider="mock"))

        result_repo.save_result(EvaluationResult(
            result_id="RES1", run_id="R1", task_id="T1",
            evaluation_status="completed_correct"))
        # Same (run_id, task_id) should replace
        result_repo.save_result(EvaluationResult(
            result_id="RES1", run_id="R1", task_id="T1",
            evaluation_status="completed_incorrect"))
        results = result_repo.get_results_by_run("R1")
        assert len(results) == 1
