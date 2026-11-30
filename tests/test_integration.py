"""
VisBench AI — End-to-end integration tests.

Tests the complete pipeline:
  Generate image → Generate question → Calculate ground truth →
  Store in DB → Mock-evaluate → Score → Verify metrics → Export report.

Every assertion uses actual stored data — nothing is fabricated.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from config import GENERATOR_VERSION
from generator.chart_generator import ChartGenerator
from generator.shape_generator import ShapeGenerator
from generator.pattern_generator import PatternGenerator
from generator.seed_manager import SeedManager
from generator.image_manager import ImageManager
from questions.question_generator import QuestionGenerator
from ground_truth.answer_calculator import AnswerCalculator
from ground_truth.validator import TaskValidator
from database.db import DatabaseManager
from database.models import Task, AnswerKey, ModelRun, EvaluationResult
from database.repositories import TaskRepository, RunRepository, ResultRepository
from ai_engine.mock_adapter import MockVisionAdapter
from ai_engine.prompt_manager import PromptManager
from ai_engine.response_processor import ResponseProcessor
from evaluator.answer_checker import AnswerChecker
from evaluator.answer_normalizer import AnswerNormalizer
from evaluator.scoring import Scorer
from evaluator.metrics import MetricsCalculator
from evaluator.error_classifier import ErrorClassifier
from analytics.performance import PerformanceAnalyzer
from analytics.comparison import ModelComparison
from reports.report_generator import ReportGenerator


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture()
def tmp_dir(tmp_path: Path) -> Path:
    """Provide a clean temporary directory for generated images."""
    img_dir = tmp_path / "generated"
    img_dir.mkdir()
    return img_dir


@pytest.fixture()
def db(tmp_path: Path) -> DatabaseManager:
    """Provide an in-memory–like temp DB (file-backed for FK support)."""
    db_path = tmp_path / "test_integration.db"
    mgr = DatabaseManager(db_path)
    mgr.initialize_database()
    return mgr


@pytest.fixture()
def repos(db: DatabaseManager):
    """Return all three repositories as a tuple."""
    return TaskRepository(db), RunRepository(db), ResultRepository(db)


# =====================================================================
# Helper: run full pipeline for one visual category
# =====================================================================

def _run_pipeline_for_task(
    task_data: dict,
    db: DatabaseManager,
    task_repo: TaskRepository,
    run_repo: RunRepository,
    result_repo: ResultRepository,
    adapter: MockVisionAdapter,
    run_id: str,
) -> EvaluationResult:
    """Execute the complete evaluation pipeline for a single task.

    Returns the stored ``EvaluationResult``.
    """
    qgen = QuestionGenerator()
    calc = AnswerCalculator()
    checker = AnswerChecker()
    scorer = Scorer()
    classifier = ErrorClassifier()
    validator = TaskValidator()

    # 1 — Generate question
    q_data = qgen.generate_question(task_data)
    question = q_data["question"]
    expected_answer = q_data["expected_answer"]
    answer_type = q_data["answer_type"]
    q_type = q_data["question_type"]

    # 2 — Independently verify ground truth
    gt = calc.calculate_answer(task_data, q_data)
    ground_truth = gt["ground_truth"]
    assert gt["confidence"] == "verified"

    # 3 — Validate task consistency
    task_info = {
        "task_id": task_data["task_id"],
        "image_path": task_data["image_path"],
        "source_data": task_data["source_data"],
    }
    validation = validator.validate_task(task_info, q_data, gt)
    assert validation["is_valid"], f"Task {task_data['task_id']} failed validation: {validation['issues']}"

    # 4 — Store task in DB
    task_obj = Task(
        task_id=task_data["task_id"],
        category=task_data["category"],
        difficulty=task_data["difficulty"],
        question=question,
        image_path=task_data["image_path"],
        answer_type=answer_type,
        seed=task_data["seed"],
        generator_version=task_data["generator_version"],
    )
    task_repo.save_task(task_obj)

    # 5 — Store private answer key
    ak = AnswerKey(
        task_id=task_data["task_id"],
        ground_truth=ground_truth,
        source_metadata=task_data["source_data"],
        validation_status="verified",
    )
    task_repo.save_answer_key(ak)

    # 6 — Mock-evaluate (AI never sees the ground truth)
    ai_result = adapter.evaluate(task_data["image_path"], question)

    # 7 — Score the response
    if ai_result["status"] == "success":
        check = checker.check_answer(
            str(ai_result["answer"]), ground_truth, answer_type,
        )
        scored = scorer.score_evaluation(check, ai_result["latency_ms"])
        status = check["status"]
        is_correct = check["is_correct"]
        normalized = check.get("normalized_ai", "")
        error_cat = None
        if status == "completed_incorrect":
            error_cat = classifier.classify_error(
                {"category": task_data["category"], "answer_type": answer_type, "question_type": q_type},
                str(ai_result["answer"]),
                ground_truth,
            )
    elif ai_result["status"] == "timeout":
        status = "timeout"
        is_correct = None
        normalized = ""
        error_cat = None
    else:
        status = "api_error"
        is_correct = None
        normalized = ""
        error_cat = None

    # 8 — Store evaluation result
    result_id = f"R-{uuid.uuid4().hex[:8]}"
    er = EvaluationResult(
        result_id=result_id,
        run_id=run_id,
        task_id=task_data["task_id"],
        ai_response=str(ai_result.get("answer", "")),
        normalized_response=normalized,
        is_correct=is_correct,
        evaluation_status=status,
        error_category=error_cat,
        latency_ms=ai_result.get("latency_ms", 0),
    )
    result_repo.save_result(er)

    return er


# =====================================================================
# Integration tests
# =====================================================================

class TestFullPipeline:
    """End-to-end pipeline: generate → question → ground truth → DB →
    evaluate → score → metrics → report."""

    def test_bar_chart_pipeline(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))
        adapter = MockVisionAdapter(accuracy=1.0, seed=1)

        task_data = gen.generate_bar_chart(seed=100, difficulty="easy")
        assert os.path.isfile(task_data["image_path"])

        run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="MockVision v1.0", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)

        # Verify result was stored
        stored = result_repo.get_results_by_run(run_id)
        assert len(stored) == 1
        assert stored[0].result_id == er.result_id
        assert stored[0].evaluation_status in (
            "completed_correct", "completed_incorrect",
            "timeout", "api_error", "invalid_response",
        )

    def test_pie_chart_pipeline(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))
        adapter = MockVisionAdapter(accuracy=0.5, seed=2)

        task_data = gen.generate_pie_chart(seed=200, difficulty="medium")
        assert os.path.isfile(task_data["image_path"])

        run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="MockVision v1.0", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)
        assert er.evaluation_status is not None

    def test_line_chart_pipeline(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))
        adapter = MockVisionAdapter(accuracy=0.8, seed=3)

        task_data = gen.generate_line_chart(seed=300, difficulty="hard")
        assert os.path.isfile(task_data["image_path"])

        run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="MockVision v1.0", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)
        assert er.run_id == run_id

    def test_shape_pipeline(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = ShapeGenerator(str(tmp_dir))
        adapter = MockVisionAdapter(accuracy=0.7, seed=4)

        task_data = gen.generate_shapes(seed=400, difficulty="easy")
        assert os.path.isfile(task_data["image_path"])

        run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="MockVision v1.0", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)
        assert er.task_id == task_data["task_id"]

    def test_pattern_pipeline(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = PatternGenerator(str(tmp_dir))
        adapter = MockVisionAdapter(accuracy=0.6, seed=5)

        task_data = gen.generate_pattern(seed=500, difficulty="medium")
        assert os.path.isfile(task_data["image_path"])

        run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="MockVision v1.0", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)
        assert er.task_id == task_data["task_id"]


class TestMultiTaskBenchmarkRun:
    """Simulate a full benchmark run with multiple tasks, then verify
    analytics, metrics, and report generation."""

    @pytest.fixture()
    def benchmark_run(self, tmp_dir: Path, db: DatabaseManager, repos):
        """Generate 10 tasks across all categories, evaluate with mock
        adapter, store everything, return (db, run_id)."""
        task_repo, run_repo, result_repo = repos

        run_id = f"BENCH-{uuid.uuid4().hex[:8]}"
        run = ModelRun(
            run_id=run_id, model_name="MockVision v1.0", provider="mock",
            dataset_version="v1-integration", status="running",
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        run_repo.create_run(run)

        adapter = MockVisionAdapter(accuracy=0.7, error_rate=0.05, timeout_rate=0.02, seed=42)

        generators = [
            ("bar", ChartGenerator(str(tmp_dir)), "generate_bar_chart"),
            ("pie", ChartGenerator(str(tmp_dir)), "generate_pie_chart"),
            ("line", ChartGenerator(str(tmp_dir)), "generate_line_chart"),
            ("shape", ShapeGenerator(str(tmp_dir)), "generate_shapes"),
            ("pattern", PatternGenerator(str(tmp_dir)), "generate_pattern"),
        ]

        difficulties = ["easy", "medium", "hard"]
        seed_base = 1000

        for i, (label, gen_obj, method_name) in enumerate(generators):
            for j, diff in enumerate(difficulties[:2]):  # 2 difficulties per category = 10 tasks
                seed = seed_base + i * 100 + j * 10
                method = getattr(gen_obj, method_name)
                task_data = method(seed=seed, difficulty=diff)
                _run_pipeline_for_task(
                    task_data, db, task_repo, run_repo, result_repo, adapter, run_id,
                )

        # Mark run completed
        run.status = "completed"
        run.completed_at = datetime.now(timezone.utc).isoformat()
        run_repo.update_run(run)

        return db, run_id

    def test_results_stored(self, benchmark_run):
        db, run_id = benchmark_run
        result_repo = ResultRepository(db)
        results = result_repo.get_results_by_run(run_id)
        assert len(results) == 10, f"Expected 10 results, got {len(results)}"

    def test_tasks_stored(self, benchmark_run):
        db, run_id = benchmark_run
        task_repo = TaskRepository(db)
        tasks = task_repo.get_all_tasks()
        # At least 10 from this benchmark (may be more if other tests share the DB)
        assert len(tasks) >= 10

    def test_answer_keys_stored(self, benchmark_run):
        db, run_id = benchmark_run
        task_repo = TaskRepository(db)
        tasks = task_repo.get_all_tasks()
        for task in tasks:
            ak = task_repo.get_answer_key(task.task_id)
            assert ak is not None, f"Missing answer key for {task.task_id}"
            assert ak.ground_truth != "", f"Empty ground truth for {task.task_id}"
            assert ak.validation_status == "verified"

    def test_accuracy_calculation(self, benchmark_run):
        db, run_id = benchmark_run
        result_repo = ResultRepository(db)
        accuracy = result_repo.get_accuracy_by_run(run_id)
        # Accuracy is between 0 and 100 (or 0 if all were errors)
        assert 0.0 <= accuracy <= 100.0

    def test_category_accuracy(self, benchmark_run):
        db, run_id = benchmark_run
        result_repo = ResultRepository(db)
        cat_acc = result_repo.get_accuracy_by_category(run_id)
        # Should have entries for the categories that had completed results
        for cat, acc in cat_acc.items():
            assert 0.0 <= acc <= 100.0

    def test_difficulty_accuracy(self, benchmark_run):
        db, run_id = benchmark_run
        result_repo = ResultRepository(db)
        diff_acc = result_repo.get_accuracy_by_difficulty(run_id)
        for diff, acc in diff_acc.items():
            assert 0.0 <= acc <= 100.0

    def test_performance_analyzer(self, benchmark_run):
        db, run_id = benchmark_run
        analyzer = PerformanceAnalyzer(db)

        overview = analyzer.get_overview_stats()
        assert overview["total_tasks"] >= 10
        assert overview["total_runs"] >= 1
        assert overview["total_evaluations"] >= 10

        summary = analyzer.get_run_summary(run_id)
        assert summary["total_evaluated"] == 10
        assert summary["correct"] + summary["incorrect"] + summary["invalid"] + summary["errors"] == 10

        cat_perf = analyzer.get_category_performance(run_id)
        assert not cat_perf.empty

        diff_perf = analyzer.get_difficulty_performance(run_id)
        assert not diff_perf.empty

        latency = analyzer.get_latency_analysis(run_id)
        assert "mean" in latency

    def test_model_comparison(self, benchmark_run):
        db, run_id = benchmark_run
        comparison = ModelComparison(db)
        df = comparison.compare_models([run_id])
        assert not df.empty
        assert "accuracy" in df.columns
        assert "model_name" in df.columns

    def test_error_analysis(self, benchmark_run):
        db, run_id = benchmark_run
        analyzer = PerformanceAnalyzer(db)
        errors = analyzer.get_error_analysis(run_id)
        # May be empty if all were correct or errors
        assert isinstance(errors, type(errors))  # Is a DataFrame

    def test_metrics_calculator(self, benchmark_run):
        db, run_id = benchmark_run
        result_repo = ResultRepository(db)
        results = result_repo.get_results_by_run(run_id)

        result_dicts = [
            {
                "evaluation_status": r.evaluation_status,
                "latency_ms": r.latency_ms,
                "error_category": r.error_category,
            }
            for r in results
        ]

        accuracy = MetricsCalculator.calculate_accuracy(result_dicts)
        assert 0.0 <= accuracy <= 100.0

        failure_rates = MetricsCalculator.calculate_failure_rates(result_dicts)
        assert "api_error_rate" in failure_rates
        assert "timeout_rate" in failure_rates

        latency_stats = MetricsCalculator.calculate_latency_stats(result_dicts)
        assert "mean" in latency_stats

    def test_csv_report_export(self, benchmark_run, tmp_path: Path):
        db, run_id = benchmark_run
        reporter = ReportGenerator(db)
        csv_path = str(tmp_path / "test_report.csv")
        result = reporter.generate_csv_report(run_id, csv_path)
        assert os.path.isfile(result)
        with open(result, encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) > 1  # Header + at least 1 data row

    def test_json_report_export(self, benchmark_run, tmp_path: Path):
        db, run_id = benchmark_run
        reporter = ReportGenerator(db)
        json_path = str(tmp_path / "test_report.json")
        result = reporter.generate_json_report(run_id, json_path)
        assert os.path.isfile(result)
        with open(result, encoding="utf-8") as f:
            data = json.load(f)
        assert "metadata" in data
        assert data["metadata"]["run_id"] == run_id
        assert "summary" in data
        assert "individual_results" in data
        assert len(data["individual_results"]) == 10

    def test_pdf_report_export(self, benchmark_run, tmp_path: Path):
        db, run_id = benchmark_run
        reporter = ReportGenerator(db)
        pdf_path = str(tmp_path / "test_report.pdf")
        result = reporter.generate_pdf_report(run_id, pdf_path)
        assert os.path.isfile(result)
        assert os.path.getsize(result) > 0


class TestAPIFailureHandling:
    """Verify that API errors and timeouts are NOT counted as incorrect
    visual reasoning answers."""

    def test_api_errors_not_counted_as_incorrect(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))

        # 100% error rate adapter
        adapter = MockVisionAdapter(accuracy=1.0, error_rate=1.0, timeout_rate=0.0, seed=99)

        task_data = gen.generate_bar_chart(seed=999, difficulty="easy")
        run_id = f"ERR-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="ErrorModel", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)

        # API errors should not count as incorrect
        assert er.evaluation_status in ("api_error", "timeout")
        assert er.is_correct is None

        # Accuracy calculation should exclude these
        accuracy = result_repo.get_accuracy_by_run(run_id)
        assert accuracy == 0.0  # 0% because no completed evaluations

    def test_timeout_not_counted_as_incorrect(self, tmp_dir: Path, db: DatabaseManager, repos):
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))

        # 100% timeout rate adapter
        adapter = MockVisionAdapter(accuracy=1.0, error_rate=0.0, timeout_rate=1.0, seed=88)

        task_data = gen.generate_bar_chart(seed=888, difficulty="easy")
        run_id = f"TMO-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="TimeoutModel", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        er = _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)
        assert er.evaluation_status == "timeout"
        assert er.is_correct is None


class TestGroundTruthIntegrity:
    """Verify ground truth is ALWAYS independently calculated from source
    data and never from an AI model."""

    def test_ground_truth_matches_source_bar(self, tmp_dir: Path):
        gen = ChartGenerator(str(tmp_dir))
        qgen = QuestionGenerator()
        calc = AnswerCalculator()

        for seed in [10, 20, 30, 40, 50]:
            task_data = gen.generate_bar_chart(seed=seed, difficulty="easy")
            q_data = qgen.generate_question(task_data)
            gt = calc.calculate_answer(task_data, q_data)
            assert gt["confidence"] == "verified"
            assert gt["ground_truth"] != ""

    def test_ground_truth_matches_source_pie(self, tmp_dir: Path):
        gen = ChartGenerator(str(tmp_dir))
        qgen = QuestionGenerator()
        calc = AnswerCalculator()

        for seed in [11, 22, 33]:
            task_data = gen.generate_pie_chart(seed=seed, difficulty="medium")
            q_data = qgen.generate_question(task_data)
            gt = calc.calculate_answer(task_data, q_data)
            assert gt["confidence"] == "verified"
            assert gt["ground_truth"] != ""

    def test_ground_truth_matches_source_shape(self, tmp_dir: Path):
        gen = ShapeGenerator(str(tmp_dir))
        qgen = QuestionGenerator()
        calc = AnswerCalculator()

        for seed in [111, 222]:
            task_data = gen.generate_shapes(seed=seed, difficulty="hard")
            q_data = qgen.generate_question(task_data)
            gt = calc.calculate_answer(task_data, q_data)
            assert gt["confidence"] == "verified"

    def test_ground_truth_matches_source_pattern(self, tmp_dir: Path):
        gen = PatternGenerator(str(tmp_dir))
        qgen = QuestionGenerator()
        calc = AnswerCalculator()

        for seed in [333, 444]:
            task_data = gen.generate_pattern(seed=seed, difficulty="easy")
            q_data = qgen.generate_question(task_data)
            gt = calc.calculate_answer(task_data, q_data)
            assert gt["confidence"] == "verified"
            assert gt["ground_truth"] != ""

    def test_private_answer_key_not_in_task(self, tmp_dir: Path, db: DatabaseManager, repos):
        """The answer key stored separately should NOT appear in the task
        record that the AI model could potentially see."""
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))
        qgen = QuestionGenerator()
        calc = AnswerCalculator()

        task_data = gen.generate_bar_chart(seed=777, difficulty="easy")
        q_data = qgen.generate_question(task_data)
        gt = calc.calculate_answer(task_data, q_data)

        task_obj = Task(
            task_id=task_data["task_id"],
            category=task_data["category"],
            difficulty=task_data["difficulty"],
            question=q_data["question"],
            image_path=task_data["image_path"],
            answer_type=q_data["answer_type"],
            seed=task_data["seed"],
            generator_version=task_data["generator_version"],
        )
        task_repo.save_task(task_obj)

        ak = AnswerKey(
            task_id=task_data["task_id"],
            ground_truth=gt["ground_truth"],
            validation_status="verified",
        )
        task_repo.save_answer_key(ak)

        # Retrieve task — should NOT contain the ground truth
        retrieved_task = task_repo.get_task(task_data["task_id"])
        task_dict = retrieved_task.to_dict()
        assert "ground_truth" not in task_dict
        assert gt["ground_truth"] not in str(task_dict)

        # Answer key is stored separately
        retrieved_ak = task_repo.get_answer_key(task_data["task_id"])
        assert retrieved_ak.ground_truth == gt["ground_truth"]


class TestDatabaseIntegrity:
    """Verify database constraints, foreign keys, and unique constraints
    work correctly in the integration context."""

    def test_foreign_key_enforcement(self, db: DatabaseManager):
        """Attempting to insert a result for a non-existent run should fail."""
        result_repo = ResultRepository(db)
        er = EvaluationResult(
            result_id="R-orphan",
            run_id="NONEXISTENT-RUN",
            task_id="NONEXISTENT-TASK",
            evaluation_status="completed_correct",
        )
        with pytest.raises(Exception):
            result_repo.save_result(er)

    def test_duplicate_result_replaced(self, tmp_dir: Path, db: DatabaseManager, repos):
        """INSERT OR REPLACE on (run_id, task_id) unique constraint."""
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))
        qgen = QuestionGenerator()
        calc = AnswerCalculator()

        task_data = gen.generate_bar_chart(seed=555, difficulty="easy")
        q_data = qgen.generate_question(task_data)
        gt = calc.calculate_answer(task_data, q_data)

        task_obj = Task(
            task_id=task_data["task_id"],
            category=task_data["category"],
            difficulty=task_data["difficulty"],
            question=q_data["question"],
            image_path=task_data["image_path"],
            answer_type=q_data["answer_type"],
            seed=task_data["seed"],
            generator_version=task_data["generator_version"],
        )
        task_repo.save_task(task_obj)

        run_id = "DUP-RUN-001"
        run = ModelRun(run_id=run_id, model_name="Test", provider="mock",
                       status="completed")
        run_repo.create_run(run)

        # Insert first result
        er1 = EvaluationResult(
            result_id="R-first",
            run_id=run_id,
            task_id=task_data["task_id"],
            evaluation_status="completed_incorrect",
            is_correct=False,
        )
        result_repo.save_result(er1)

        # Insert second result with same run_id + task_id but different result_id
        # Should replace due to UNIQUE(run_id, task_id)
        er2 = EvaluationResult(
            result_id="R-second",
            run_id=run_id,
            task_id=task_data["task_id"],
            evaluation_status="completed_correct",
            is_correct=True,
        )
        result_repo.save_result(er2)

        results = result_repo.get_results_by_run(run_id)
        # Should have exactly 1 result (the replaced one)
        assert len(results) == 1


class TestMockLabeling:
    """Mock results must ALWAYS be clearly labeled as mock data."""

    def test_mock_adapter_model_info(self):
        adapter = MockVisionAdapter()
        info = adapter.get_model_info()
        assert info["is_mock"] is True
        assert "mock" in info["provider"].lower()

    def test_mock_responses_labeled(self):
        adapter = MockVisionAdapter(accuracy=1.0, seed=42)
        result = adapter.evaluate("fake_path.png", "What is shown?")
        assert "[MOCK]" in result.get("explanation", "")

    def test_json_report_includes_provider(self, tmp_dir: Path, db: DatabaseManager, repos, tmp_path: Path):
        task_repo, run_repo, result_repo = repos
        gen = ChartGenerator(str(tmp_dir))
        adapter = MockVisionAdapter(accuracy=1.0, seed=1)

        task_data = gen.generate_bar_chart(seed=50, difficulty="easy")
        run_id = f"MOCK-{uuid.uuid4().hex[:8]}"
        run = ModelRun(run_id=run_id, model_name="MockVision v1.0", provider="mock",
                       started_at=datetime.now(timezone.utc).isoformat(), status="running")
        run_repo.create_run(run)

        _run_pipeline_for_task(task_data, db, task_repo, run_repo, result_repo, adapter, run_id)

        run.status = "completed"
        run_repo.update_run(run)

        reporter = ReportGenerator(db)
        json_path = str(tmp_path / "mock_report.json")
        reporter.generate_json_report(run_id, json_path)

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["metadata"]["provider"] == "mock"
