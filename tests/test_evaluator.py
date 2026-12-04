"""
VisBench AI — Test suite for evaluator (answer checker, normalizer, scoring).
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluator.answer_checker import AnswerChecker
from evaluator.answer_normalizer import AnswerNormalizer
from evaluator.scoring import Scorer
from evaluator.error_classifier import ErrorClassifier
from evaluator.metrics import MetricsCalculator


class TestAnswerNormalizer:
    def test_normalize_text(self):
        assert AnswerNormalizer.normalize_text("  HELLO  World  ") == "hello world"

    def test_normalize_numeric(self):
        assert AnswerNormalizer.normalize_numeric("42.5") == 42.5
        assert AnswerNormalizer.normalize_numeric("$100") == 100.0
        assert AnswerNormalizer.normalize_numeric("about 73%") == 73.0
        assert AnswerNormalizer.normalize_numeric("") is None

    def test_remove_units(self):
        assert AnswerNormalizer.remove_units("$100.50") == "100.50"
        assert AnswerNormalizer.remove_units("73%") == "73"


class TestAnswerChecker:
    def test_correct_text_answer(self):
        result = AnswerChecker().check_answer("Furniture", "Furniture")
        assert result["is_correct"] is True
        assert result["status"] == "completed_correct"

    def test_wrong_text_answer(self):
        result = AnswerChecker().check_answer("Books", "Furniture")
        assert result["is_correct"] is False
        assert result["status"] == "completed_incorrect"

    def test_case_insensitive(self):
        result = AnswerChecker().check_answer("FURNITURE", "Furniture")
        assert result["is_correct"] is True

    def test_whitespace_handling(self):
        result = AnswerChecker().check_answer("  furniture  ", "Furniture")
        assert result["is_correct"] is True

    def test_empty_answer_invalid(self):
        result = AnswerChecker().check_answer("", "Furniture")
        assert result["status"] == "invalid_response"
        assert result["is_correct"] is None

    def test_none_answer_invalid(self):
        result = AnswerChecker().check_answer(None, "Furniture")
        assert result["status"] == "invalid_response"

    def test_numeric_exact_match(self):
        result = AnswerChecker().check_answer("42", "42", answer_type="numeric")
        assert result["is_correct"] is True

    def test_numeric_within_tolerance(self):
        result = AnswerChecker().check_answer("42.005", "42", answer_type="numeric", tolerance=0.01)
        assert result["is_correct"] is True

    def test_numeric_outside_tolerance(self):
        result = AnswerChecker().check_answer("50", "42", answer_type="numeric", tolerance=0.01)
        assert result["is_correct"] is False

    def test_text_markdown_and_prefix_match(self):
        result = AnswerChecker().check_answer("The answer is **Furniture**.", "Furniture")
        assert result["is_correct"] is True

    def test_text_comma_set_and_plurals_match(self):
        result = AnswerChecker().check_answer(
            "triangles, circles, and squares",
            "circle, square, triangle",
        )
        assert result["is_correct"] is True

    def test_text_descriptor_match(self):
        result = AnswerChecker().check_answer("blue color", "blue")
        assert result["is_correct"] is True

    def test_word_number_match(self):
        result = AnswerChecker().check_answer("five", "5", answer_type="numeric")
        assert result["is_correct"] is True

    def test_equation_rhs_numeric_match(self):
        result = AnswerChecker().check_answer("400 - 120 = 280", "280", answer_type="numeric")
        assert result["is_correct"] is True

    def test_clock_time_leading_zero_match(self):
        result = AnswerChecker().check_answer("4:20", "04:20", answer_type="text")
        assert result["is_correct"] is True


class TestScorer:
    def test_score_correct(self):
        result = Scorer.score_evaluation({"is_correct": True}, latency_ms=100)
        assert result["score"] == 1.0

    def test_score_incorrect(self):
        result = Scorer.score_evaluation({"is_correct": False}, latency_ms=200)
        assert result["score"] == 0.0

    def test_score_invalid(self):
        result = Scorer.score_evaluation({"is_correct": None})
        assert result["score"] is None

    def test_batch_score(self):
        results = [
            {"is_correct": True, "latency_ms": 100},
            {"is_correct": True, "latency_ms": 200},
            {"is_correct": False, "latency_ms": 150},
        ]
        batch = Scorer.calculate_batch_score(results)
        assert batch["total"] == 3
        assert batch["correct"] == 2
        assert batch["incorrect"] == 1
        assert abs(batch["accuracy"] - 66.67) < 0.1


class TestErrorClassifier:
    def test_empty_answer(self):
        result = ErrorClassifier.classify_error({}, "", "truth")
        assert result == "invalid_response"

    def test_identification_error(self):
        result = ErrorClassifier.classify_error(
            {"category": "bar_chart", "question_type": "identification"},
            "wrong", "correct",
        )
        assert result == "identification_error"

    def test_counting_error(self):
        result = ErrorClassifier.classify_error(
            {"question_type": "counting"}, "3", "5",
        )
        assert result == "counting_error"

    def test_categories_list(self):
        cats = ErrorClassifier.get_error_categories()
        assert "identification_error" in cats
        assert "unknown" in cats


class TestMetricsCalculator:
    def test_accuracy(self):
        results = [
            {"evaluation_status": "completed_correct"},
            {"evaluation_status": "completed_correct"},
            {"evaluation_status": "completed_incorrect"},
            {"evaluation_status": "api_error"},  # excluded
        ]
        acc = MetricsCalculator.calculate_accuracy(results)
        assert abs(acc - 66.67) < 0.1

    def test_accuracy_empty(self):
        assert MetricsCalculator.calculate_accuracy([]) == 0.0

    def test_failure_rates(self):
        results = [
            {"evaluation_status": "completed_correct"},
            {"evaluation_status": "api_error"},
            {"evaluation_status": "timeout"},
            {"evaluation_status": "invalid_response"},
            {"evaluation_status": "completed_incorrect"},
        ]
        rates = MetricsCalculator.calculate_failure_rates(results)
        assert rates["api_error_rate"] == 20.0
        assert rates["timeout_rate"] == 20.0
        assert rates["invalid_rate"] == 20.0

    def test_latency_stats(self):
        results = [
            {"latency_ms": 100}, {"latency_ms": 200}, {"latency_ms": 300},
        ]
        stats = MetricsCalculator.calculate_latency_stats(results)
        assert stats["mean"] == 200.0
        assert stats["min"] == 100.0
        assert stats["max"] == 300.0
