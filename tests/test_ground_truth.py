"""
VisBench AI — Test suite for ground truth calculation and validation.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ground_truth.answer_calculator import AnswerCalculator
from ground_truth.validator import TaskValidator
from generator.chart_generator import ChartGenerator
from questions.question_generator import QuestionGenerator


@pytest.fixture
def calc():
    return AnswerCalculator()

@pytest.fixture
def validator():
    return TaskValidator()

@pytest.fixture
def chart_gen(tmp_path):
    return ChartGenerator(output_dir=str(tmp_path))

@pytest.fixture
def q_gen():
    return QuestionGenerator()


class TestAnswerCalculator:
    def test_bar_chart_answer(self, calc, chart_gen, q_gen):
        task = chart_gen.generate_bar_chart(seed=42, difficulty="easy")
        question = q_gen.generate_question(task)
        answer = calc.calculate_answer(task, question)
        assert answer["ground_truth"]
        assert answer["confidence"] == "verified"

    def test_pie_chart_answer(self, calc, chart_gen, q_gen):
        task = chart_gen.generate_pie_chart(seed=42)
        question = q_gen.generate_question(task)
        answer = calc.calculate_answer(task, question)
        assert answer["ground_truth"]

    def test_shape_answer(self, calc, q_gen):
        from generator.shape_generator import ShapeGenerator
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            gen = ShapeGenerator(output_dir=td)
            task = gen.generate_shapes(seed=42)
            question = q_gen.generate_question(task)
            answer = calc.calculate_answer(task, question)
            assert answer["ground_truth"]

    def test_pattern_answer(self, calc, q_gen):
        from generator.pattern_generator import PatternGenerator
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            gen = PatternGenerator(output_dir=td)
            task = gen.generate_pattern(seed=42)
            question = q_gen.generate_question(task)
            answer = calc.calculate_answer(task, question)
            assert answer["ground_truth"]

    def test_answer_matches_expected(self, calc, chart_gen, q_gen):
        task = chart_gen.generate_bar_chart(seed=42, difficulty="easy")
        question = q_gen.generate_question(task)
        answer = calc.calculate_answer(task, question)
        # Ground truth should match the expected answer from question generation
        assert answer["ground_truth"] == question["expected_answer"]


class TestTaskValidator:
    def test_valid_task(self, validator, chart_gen, q_gen, calc):
        task = chart_gen.generate_bar_chart(seed=42)
        question = q_gen.generate_question(task)
        answer = calc.calculate_answer(task, question)
        result = validator.validate_task(task, question, answer)
        assert result["is_valid"] is True
        assert result["validation_status"] == "valid"

    def test_missing_image_invalid(self, validator, calc):
        task_data = {"image_path": "/nonexistent.png", "category": "bar_chart",
                     "source_data": {}, "seed": 1}
        question = {"question": "Test?", "answer_type": "text", "expected_answer": "A"}
        answer = {"ground_truth": "A", "confidence": "verified"}
        result = validator.validate_task(task_data, question, answer)
        assert result["is_valid"] is False
        assert any("Image" in i for i in result["issues"])

    def test_empty_question_invalid(self, validator, chart_gen, calc):
        task = chart_gen.generate_bar_chart(seed=42)
        question = {"question": "", "answer_type": "text", "expected_answer": "A"}
        answer = {"ground_truth": "A", "confidence": "verified"}
        result = validator.validate_task(task, question, answer)
        assert result["is_valid"] is False

    def test_consistency_check(self, validator):
        assert validator.validate_consistency(
            {"image_path": "test.png"}, "What?", "Answer"
        )
        assert not validator.validate_consistency(
            {"image_path": ""}, "What?", "Answer"
        )
