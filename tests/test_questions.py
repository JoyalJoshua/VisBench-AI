"""
VisBench AI — Test suite for question generation.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from questions.question_generator import QuestionGenerator
from questions.question_templates import QuestionTemplates
from questions.difficulty_manager import DifficultyManager
from generator.chart_generator import ChartGenerator


@pytest.fixture
def q_gen():
    return QuestionGenerator()

@pytest.fixture
def chart_gen(tmp_path):
    return ChartGenerator(output_dir=str(tmp_path))


class TestQuestionGeneration:
    def test_bar_chart_question(self, q_gen, chart_gen):
        task = chart_gen.generate_bar_chart(seed=42, difficulty="easy")
        q = q_gen.generate_question(task)
        assert "question" in q
        assert q["question"].strip()
        assert "answer_type" in q
        assert "expected_answer" in q
        assert q["expected_answer"]

    def test_pie_chart_question(self, q_gen, chart_gen):
        task = chart_gen.generate_pie_chart(seed=42)
        q = q_gen.generate_question(task)
        assert q["question"]
        assert q["expected_answer"]

    def test_line_chart_question(self, q_gen, chart_gen):
        task = chart_gen.generate_line_chart(seed=42)
        q = q_gen.generate_question(task)
        assert q["question"]
        assert q["expected_answer"]

    def test_multiple_questions(self, q_gen, chart_gen):
        task = chart_gen.generate_bar_chart(seed=42)
        questions = q_gen.generate_questions(task, count=3)
        assert len(questions) == 3

    def test_unsupported_category_raises(self, q_gen):
        with pytest.raises(ValueError):
            q_gen.generate_question({"category": "unknown", "source_data": {}, "seed": 1})


class TestDifficultyManager:
    def test_validate_valid(self):
        assert DifficultyManager.validate_difficulty("easy")
        assert DifficultyManager.validate_difficulty("hard")

    def test_validate_invalid(self):
        assert not DifficultyManager.validate_difficulty("extreme")

    def test_easy_question_types(self):
        types = DifficultyManager.get_question_types("easy")
        assert "identification" in types
        assert "counting" in types
        assert "numerical" not in types

    def test_hard_has_more_types(self):
        easy = DifficultyManager.get_question_types("easy")
        hard = DifficultyManager.get_question_types("hard")
        assert len(hard) > len(easy)


class TestQuestionTemplates:
    def test_bar_chart_templates_exist(self):
        t = QuestionTemplates()
        templates = t.get_templates("bar_chart")
        assert "identification" in templates
        assert "counting" in templates
        assert len(templates["identification"]) > 0

    def test_unknown_category_returns_empty(self):
        t = QuestionTemplates()
        assert t.get_templates("nonexistent") == {}

    def test_adversarial_questions_and_ground_truth_match(self, tmp_path):
        from generator.adversarial_generator import AdversarialGenerator
        from ground_truth.answer_calculator import AnswerCalculator

        adv = AdversarialGenerator(output_dir=str(tmp_path))
        q_gen = QuestionGenerator()
        calc = AnswerCalculator()

        for diff in ("easy", "medium", "hard", "expert"):
            for fn in (adv.generate_water_image, adv.generate_mirror_image, adv.generate_encoded_data):
                task = fn(seed=101, difficulty=diff)
                q = q_gen.generate_question(task)
                gt = calc.calculate_answer(task, q)
                assert q["question"]
                assert gt["ground_truth"] == q["expected_answer"]
