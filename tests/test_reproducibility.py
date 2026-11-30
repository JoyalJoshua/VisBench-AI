"""
VisBench AI — Reproducibility and variation tests.

Verifies that same seeds produce identical tasks and different seeds
produce meaningfully different tasks.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from generator.chart_generator import ChartGenerator
from generator.shape_generator import ShapeGenerator
from generator.pattern_generator import PatternGenerator
from questions.question_generator import QuestionGenerator
from ground_truth.answer_calculator import AnswerCalculator


@pytest.fixture
def chart_gen(tmp_path):
    return ChartGenerator(output_dir=str(tmp_path))


class TestReproducibility:
    """Same seed + same parameters = identical output."""

    def test_bar_chart_reproducible(self, chart_gen):
        a = chart_gen.generate_bar_chart(seed=42, difficulty="medium")
        b = chart_gen.generate_bar_chart(seed=42, difficulty="medium")
        assert a["source_data"] == b["source_data"]
        assert a["task_id"] == b["task_id"]

    def test_pie_chart_reproducible(self, chart_gen):
        a = chart_gen.generate_pie_chart(seed=99)
        b = chart_gen.generate_pie_chart(seed=99)
        assert a["source_data"] == b["source_data"]

    def test_question_reproducible(self, chart_gen):
        q = QuestionGenerator()
        task = chart_gen.generate_bar_chart(seed=42)
        qa = q.generate_question(task)
        qb = q.generate_question(task)
        assert qa["question"] == qb["question"]
        assert qa["expected_answer"] == qb["expected_answer"]

    def test_ground_truth_reproducible(self, chart_gen):
        q = QuestionGenerator()
        c = AnswerCalculator()
        task = chart_gen.generate_bar_chart(seed=42)
        question = q.generate_question(task)
        a1 = c.calculate_answer(task, question)
        a2 = c.calculate_answer(task, question)
        assert a1["ground_truth"] == a2["ground_truth"]


class TestMeaningfulVariation:
    """Different seeds produce different data."""

    def test_bar_chart_varies(self, chart_gen):
        seeds = [1, 2, 3, 4, 5]
        value_sets = set()
        for s in seeds:
            result = chart_gen.generate_bar_chart(seed=s)
            value_sets.add(tuple(result["source_data"]["values"]))
        # At least 3 distinct value sets out of 5
        assert len(value_sets) >= 3

    def test_pie_chart_varies(self, chart_gen):
        a = chart_gen.generate_pie_chart(seed=10)
        b = chart_gen.generate_pie_chart(seed=20)
        assert a["source_data"]["values"] != b["source_data"]["values"]

    def test_shape_varies(self, tmp_path):
        gen = ShapeGenerator(output_dir=str(tmp_path))
        a = gen.generate_shapes(seed=10)
        b = gen.generate_shapes(seed=20)
        a_types = [s["type"] for s in a["source_data"]["shapes"]]
        b_types = [s["type"] for s in b["source_data"]["shapes"]]
        # They should differ in at least type list or count
        assert a_types != b_types or len(a_types) != len(b_types)
