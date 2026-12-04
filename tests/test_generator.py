"""
VisBench AI — Test suite for image generators.

Tests bar, pie, line chart, shape, and pattern generators for correctness,
file validity, and seed reproducibility.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from generator.chart_generator import ChartGenerator
from generator.shape_generator import ShapeGenerator
from generator.pattern_generator import PatternGenerator
from generator.adversarial_generator import AdversarialGenerator
from generator.seed_manager import SeedManager
from generator.image_manager import ImageManager


@pytest.fixture
def chart_gen(tmp_path):
    return ChartGenerator(output_dir=str(tmp_path))

@pytest.fixture
def shape_gen(tmp_path):
    return ShapeGenerator(output_dir=str(tmp_path))

@pytest.fixture
def pattern_gen(tmp_path):
    return PatternGenerator(output_dir=str(tmp_path))


class TestBarChart:
    def test_generates_image(self, chart_gen):
        result = chart_gen.generate_bar_chart(seed=42, difficulty="easy")
        assert os.path.exists(result["image_path"])
        assert result["category"] == "bar_chart"
        assert result["seed"] == 42

    def test_source_data_valid(self, chart_gen):
        result = chart_gen.generate_bar_chart(seed=42)
        sd = result["source_data"]
        assert len(sd["categories"]) == len(sd["values"])
        assert all(isinstance(v, int) for v in sd["values"])

    def test_difficulty_easy_has_clear_winner(self, chart_gen):
        result = chart_gen.generate_bar_chart(seed=42, difficulty="easy")
        vals = result["source_data"]["values"]
        max_val = max(vals)
        assert vals.count(max_val) == 1  # unique max

    def test_difficulty_hard_has_more_categories(self, chart_gen):
        easy = chart_gen.generate_bar_chart(seed=42, difficulty="easy")
        hard = chart_gen.generate_bar_chart(seed=42, difficulty="hard")
        assert len(hard["source_data"]["categories"]) >= len(easy["source_data"]["categories"])

    def test_seed_reproducibility(self, chart_gen):
        a = chart_gen.generate_bar_chart(seed=123)
        b = chart_gen.generate_bar_chart(seed=123)
        assert a["source_data"] == b["source_data"]

    def test_different_seeds_differ(self, chart_gen):
        a = chart_gen.generate_bar_chart(seed=1)
        b = chart_gen.generate_bar_chart(seed=2)
        assert a["source_data"]["values"] != b["source_data"]["values"]


class TestPieChart:
    def test_generates_image(self, chart_gen):
        result = chart_gen.generate_pie_chart(seed=42)
        assert os.path.exists(result["image_path"])
        assert result["category"] == "pie_chart"

    def test_values_sum_to_100(self, chart_gen):
        result = chart_gen.generate_pie_chart(seed=42)
        total = sum(result["source_data"]["values"])
        assert abs(total - 100.0) < 0.5

    def test_seed_reproducibility(self, chart_gen):
        a = chart_gen.generate_pie_chart(seed=99)
        b = chart_gen.generate_pie_chart(seed=99)
        assert a["source_data"] == b["source_data"]


class TestLineChart:
    def test_generates_image(self, chart_gen):
        result = chart_gen.generate_line_chart(seed=42)
        assert os.path.exists(result["image_path"])
        assert result["category"] == "line_chart"

    def test_series_count_matches_difficulty(self, chart_gen):
        easy = chart_gen.generate_line_chart(seed=42, difficulty="easy")
        assert len(easy["source_data"]["series"]) == 1
        medium = chart_gen.generate_line_chart(seed=42, difficulty="medium")
        assert len(medium["source_data"]["series"]) == 2


class TestShapes:
    def test_generates_image(self, shape_gen):
        result = shape_gen.generate_shapes(seed=42)
        assert os.path.exists(result["image_path"])
        assert result["category"] == "geometric_shapes"

    def test_shape_count_by_difficulty(self, shape_gen):
        easy = shape_gen.generate_shapes(seed=42, difficulty="easy")
        hard = shape_gen.generate_shapes(seed=42, difficulty="hard")
        assert len(hard["source_data"]["shapes"]) >= len(easy["source_data"]["shapes"])

    def test_seed_reproducibility(self, shape_gen):
        a = shape_gen.generate_shapes(seed=55)
        b = shape_gen.generate_shapes(seed=55)
        assert a["source_data"] == b["source_data"]


class TestPatterns:
    def test_generates_image(self, pattern_gen):
        result = pattern_gen.generate_pattern(seed=42)
        assert os.path.exists(result["image_path"])
        assert result["category"] == "visual_pattern"

    def test_has_missing_element(self, pattern_gen):
        result = pattern_gen.generate_pattern(seed=42)
        sd = result["source_data"]
        assert "missing_index" in sd
        assert "missing_value" in sd
        assert sd["display_pattern"][sd["missing_index"]] == "?"

    def test_seed_reproducibility(self, pattern_gen):
        a = pattern_gen.generate_pattern(seed=77)
        b = pattern_gen.generate_pattern(seed=77)
        assert a["source_data"] == b["source_data"]


class TestSeedManager:
    def test_generate_seed(self):
        sm = SeedManager()
        s = sm.generate_seed()
        assert 1 <= s <= 99999

    def test_get_rng_deterministic(self):
        rng1 = SeedManager.get_rng(42)
        rng2 = SeedManager.get_rng(42)
        assert rng1.random() == rng2.random()


class TestImageManager:
    def test_validate_valid_image(self, chart_gen, tmp_path):
        result = chart_gen.generate_bar_chart(seed=42)
        mgr = ImageManager(output_dir=str(tmp_path))
        assert mgr.validate_image(result["image_path"])

    def test_validate_missing_image(self, tmp_path):
        mgr = ImageManager(output_dir=str(tmp_path))
        assert not mgr.validate_image("/nonexistent/path.png")


class TestAdversarialGenerator:
    def test_water_image_all_difficulties(self, tmp_path):
        gen = AdversarialGenerator(output_dir=str(tmp_path))
        for diff in ("easy", "medium", "hard", "expert"):
            res = gen.generate_water_image(seed=42, difficulty=diff)
            assert os.path.exists(res["image_path"])
            assert res["category"] == "water_image"

    def test_mirror_image_all_difficulties(self, tmp_path):
        gen = AdversarialGenerator(output_dir=str(tmp_path))
        for diff in ("easy", "medium", "hard", "expert"):
            res = gen.generate_mirror_image(seed=42, difficulty=diff)
            assert os.path.exists(res["image_path"])
            assert res["category"] == "mirror_image"

    def test_encoded_data_all_difficulties(self, tmp_path):
        gen = AdversarialGenerator(output_dir=str(tmp_path))
        for diff in ("easy", "medium", "hard", "expert"):
            res = gen.generate_encoded_data(seed=42, difficulty=diff)
            assert os.path.exists(res["image_path"])
            assert res["category"] == "encoded_data"
