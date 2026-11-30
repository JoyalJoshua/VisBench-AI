"""
VisBench AI — Question templates.

Categorized question templates for each visual category and question type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Template:
    """A single question template."""
    template: str
    answer_type: str
    question_type: str


class QuestionTemplates:
    """Repository of question templates organised by visual category."""

    # ---- Bar chart ----
    BAR_CHART: dict[str, list[_Template]] = {
        "identification": [
            _Template("Which category has the highest {metric}?", "text", "identification"),
            _Template("Which category has the lowest {metric}?", "text", "identification"),
        ],
        "comparison": [
            _Template("What is the difference in {metric} between the highest and lowest categories?", "numeric", "comparison"),
            _Template("How much more {metric} does {cat_a} have compared to {cat_b}?", "numeric", "comparison"),
        ],
        "counting": [
            _Template("How many categories have {metric} above {threshold}?", "numeric", "counting"),
            _Template("How many categories are shown in the chart?", "numeric", "counting"),
        ],
        "numerical": [
            _Template("What is the total {metric} across all categories?", "numeric", "numerical"),
            _Template("What is the average {metric} across all categories?", "numeric", "numerical"),
        ],
    }

    # ---- Pie chart ----
    PIE_CHART: dict[str, list[_Template]] = {
        "identification": [
            _Template("Which segment has the largest share?", "text", "identification"),
            _Template("Which segment has the smallest share?", "text", "identification"),
        ],
        "comparison": [
            _Template("What is the difference in percentage between the largest and smallest segments?", "numeric", "comparison"),
        ],
        "numerical": [
            _Template("What percentage does {segment} represent?", "numeric", "numerical"),
            _Template("What is the combined percentage of {seg_a} and {seg_b}?", "numeric", "numerical"),
        ],
        "counting": [
            _Template("How many segments are shown in the pie chart?", "numeric", "counting"),
        ],
    }

    # ---- Line chart ----
    LINE_CHART: dict[str, list[_Template]] = {
        "identification": [
            _Template("At which time period does {series} reach its maximum value?", "numeric", "identification"),
            _Template("At which time period does {series} reach its minimum value?", "numeric", "identification"),
        ],
        "trend": [
            _Template("Is {series} generally increasing, decreasing, or stable?", "text", "trend"),
        ],
        "comparison": [
            _Template("What is the difference between the maximum and minimum values of {series}?", "numeric", "comparison"),
        ],
        "numerical": [
            _Template("What is the value of {series} at time period {period}?", "numeric", "numerical"),
        ],
    }

    # ---- Geometric shapes ----
    SHAPES: dict[str, list[_Template]] = {
        "counting": [
            _Template("How many shapes are shown in the image?", "numeric", "counting"),
            _Template("How many {shape_type} shapes are shown?", "numeric", "counting"),
        ],
        "identification": [
            _Template("What color is the {ordinal} shape?", "text", "identification"),
            _Template("What types of shapes are present in the image?", "text", "identification"),
        ],
        "comparison": [
            _Template("Are there more {type_a} shapes or {type_b} shapes?", "text", "comparison"),
        ],
    }

    # ---- Visual patterns ----
    PATTERN: dict[str, list[_Template]] = {
        "identification": [
            _Template("What color should replace the missing element (?) in the pattern?", "text", "identification"),
        ],
        "counting": [
            _Template("How many cells are in the pattern grid?", "numeric", "counting"),
            _Template("How many {color} cells are visible in the pattern?", "numeric", "counting"),
        ],
    }

    def get_templates(self, category: str) -> dict[str, list[_Template]]:
        """Return templates for a given visual category."""
        mapping = {
            "bar_chart": self.BAR_CHART,
            "pie_chart": self.PIE_CHART,
            "line_chart": self.LINE_CHART,
            "geometric_shapes": self.SHAPES,
            "visual_pattern": self.PATTERN,
        }
        return mapping.get(category, {})
