"""
VisBench AI — Error classifier.

Categorises incorrect AI answers into error types using the question
category and answer type.
"""

from __future__ import annotations

from typing import Any

_ERROR_CATEGORIES = [
    "identification_error",
    "numerical_error",
    "counting_error",
    "comparison_error",
    "trend_error",
    "spatial_error",
    "invalid_response",
    "unknown",
]


class ErrorClassifier:
    """Classify why an AI answer was wrong."""

    @staticmethod
    def get_error_categories() -> list[str]:
        return list(_ERROR_CATEGORIES)

    @staticmethod
    def classify_error(
        task_data: dict[str, Any],
        ai_answer: str,
        ground_truth: str,
    ) -> str:
        """Return the most likely error category."""
        if not ai_answer or not ai_answer.strip():
            return "invalid_response"

        category = task_data.get("category", "")
        answer_type = task_data.get("answer_type", "text")

        # Numeric type but non-numeric answer
        if answer_type == "numeric":
            try:
                float(ai_answer)
            except (ValueError, TypeError):
                return "numerical_error"

        # Map question types to error categories
        q_type = task_data.get("question_type", "")
        type_map = {
            "identification": "identification_error",
            "counting": "counting_error",
            "comparison": "comparison_error",
            "numerical": "numerical_error",
            "trend": "trend_error",
            "spatial": "spatial_error",
        }

        if q_type in type_map:
            return type_map[q_type]

        # Fallback: use the visual category
        cat_map = {
            "bar_chart": "identification_error",
            "pie_chart": "identification_error",
            "line_chart": "trend_error",
            "geometric_shapes": "spatial_error",
            "visual_pattern": "identification_error",
        }
        return cat_map.get(category, "unknown")
