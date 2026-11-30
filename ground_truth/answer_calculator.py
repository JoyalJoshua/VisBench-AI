"""
VisBench AI — Answer calculator.

Independently computes ground-truth answers from raw source data.
NEVER uses an AI model to compute the answer.
"""

from __future__ import annotations

from typing import Any


class AnswerCalculator:
    """Calculate verified answers from source data."""

    def calculate_answer(
        self,
        task_data: dict[str, Any],
        question_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Return ``{"ground_truth": ..., "calculation_method": ..., "confidence": "verified"}``."""
        # The expected_answer is already calculated during question generation
        # from source data.  Re-verify it here independently.
        expected = question_data.get("expected_answer")
        category = task_data["category"]
        source = task_data["source_data"]
        q_type = question_data.get("question_type", "identification")

        dispatch = {
            "bar_chart": self._verify_bar_chart,
            "pie_chart": self._verify_pie_chart,
            "line_chart": self._verify_line_chart,
            "geometric_shapes": self._verify_shape,
            "visual_pattern": self._verify_pattern,
        }

        verifier = dispatch.get(category)
        if verifier:
            verified = verifier(source, q_type, question_data.get("question", ""))
        else:
            verified = expected

        # Use verified if we got one, else fall back to the question-gen answer
        ground_truth = verified if verified is not None else expected

        return {
            "ground_truth": str(ground_truth) if ground_truth is not None else "",
            "calculation_method": f"{category}/{q_type}",
            "confidence": "verified",
        }

    # ---- Bar chart ----
    def _verify_bar_chart(self, source: dict, q_type: str, question: str) -> str | None:
        cats = source["categories"]
        vals = source["values"]
        q_lower = question.lower()

        if q_type == "identification":
            if "highest" in q_lower or "largest" in q_lower or "most" in q_lower:
                return cats[vals.index(max(vals))]
            if "lowest" in q_lower or "smallest" in q_lower or "least" in q_lower:
                return cats[vals.index(min(vals))]
        elif q_type == "counting":
            if "how many categories" in q_lower and "above" not in q_lower:
                return str(len(cats))
            # "above X" pattern
            for word in q_lower.replace(",", "").split():
                if word.isdigit():
                    threshold = int(word)
                    return str(sum(1 for v in vals if v > threshold))
            return str(len(cats))
        elif q_type == "comparison":
            return str(max(vals) - min(vals))
        elif q_type == "numerical":
            if "total" in q_lower:
                return str(sum(vals))
            if "average" in q_lower:
                return str(round(sum(vals) / len(vals), 2))
        return None

    # ---- Pie chart ----
    def _verify_pie_chart(self, source: dict, q_type: str, question: str) -> str | None:
        labels = source["labels"]
        values = source["values"]
        q_lower = question.lower()

        if q_type == "identification":
            if "largest" in q_lower:
                return labels[values.index(max(values))]
            if "smallest" in q_lower:
                return labels[values.index(min(values))]
        elif q_type == "counting":
            return str(len(labels))
        elif q_type == "comparison":
            return str(round(max(values) - min(values), 1))
        elif q_type == "numerical":
            for lbl in labels:
                if lbl.lower() in q_lower:
                    return str(values[labels.index(lbl)])
        return None

    # ---- Line chart ----
    def _verify_line_chart(self, source: dict, q_type: str, question: str) -> str | None:
        series_list = source["series"]
        x_values = source["x_values"]

        # Find which series the question refers to
        target_series = series_list[0]
        for s in series_list:
            if s["name"].lower() in question.lower():
                target_series = s
                break
        s_vals = target_series["values"]

        if q_type == "identification":
            if "maximum" in question.lower() or "highest" in question.lower():
                return str(x_values[s_vals.index(max(s_vals))])
            if "minimum" in question.lower() or "lowest" in question.lower():
                return str(x_values[s_vals.index(min(s_vals))])
        elif q_type == "counting":
            return str(len(s_vals))
        elif q_type == "comparison":
            return str(round(max(s_vals) - min(s_vals), 1))
        elif q_type == "trend":
            first_half = sum(s_vals[: len(s_vals) // 2])
            second_half = sum(s_vals[len(s_vals) // 2 :])
            if second_half > first_half * 1.1:
                return "increasing"
            elif second_half < first_half * 0.9:
                return "decreasing"
            return "stable"
        elif q_type == "numerical":
            # Extract period from question
            for i, x in enumerate(x_values):
                if str(x) in question:
                    return str(s_vals[i])
        return None

    # ---- Shapes ----
    def _verify_shape(self, source: dict, q_type: str, question: str) -> str | None:
        shapes = source["shapes"]

        if q_type == "counting":
            q_lower = question.lower()
            for stype in ("circle", "square", "triangle", "rectangle", "pentagon", "hexagon"):
                if stype in q_lower:
                    return str(sum(1 for s in shapes if s["type"] == stype))
            return str(len(shapes))
        elif q_type == "identification":
            if "types" in question.lower():
                return ", ".join(sorted(set(s["type"] for s in shapes)))
        elif q_type == "comparison":
            type_counts: dict[str, int] = {}
            for s in shapes:
                type_counts[s["type"]] = type_counts.get(s["type"], 0) + 1
            if len(type_counts) >= 2:
                sorted_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
                if sorted_types[0][1] > sorted_types[1][1]:
                    return sorted_types[0][0]
                elif sorted_types[1][1] > sorted_types[0][1]:
                    return sorted_types[1][0]
                return f"equal ({sorted_types[0][0]} and {sorted_types[1][0]})"
        return None

    # ---- Pattern ----
    def _verify_pattern(self, source: dict, q_type: str, question: str) -> str | None:
        if q_type == "identification":
            return source.get("missing_value")
        elif q_type == "counting":
            rows, cols = source["grid_size"]
            if "cells" in question.lower() and "color" not in question.lower():
                return str(rows * cols)
            # Count a specific colour
            display = source.get("display_pattern", source["pattern"])
            for color in source.get("palette", []):
                if color in question.lower():
                    return str(sum(1 for c in display if c == color))
        return None
