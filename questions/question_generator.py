"""
VisBench AI — Question generator.

Selects an appropriate template, fills placeholders from source data,
and computes the expected answer *from the data* (never from an AI model).
"""

from __future__ import annotations

import random
from typing import Any

from .question_templates import QuestionTemplates
from .difficulty_manager import DifficultyManager


class QuestionGenerator:
    """Generate answerable questions from visual task source data."""

    def __init__(
        self,
        templates: QuestionTemplates | None = None,
        difficulty_manager: DifficultyManager | None = None,
    ) -> None:
        self.templates = templates or QuestionTemplates()
        self.diff_mgr = difficulty_manager or DifficultyManager()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_question(self, task_data: dict[str, Any]) -> dict[str, Any]:
        """Generate one question + expected answer for *task_data*."""
        category = task_data["category"]
        difficulty = task_data.get("difficulty", "easy")
        seed = task_data.get("seed", 42)
        source = task_data["source_data"]
        rng = random.Random(seed + 1)  # offset to avoid generator collision

        dispatch = {
            "bar_chart": self._bar_chart_question,
            "pie_chart": self._pie_chart_question,
            "line_chart": self._line_chart_question,
            "geometric_shapes": self._shape_question,
            "visual_pattern": self._pattern_question,
        }
        handler = dispatch.get(category)
        if handler is None:
            raise ValueError(f"Unsupported category: {category}")
        return handler(source, difficulty, rng)

    def generate_questions(self, task_data: dict[str, Any], count: int = 1) -> list[dict[str, Any]]:
        """Generate multiple distinct questions for the same task."""
        results: list[dict[str, Any]] = []
        for i in range(count):
            td = dict(task_data)
            td["seed"] = task_data.get("seed", 42) + i * 100
            results.append(self.generate_question(td))
        return results

    # ------------------------------------------------------------------
    # Bar chart
    # ------------------------------------------------------------------
    def _bar_chart_question(
        self, source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        cats = source["categories"]
        vals = source["values"]
        metric = source.get("y_label", "Sales")
        allowed = self.diff_mgr.get_question_types(difficulty)
        q_type = rng.choice(allowed)

        if q_type == "identification":
            if rng.random() < 0.5:
                answer = cats[vals.index(max(vals))]
                question = f"Which category has the highest {metric.lower()}?"
            else:
                answer = cats[vals.index(min(vals))]
                question = f"Which category has the lowest {metric.lower()}?"
        elif q_type == "counting":
            if rng.random() < 0.5:
                question = "How many categories are shown in the chart?"
                answer = str(len(cats))
            else:
                threshold = round(sum(vals) / len(vals))
                above = sum(1 for v in vals if v > threshold)
                question = f"How many categories have {metric.lower()} above {threshold}?"
                answer = str(above)
        elif q_type == "comparison":
            question = f"What is the difference in {metric.lower()} between the highest and lowest categories?"
            answer = str(max(vals) - min(vals))
        elif q_type == "numerical":
            if rng.random() < 0.5:
                question = f"What is the total {metric.lower()} across all categories?"
                answer = str(sum(vals))
            else:
                avg = round(sum(vals) / len(vals), 2)
                question = f"What is the average {metric.lower()} across all categories?"
                answer = str(avg)
        else:
            answer = cats[vals.index(max(vals))]
            question = f"Which category has the highest {metric.lower()}?"
            q_type = "identification"

        return {
            "question": question,
            "answer_type": "numeric" if q_type in ("counting", "comparison", "numerical") else "text",
            "question_type": q_type,
            "expected_answer": answer,
        }

    # ------------------------------------------------------------------
    # Pie chart
    # ------------------------------------------------------------------
    def _pie_chart_question(
        self, source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        labels = source["labels"]
        values = source["values"]
        allowed = self.diff_mgr.get_question_types(difficulty)
        q_type = rng.choice(allowed)

        if q_type == "identification":
            if rng.random() < 0.5:
                answer = labels[values.index(max(values))]
                question = "Which segment has the largest share?"
            else:
                answer = labels[values.index(min(values))]
                question = "Which segment has the smallest share?"
        elif q_type == "counting":
            question = "How many segments are shown in the pie chart?"
            answer = str(len(labels))
        elif q_type == "comparison":
            question = "What is the difference in percentage between the largest and smallest segments?"
            answer = str(round(max(values) - min(values), 1))
        elif q_type == "numerical":
            seg = rng.choice(labels)
            idx = labels.index(seg)
            question = f"What percentage does {seg} represent?"
            answer = str(values[idx])
        else:
            answer = labels[values.index(max(values))]
            question = "Which segment has the largest share?"
            q_type = "identification"

        return {
            "question": question,
            "answer_type": "numeric" if q_type in ("counting", "comparison", "numerical") else "text",
            "question_type": q_type,
            "expected_answer": answer,
        }

    # ------------------------------------------------------------------
    # Line chart
    # ------------------------------------------------------------------
    def _line_chart_question(
        self, source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        series_list = source["series"]
        x_values = source["x_values"]
        allowed = self.diff_mgr.get_question_types(difficulty)
        q_type = rng.choice(allowed)
        s = rng.choice(series_list)
        s_name = s["name"]
        s_vals = s["values"]

        if q_type == "identification":
            max_val = max(s_vals)
            max_period = x_values[s_vals.index(max_val)]
            question = f"At which time period does {s_name} reach its maximum value?"
            answer = str(max_period)
        elif q_type == "counting":
            question = f"How many data points does {s_name} have?"
            answer = str(len(s_vals))
        elif q_type == "comparison":
            question = f"What is the difference between the maximum and minimum values of {s_name}?"
            answer = str(round(max(s_vals) - min(s_vals), 1))
        elif q_type == "trend":
            first_half = sum(s_vals[: len(s_vals) // 2])
            second_half = sum(s_vals[len(s_vals) // 2 :])
            if second_half > first_half * 1.1:
                answer = "increasing"
            elif second_half < first_half * 0.9:
                answer = "decreasing"
            else:
                answer = "stable"
            question = f"Is {s_name} generally increasing, decreasing, or stable?"
        elif q_type == "numerical":
            period_idx = rng.randint(0, len(x_values) - 1)
            question = f"What is the value of {s_name} at time period {x_values[period_idx]}?"
            answer = str(s_vals[period_idx])
        else:
            max_val = max(s_vals)
            max_period = x_values[s_vals.index(max_val)]
            question = f"At which time period does {s_name} reach its maximum value?"
            answer = str(max_period)
            q_type = "identification"

        return {
            "question": question,
            "answer_type": "text" if q_type == "trend" else "numeric",
            "question_type": q_type,
            "expected_answer": answer,
        }

    # ------------------------------------------------------------------
    # Geometric shapes
    # ------------------------------------------------------------------
    def _shape_question(
        self, source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        shapes = source["shapes"]
        allowed = self.diff_mgr.get_question_types(difficulty)
        q_type = rng.choice(allowed)

        if q_type == "counting":
            if rng.random() < 0.5:
                question = "How many shapes are shown in the image?"
                answer = str(len(shapes))
            else:
                shape_types = [s["type"] for s in shapes]
                target_type = rng.choice(list(set(shape_types)))
                count = shape_types.count(target_type)
                question = f"How many {target_type} shapes are shown?"
                answer = str(count)
        elif q_type == "identification":
            shape_types = sorted(set(s["type"] for s in shapes))
            question = "What types of shapes are present in the image?"
            answer = ", ".join(shape_types)
        elif q_type == "comparison":
            type_counts: dict[str, int] = {}
            for s in shapes:
                type_counts[s["type"]] = type_counts.get(s["type"], 0) + 1
            if len(type_counts) >= 2:
                types_sorted = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
                t_a, t_b = types_sorted[0][0], types_sorted[1][0]
                if type_counts[t_a] > type_counts[t_b]:
                    answer = t_a
                elif type_counts[t_b] > type_counts[t_a]:
                    answer = t_b
                else:
                    answer = f"equal ({t_a} and {t_b})"
                question = f"Are there more {t_a} shapes or {t_b} shapes?"
            else:
                question = "How many shapes are shown in the image?"
                answer = str(len(shapes))
                q_type = "counting"
        else:
            question = "How many shapes are shown in the image?"
            answer = str(len(shapes))
            q_type = "counting"

        return {
            "question": question,
            "answer_type": "text" if q_type == "identification" else ("text" if q_type == "comparison" else "numeric"),
            "question_type": q_type,
            "expected_answer": answer,
        }

    # ------------------------------------------------------------------
    # Visual pattern
    # ------------------------------------------------------------------
    def _pattern_question(
        self, source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        allowed = self.diff_mgr.get_question_types(difficulty)
        q_type = rng.choice(allowed)

        if q_type == "identification" or q_type not in allowed:
            question = "What color should replace the missing element (?) in the pattern?"
            answer = source["missing_value"]
            q_type = "identification"
            answer_type = "text"
        elif q_type == "counting":
            rows, cols = source["grid_size"]
            if rng.random() < 0.5:
                question = "How many cells are in the pattern grid?"
                answer = str(rows * cols)
            else:
                display = source.get("display_pattern", source["pattern"])
                color = rng.choice(source["palette"])
                count = sum(1 for c in display if c == color)
                question = f"How many {color} cells are visible in the pattern?"
                answer = str(count)
            answer_type = "numeric"
        else:
            question = "What color should replace the missing element (?) in the pattern?"
            answer = source["missing_value"]
            q_type = "identification"
            answer_type = "text"

        return {
            "question": question,
            "answer_type": answer_type,
            "question_type": q_type,
            "expected_answer": answer,
        }
