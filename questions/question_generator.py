"""
VisBench AI — Question generator.

Selects an appropriate template, fills placeholders from source data,
and computes the expected answer strictly from the source data.
"""

from __future__ import annotations

import random
from typing import Any

from .difficulty_manager import DifficultyManager
from .question_templates import QuestionTemplates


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
        rng = random.Random(seed + 1)

        dispatch = {
            "bar_chart": self._bar_chart_question,
            "pie_chart": self._pie_chart_question,
            "line_chart": self._line_chart_question,
            "geometric_shapes": self._shape_question,
            "visual_pattern": self._pattern_question,
            "water_image": self._water_image_question,
            "mirror_image": self._mirror_image_question,
            "encoded_data": self._encoded_data_question,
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

        # Hard grouped dual-year bar chart
        if source.get("is_grouped") and "series_b" in source:
            vals_b = source["series_b"]
            choice = rng.choice(["max_diff_cat", "count_higher", "net_diff", "total_b"])
            if choice == "max_diff_cat":
                diffs = [abs(b - a) for a, b in zip(vals, vals_b)]
                return {
                    "question": "Which category has the largest absolute difference between 2025 and 2026?",
                    "answer_type": "text",
                    "question_type": "comparison",
                    "expected_answer": cats[diffs.index(max(diffs))],
                }
            if choice == "count_higher":
                cnt = sum(1 for a, b in zip(vals, vals_b) if b > a)
                return {
                    "question": "How many categories had strictly higher sales in 2026 than in 2025?",
                    "answer_type": "numeric",
                    "question_type": "counting",
                    "expected_answer": str(cnt),
                }
            if choice == "net_diff":
                net = sum(vals_b) - sum(vals)
                return {
                    "question": "What is the net total difference (2026 sum minus 2025 sum) across all categories?",
                    "answer_type": "numeric",
                    "question_type": "numerical",
                    "expected_answer": str(net),
                }
            return {
                "question": "What is the total 2026 sales across all categories?",
                "answer_type": "numeric",
                "question_type": "numerical",
                "expected_answer": str(sum(vals_b)),
            }

        # Expert diverging +/- bar chart
        if source.get("is_diverging"):
            choice = rng.choice(["neg_count", "net_sum", "span"])
            if choice == "neg_count":
                return {
                    "question": "How many categories have a negative net variance (below 0)?",
                    "answer_type": "numeric",
                    "question_type": "counting",
                    "expected_answer": str(sum(1 for v in vals if v < 0)),
                }
            if choice == "net_sum":
                return {
                    "question": "What is the net sum of all categories combined (positive minus negative)?",
                    "answer_type": "numeric",
                    "question_type": "multi_hop",
                    "expected_answer": str(sum(vals)),
                }
            return {
                "question": "What is the difference between the highest positive bar and the lowest negative bar?",
                "answer_type": "numeric",
                "question_type": "comparison",
                "expected_answer": str(max(vals) - min(vals)),
            }

        # Standard easy / medium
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

        if source.get("is_donut") and "raw_counts" in source:
            raw = source["raw_counts"]
            total_raw = sum(raw)
            choice = rng.choice(["total_raw", "calc_pct", "top_two_pct", "second_largest"])
            if choice == "total_raw":
                return {
                    "question": "What is the total unit count across all segments in the donut chart?",
                    "answer_type": "numeric",
                    "question_type": "numerical",
                    "expected_answer": str(total_raw),
                }
            if choice == "calc_pct":
                seg = rng.choice(labels)
                idx = labels.index(seg)
                pct = round(raw[idx] / total_raw * 100, 1)
                return {
                    "question": f"What percentage share of the total does {seg} represent (rounded to 1 decimal place)?",
                    "answer_type": "numeric",
                    "question_type": "multi_hop",
                    "expected_answer": str(pct),
                }
            if choice == "top_two_pct":
                top2 = sorted([round(r / total_raw * 100, 1) for r in raw], reverse=True)[:2]
                return {
                    "question": "What is the combined percentage share of the two largest segments?",
                    "answer_type": "numeric",
                    "question_type": "multi_hop",
                    "expected_answer": str(round(sum(top2), 1)),
                }
            order = sorted(range(len(raw)), key=lambda idx: raw[idx], reverse=True)
            return {
                "question": "Which segment has the second largest share?",
                "answer_type": "text",
                "question_type": "identification",
                "expected_answer": labels[order[1]],
            }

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

        if source.get("is_dual_axis") and len(series_list) >= 4:
            target = rng.choice(series_list[2:])  # Right-axis series
            period_idx = rng.randint(0, len(x_values) - 1)
            choice = rng.choice(["right_val", "right_range"])
            if choice == "right_val":
                return {
                    "question": f"What is the value of {target['name']} (read from the right y-axis) at time period {x_values[period_idx]}?",
                    "answer_type": "numeric",
                    "question_type": "multi_hop",
                    "expected_answer": str(target["values"][period_idx]),
                }
            return {
                "question": f"Using the right y-axis, what is the difference between the maximum and minimum values of {target['name']}?",
                "answer_type": "numeric",
                "question_type": "comparison",
                "expected_answer": str(max(target["values"]) - min(target["values"])),
            }

        if difficulty == "hard" and len(series_list) >= 2:
            a_vals = series_list[0]["values"]
            b_vals = series_list[1]["values"]
            choice = rng.choice(["gt_count", "max_gap_period", "steepest_gain"])
            if choice == "gt_count":
                cnt = sum(1 for a, b in zip(a_vals, b_vals) if a > b)
                return {
                    "question": "At how many time periods is Series A strictly greater than Series B?",
                    "answer_type": "numeric",
                    "question_type": "counting",
                    "expected_answer": str(cnt),
                }
            if choice == "max_gap_period":
                gaps = [abs(a - b) for a, b in zip(a_vals, b_vals)]
                period = x_values[gaps.index(max(gaps))]
                return {
                    "question": "At which time period is the absolute difference between Series A and Series B largest?",
                    "answer_type": "numeric",
                    "question_type": "comparison",
                    "expected_answer": str(period),
                }
            gains = [s["values"][-1] - s["values"][0] for s in series_list]
            best_series = series_list[gains.index(max(gains))]["name"]
            return {
                "question": "Which series has the largest net increase from time period 1 to the final time period?",
                "answer_type": "text",
                "question_type": "trend",
                "expected_answer": best_series,
            }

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

        if difficulty == "expert" and shapes and "filled" in shapes[0]:
            choice = rng.choice(["hollow_count", "filled_color_vertices"])
            if choice == "hollow_count":
                cnt = sum(1 for s in shapes if not s.get("filled", True))
                return {
                    "question": "How many hollow (unfilled outline) shapes are shown in the image?",
                    "answer_type": "numeric",
                    "question_type": "counting",
                    "expected_answer": str(cnt),
                }
            filled_colors = [s["color"] for s in shapes if s.get("filled", True)]
            target_color = rng.choice(filled_colors) if filled_colors else shapes[0]["color"]
            verts = sum(s.get("vertices", 0) for s in shapes if s.get("filled", True) and s["color"] == target_color)
            return {
                "question": f"What is the total number of vertices (corners) across all filled {target_color} shapes? (Circles count as 0)",
                "answer_type": "numeric",
                "question_type": "multi_hop",
                "expected_answer": str(verts),
            }

        if difficulty == "hard" and shapes and "vertices" in shapes[0]:
            choice = rng.choice(["color_vertices", "four_plus_sides"])
            if choice == "color_vertices":
                colors_present = list({s["color"] for s in shapes})
                target_color = rng.choice(colors_present)
                verts = sum(s.get("vertices", 0) for s in shapes if s["color"] == target_color)
                return {
                    "question": f"What is the total number of vertices (corners) across all {target_color} shapes? (Circles count as 0)",
                    "answer_type": "numeric",
                    "question_type": "multi_hop",
                    "expected_answer": str(verts),
                }
            cnt = sum(1 for s in shapes if s.get("vertices", 0) >= 4)
            return {
                "question": "How many shapes have 4 or more sides (squares, rectangles, pentagons, or hexagons)?",
                "answer_type": "numeric",
                "question_type": "counting",
                "expected_answer": str(cnt),
            }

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
            "answer_type": "text" if q_type in ("identification", "comparison") else "numeric",
            "question_type": q_type,
            "expected_answer": answer,
        }

    # ------------------------------------------------------------------
    # Visual pattern
    # ------------------------------------------------------------------
    def _pattern_question(
        self, source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        if source.get("missing_dots") is not None and rng.random() < 0.55:
            return {
                "question": "Deduce the row/column rule for the white dots. How many white dots belong inside the missing cell (?)?",
                "answer_type": "numeric",
                "question_type": "multi_hop",
                "expected_answer": str(source["missing_dots"]),
            }

        allowed = self.diff_mgr.get_question_types(difficulty)
        q_type = rng.choice(allowed)

        if q_type == "identification" or q_type not in allowed or difficulty in ("hard", "expert"):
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

    # ------------------------------------------------------------------
    # Water Image
    # ------------------------------------------------------------------
    @staticmethod
    def _water_image_question(
        source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        subtype = source.get("subtype", "code")
        if subtype == "clock":
            return {
                "question": "The analog clock shown is a vertical water reflection (top-to-bottom flip). What is the true time on the original clock (HH:MM)?",
                "answer_type": "text",
                "question_type": "identification",
                "expected_answer": source["true_time"],
            }
        if subtype == "grid":
            row_num = source["target_row"]
            return {
                "question": f"The 4x4 grid shown is vertically flipped (water reflection). After reversing the vertical flip, read Row {row_num} from left to right as a 4-character string.",
                "answer_type": "text",
                "question_type": "multi_hop",
                "expected_answer": source["row_code"],
            }
        if subtype == "grid_diag":
            return {
                "question": "The 4x4 grid shown is vertically flipped (water reflection). After reversing the vertical flip, read the main diagonal (top-left to bottom-right) as a 4-character string.",
                "answer_type": "text",
                "question_type": "multi_hop",
                "expected_answer": source["diag_code"],
            }
        return {
            "question": "The alphanumeric code shown is a vertical water reflection (top-to-bottom flip). What is the original un-reflected code?",
            "answer_type": "text",
            "question_type": "identification",
            "expected_answer": source["original_code"],
        }

    # ------------------------------------------------------------------
    # Mirror Image
    # ------------------------------------------------------------------
    @staticmethod
    def _mirror_image_question(
        source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        subtype = source.get("subtype", "code")
        if subtype == "arithmetic":
            return {
                "question": "The arithmetic expression shown is horizontally mirrored (left-to-right flip). Un-mirror it and compute the exact numeric result.",
                "answer_type": "numeric",
                "question_type": "numerical",
                "expected_answer": str(source["result"]),
            }
        if subtype == "clock":
            return {
                "question": "The analog clock shown is seen in a vertical mirror (left-to-right flip). What is the true time on the original clock (HH:MM)?",
                "answer_type": "text",
                "question_type": "identification",
                "expected_answer": source["true_time"],
            }
        if subtype == "grid":
            row_num = source["target_row"]
            return {
                "question": f"The 4x4 grid shown is horizontally mirrored (left-to-right flip). After reversing the mirror flip, read Row {row_num} from left to right as a 4-character string.",
                "answer_type": "text",
                "question_type": "multi_hop",
                "expected_answer": source["row_code"],
            }
        return {
            "question": "The alphanumeric code shown is a horizontal mirror reflection (left-to-right flip). What is the original un-mirrored code?",
            "answer_type": "text",
            "question_type": "identification",
            "expected_answer": source["original_code"],
        }

    # ------------------------------------------------------------------
    # Encoded Data
    # ------------------------------------------------------------------
    @staticmethod
    def _encoded_data_question(
        source: dict[str, Any], difficulty: str, rng: random.Random,
    ) -> dict[str, Any]:
        subtype = source.get("subtype", "cipher_sum")
        if subtype == "cipher_sum":
            return {
                "question": "Using the shape-to-number key at the top, decode every cell in the grid and compute the total sum.",
                "answer_type": "numeric",
                "question_type": "numerical",
                "expected_answer": str(source["total_sum"]),
            }
        if subtype == "binary_max":
            return {
                "question": "Decode each category's 4-bit binary column (top bit = 8, bottom bit = 1; filled teal = 1, white = 0). Which category has the highest value?",
                "answer_type": "text",
                "question_type": "identification",
                "expected_answer": source["max_category"],
            }
        if subtype == "binary_calc":
            if rng.random() < 0.5:
                return {
                    "question": "Decode all 5-bit binary columns (top bit = 16, bottom bit = 1; filled = 1, white = 0). What is the sum of the two highest decoded values?",
                    "answer_type": "numeric",
                    "question_type": "multi_hop",
                    "expected_answer": str(source["top_two_sum"]),
                }
            return {
                "question": "Decode all 5-bit binary columns (top bit = 16, bottom bit = 1; filled = 1, white = 0). What is the difference between the highest and lowest decoded values?",
                "answer_type": "numeric",
                "question_type": "comparison",
                "expected_answer": str(source["range_diff"]),
            }
        # dual_cipher
        if rng.random() < 0.5:
            r_num = source["target_row"]
            return {
                "question": f"Using the shape base values and color multipliers in the key, compute the net sum of Row {r_num} (R{r_num}).",
                "answer_type": "numeric",
                "question_type": "multi_hop",
                "expected_answer": str(source["row_sum"]),
            }
        return {
            "question": "Using the shape base values and color multipliers in the key, compute the net sum of the main diagonal (R1 Col 1 to R4 Col 4).",
            "answer_type": "numeric",
            "question_type": "multi_hop",
            "expected_answer": str(source["diag_sum"]),
        }
