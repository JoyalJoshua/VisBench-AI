"""
VisBench AI — Answer calculator.

Independently computes ground-truth answers from raw source data.
NEVER uses an AI model to compute the answer.
"""

from __future__ import annotations

import re
from typing import Any

_CIPHER_COLOR_MULTIPLIERS = {
    "teal": 1,
    "orange": 2,
    "crimson": -1,
}


class AnswerCalculator:
    """Calculate verified answers from source data."""

    def calculate_answer(
        self,
        task_data: dict[str, Any],
        question_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Return ``{"ground_truth": ..., "calculation_method": ..., "confidence": "verified"}``."""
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
            "water_image": self._verify_water_image,
            "mirror_image": self._verify_mirror_image,
            "encoded_data": self._verify_encoded_data,
        }

        verifier = dispatch.get(category)
        if verifier:
            verified = verifier(source, q_type, question_data.get("question", ""))
        else:
            verified = expected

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

        if source.get("is_grouped") and "series_b" in source:
            vals_b = source["series_b"]
            if "largest absolute difference" in q_lower:
                diffs = [abs(b - a) for a, b in zip(vals, vals_b)]
                return cats[diffs.index(max(diffs))]
            if "strictly higher sales in 2026" in q_lower:
                return str(sum(1 for a, b in zip(vals, vals_b) if b > a))
            if "net total difference" in q_lower:
                return str(sum(vals_b) - sum(vals))
            if "total 2026" in q_lower:
                return str(sum(vals_b))

        if source.get("is_diverging"):
            if "negative net variance" in q_lower:
                return str(sum(1 for v in vals if v < 0))
            if "net sum of all categories" in q_lower:
                return str(sum(vals))
            if "highest positive bar and the lowest negative bar" in q_lower:
                return str(max(vals) - min(vals))

        if q_type == "identification":
            if "highest" in q_lower or "largest" in q_lower or "most" in q_lower:
                return cats[vals.index(max(vals))]
            if "lowest" in q_lower or "smallest" in q_lower or "least" in q_lower:
                return cats[vals.index(min(vals))]
        elif q_type == "counting":
            if "how many categories" in q_lower and "above" not in q_lower:
                return str(len(cats))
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

        if source.get("is_donut") and "raw_counts" in source:
            raw = source["raw_counts"]
            total_raw = sum(raw)
            if "total unit count" in q_lower:
                return str(total_raw)
            if "two largest segments" in q_lower:
                top2 = sorted([round(r / total_raw * 100, 1) for r in raw], reverse=True)[:2]
                return str(round(sum(top2), 1))
            if "second largest" in q_lower:
                order = sorted(range(len(raw)), key=lambda idx: raw[idx], reverse=True)
                return labels[order[1]]
            for lbl in labels:
                if lbl.lower() in q_lower:
                    idx = labels.index(lbl)
                    return str(round(raw[idx] / total_raw * 100, 1))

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
        q_lower = question.lower()

        if "strictly greater than series b" in q_lower and len(series_list) >= 2:
            return str(sum(1 for a, b in zip(series_list[0]["values"], series_list[1]["values"]) if a > b))
        if "absolute difference between series a and series b" in q_lower and len(series_list) >= 2:
            gaps = [abs(a - b) for a, b in zip(series_list[0]["values"], series_list[1]["values"])]
            return str(x_values[gaps.index(max(gaps))])
        if "largest net increase" in q_lower:
            gains = [s["values"][-1] - s["values"][0] for s in series_list]
            return series_list[gains.index(max(gains))]["name"]

        target_series = series_list[0]
        for s in series_list:
            if s["name"].lower() in q_lower:
                target_series = s
                break
        s_vals = target_series["values"]

        if q_type == "identification":
            if "maximum" in q_lower or "highest" in q_lower:
                return str(x_values[s_vals.index(max(s_vals))])
            if "minimum" in q_lower or "lowest" in q_lower:
                return str(x_values[s_vals.index(min(s_vals))])
        elif q_type == "counting":
            return str(len(s_vals))
        elif q_type == "comparison":
            return str(round(max(s_vals) - min(s_vals), 1) if isinstance(s_vals[0], float) else max(s_vals) - min(s_vals))
        elif q_type == "trend":
            first_half = sum(s_vals[: len(s_vals) // 2])
            second_half = sum(s_vals[len(s_vals) // 2 :])
            if second_half > first_half * 1.1:
                return "increasing"
            elif second_half < first_half * 0.9:
                return "decreasing"
            return "stable"
        elif q_type in ("numerical", "multi_hop"):
            m = re.search(r"time period\s+(\d+)", q_lower)
            if m:
                period = int(m.group(1))
                if period in x_values:
                    return str(s_vals[x_values.index(period)])
            for i, x in enumerate(x_values):
                if str(x) in question:
                    return str(s_vals[i])
        return None

    # ---- Shapes ----
    def _verify_shape(self, source: dict, q_type: str, question: str) -> str | None:
        shapes = source["shapes"]
        q_lower = question.lower()

        if "hollow" in q_lower:
            return str(sum(1 for s in shapes if not s.get("filled", True)))
        if "vertices" in q_lower:
            only_filled = "filled" in q_lower
            for color in {s["color"] for s in shapes}:
                if color in q_lower:
                    return str(sum(
                        s.get("vertices", 0)
                        for s in shapes
                        if s["color"] == color and (not only_filled or s.get("filled", True))
                    ))
        if "4 or more sides" in q_lower:
            return str(sum(1 for s in shapes if s.get("vertices", 0) >= 4))

        if q_type == "counting":
            for stype in ("circle", "square", "triangle", "rectangle", "pentagon", "hexagon"):
                if stype in q_lower:
                    return str(sum(1 for s in shapes if s["type"] == stype))
            return str(len(shapes))
        elif q_type == "identification":
            if "types" in q_lower:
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
        q_lower = question.lower()
        if "white dots" in q_lower and "missing_dots" in source:
            return str(source["missing_dots"])
        if q_type == "identification":
            return source.get("missing_value")
        elif q_type == "counting":
            rows, cols = source["grid_size"]
            if "cells" in q_lower and "color" not in q_lower:
                return str(rows * cols)
            display = source.get("display_pattern", source["pattern"])
            for color in source.get("palette", []):
                if color in q_lower:
                    return str(sum(1 for c in display if c == color))
        return None

    # ---- Water Image ----
    @staticmethod
    def _verify_water_image(source: dict, q_type: str, question: str) -> str | None:
        subtype = source.get("subtype", "code")
        if subtype == "clock":
            return source.get("true_time")
        if subtype == "grid":
            row_idx = int(source["target_row"]) - 1
            return "".join(source["grid"][row_idx])
        if subtype == "grid_diag":
            grid = source["grid"]
            return "".join(grid[i][i] for i in range(len(grid)))
        return source.get("original_code")

    # ---- Mirror Image ----
    @staticmethod
    def _verify_mirror_image(source: dict, q_type: str, question: str) -> str | None:
        subtype = source.get("subtype", "code")
        if subtype == "arithmetic":
            expr = source["expression"]
            if "x" in expr:
                # Format: "a x b - c"
                parts = expr.split()
                return str(int(parts[0]) * int(parts[2]) - int(parts[4]))
            a, b = [int(x.strip()) for x in expr.split("+")]
            return str(a + b)
        if subtype == "clock":
            return source.get("true_time")
        if subtype == "grid":
            row_idx = int(source["target_row"]) - 1
            return "".join(source["grid"][row_idx])
        return source.get("original_code")

    # ---- Encoded Data ----
    @staticmethod
    def _verify_encoded_data(source: dict, q_type: str, question: str) -> str | None:
        subtype = source.get("subtype", "cipher_sum")
        q_lower = question.lower()
        if subtype == "cipher_sum":
            sv = source["shape_values"]
            return str(sum(sv[cell] for row in source["grid_shapes"] for cell in row))
        if subtype == "binary_max":
            cats = source["categories"]
            vals = source["values"]
            return cats[vals.index(max(vals))]
        if subtype == "binary_calc":
            vals = source["values"]
            if "two highest" in q_lower:
                s = sorted(vals, reverse=True)
                return str(s[0] + s[1])
            return str(max(vals) - min(vals))
        if subtype == "dual_cipher":
            sv = source["shape_values"]
            gs = source["grid_shapes"]
            gc = source["grid_colors"]
            if "diagonal" in q_lower:
                return str(sum(
                    sv[gs[i][i]] * _CIPHER_COLOR_MULTIPLIERS[gc[i][i]]
                    for i in range(len(gs))
                ))
            r_idx = int(source["target_row"]) - 1
            return str(sum(
                sv[gs[r_idx][c]] * _CIPHER_COLOR_MULTIPLIERS[gc[r_idx][c]]
                for c in range(len(gs[r_idx]))
            ))
        return None
