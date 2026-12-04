"""
VisBench AI — Chart generator.

Generates bar, pie, and line charts from synthetic data with escalating
complexity across easy, medium, hard, and expert tiers. Every output is
deterministic for a given seed.
"""

from __future__ import annotations

import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from config import GENERATED_DIR, GENERATOR_VERSION

# High-contrast palette (no violet/lavender)
_COLORS = [
    "#0f5257", "#2563eb", "#ea580c", "#16a34a", "#db2777",
    "#0284c7", "#ca8a04", "#0d9488", "#e11d48", "#475569",
    "#65a30d", "#b45309",
]

_CATEGORY_POOLS = [
    ["Electronics", "Clothing", "Furniture", "Books", "Toys", "Sports",
     "Automotive", "Garden", "Health", "Food", "Beverages", "Office"],
    ["Q1", "Q2", "Q3", "Q4", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"],
    ["Region A", "Region B", "Region C", "Region D", "Region E", "Region F",
     "Region G", "Region H", "Region I", "Region J", "Region K", "Region L"],
]


class ChartGenerator:
    """Generate synthetic chart images with known source data."""

    def __init__(self, output_dir: str | None = None) -> None:
        self.output_dir = output_dir or str(GENERATED_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Bar chart
    # ------------------------------------------------------------------
    def generate_bar_chart(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)

        if difficulty == "easy":
            n_cats = rng.randint(3, 5)
            value_range = (20, 200)
        elif difficulty == "medium":
            n_cats = rng.randint(5, 8)
            value_range = (50, 200)
        elif difficulty == "hard":
            n_cats = rng.randint(8, 10)
            value_range = (40, 200)
        else:  # expert
            n_cats = rng.randint(8, 12)
            value_range = (-120, 180)

        pool = rng.choice(_CATEGORY_POOLS)
        categories = rng.sample(pool, min(n_cats, len(pool)))

        if difficulty in ("hard", "expert"):
            # Multiples of 5 so exact grid reading is possible without bar labels
            step_choices = list(range(value_range[0], value_range[1] + 1, 5))
            values = [rng.choice(step_choices) for _ in categories]
            if difficulty == "expert" and all(v >= 0 for v in values):
                values[0] = -rng.choice([35, 55, 75, 95])
        else:
            values = [rng.randint(*value_range) for _ in categories]

        if difficulty == "easy":
            max_idx = values.index(max(values))
            values[max_idx] = max(values) + rng.randint(20, 60)

        series_b: list[int] | None = None
        if difficulty == "hard":
            step_choices = list(range(40, 201, 5))
            series_b = [rng.choice(step_choices) for _ in categories]

        task_id = f"VB-{seed:05d}-BAR"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(9.2, 5.4))

        if difficulty == "hard" and series_b is not None:
            x = np.arange(len(categories))
            width = 0.38
            ax.bar(x - width / 2, values, width, label="2025", color="#0f5257", edgecolor="white")
            ax.bar(x + width / 2, series_b, width, label="2026", color="#ea580c", edgecolor="white")
            ax.set_xticks(x)
            ax.set_xticklabels(categories, rotation=35, ha="right")
            ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
            ax.grid(axis="y", which="major", alpha=0.45)
            ax.grid(axis="y", which="minor", alpha=0.18, linestyle=":")
            ax.legend(framealpha=0.95)
            ax.set_title("Multi-Year Sales Comparison (No Direct Labels)", fontsize=13, fontweight="bold", pad=12)
        elif difficulty == "expert":
            bar_colors = ["#0f5257" if v >= 0 else "#dc2626" for v in values]
            ax.bar(categories, values, color=bar_colors, edgecolor="#141414", linewidth=0.6)
            ax.axhline(0, color="#141414", linewidth=1.2)
            ax.yaxis.set_major_locator(ticker.MultipleLocator(25))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
            ax.grid(axis="y", which="major", alpha=0.45)
            ax.grid(axis="y", which="minor", alpha=0.18, linestyle=":")
            ax.tick_params(axis="x", rotation=40)
            ax.set_title("Net Variance Analysis (Positive / Negative)", fontsize=13, fontweight="bold", pad=12)
        else:
            bar_colors = [_COLORS[i % len(_COLORS)] for i in range(len(categories))]
            bars = ax.bar(categories, values, color=bar_colors, edgecolor="white", linewidth=0.5)
            if difficulty == "easy":
                ax.bar_label(bars, padding=4, fontsize=9, fontweight="bold", color="#141414")
                ax.set_ylim(0, max(values) * 1.16)
            else:
                ax.yaxis.set_major_locator(ticker.MultipleLocator(25))
                ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
                ax.grid(axis="y", which="minor", alpha=0.18, linestyle=":")
            ax.tick_params(axis="x", rotation=45 if n_cats > 6 else 0)
            ax.grid(axis="y", which="major", alpha=0.35)
            ax.set_title("Sales Analysis", fontsize=14, fontweight="bold", pad=12)

        ax.set_xlabel("Categories", fontsize=11)
        ax.set_ylabel("Sales", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)

        source_data: dict[str, Any] = {
            "categories": categories,
            "values": values,
            "title": "Sales Analysis",
            "x_label": "Categories",
            "y_label": "Sales",
        }
        if series_b is not None:
            source_data["series_b"] = series_b
            source_data["is_grouped"] = True
        if difficulty == "expert":
            source_data["is_diverging"] = True

        return {
            "task_id": task_id,
            "category": "bar_chart",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": source_data,
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }

    # ------------------------------------------------------------------
    # Pie chart
    # ------------------------------------------------------------------
    def generate_pie_chart(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)

        if difficulty == "easy":
            n_segments = rng.randint(3, 4)
        elif difficulty == "medium":
            n_segments = rng.randint(5, 6)
        elif difficulty == "hard":
            n_segments = rng.randint(7, 8)
        else:  # expert
            n_segments = rng.randint(8, 10)

        pool = rng.choice(_CATEGORY_POOLS)
        labels = rng.sample(pool, min(n_segments, len(pool)))

        if difficulty in ("hard", "expert"):
            # Raw integer counts whose total requires careful summation
            raw = [rng.randint(35, 195) for _ in labels]
        else:
            raw = [rng.randint(15, 100) for _ in labels]

        if difficulty == "easy":
            max_idx = raw.index(max(raw))
            raw[max_idx] = sum(raw)

        total = sum(raw)
        values = [round(v / total * 100, 1) for v in raw]
        diff = round(100 - sum(values), 1)
        values[0] = round(values[0] + diff, 1)

        task_id = f"VB-{seed:05d}-PIE"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(8.6, 6.8))
        colors = [_COLORS[i % len(_COLORS)] for i in range(len(labels))]

        if difficulty == "easy":
            wedges, texts, autotexts = ax.pie(
                values, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=90, pctdistance=0.72, labeldistance=1.08,
            )
            for t in autotexts:
                t.set_fontsize(9)
                t.set_fontweight("bold")
                t.set_color("white")
        elif difficulty == "medium":
            # Percentages on slices, category names ONLY in legend
            wedges, texts, autotexts = ax.pie(
                values, labels=None, colors=colors, autopct="%1.1f%%",
                startangle=90, pctdistance=0.75,
            )
            for t in autotexts:
                t.set_fontsize(9)
                t.set_fontweight("bold")
                t.set_color("white")
            ax.legend(wedges, labels, title="Segments", loc="center left", bbox_to_anchor=(1.0, 0.5))
        else:
            # Donut chart displaying RAW COUNTS instead of %; category names ONLY in legend
            def _make_raw_fmt(raw_vals: list[int]):
                idx_iter = iter(raw_vals)
                def _fmt(_pct: float) -> str:
                    return str(next(idx_iter))
                return _fmt

            wedges, texts, autotexts = ax.pie(
                raw, labels=None, colors=colors,
                autopct=_make_raw_fmt(raw),
                startangle=90, pctdistance=0.76,
                wedgeprops=dict(width=0.52, edgecolor="white", linewidth=1.8),
            )
            for t in autotexts:
                t.set_fontsize(9)
                t.set_fontweight("bold")
                t.set_color("#141414")
            ax.legend(wedges, labels, title="Segments", loc="center left", bbox_to_anchor=(1.0, 0.5))

        title = "Raw Unit Distribution (Compute % from Total)" if difficulty in ("hard", "expert") else "Distribution Analysis"
        ax.set_title(title, fontsize=13, fontweight="bold", pad=16)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)

        return {
            "task_id": task_id,
            "category": "pie_chart",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": {
                "labels": labels,
                "values": values,
                "raw_counts": raw,
                "total_count": total,
                "is_donut": difficulty in ("hard", "expert"),
                "title": title,
            },
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }

    # ------------------------------------------------------------------
    # Line chart
    # ------------------------------------------------------------------
    def generate_line_chart(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)

        n_points = rng.randint(6, 10) if difficulty != "expert" else rng.randint(8, 12)
        x_values = list(range(1, n_points + 1))

        if difficulty == "easy":
            n_series = 1
        elif difficulty == "medium":
            n_series = 2
        elif difficulty == "hard":
            n_series = rng.randint(3, 4)
        else:
            n_series = 4

        series_names = [f"Series {chr(65 + i)}" for i in range(n_series)]
        series_data = []
        for i in range(n_series):
            base = rng.randint(25, 85)
            trend = rng.choice([-1, 0, 1]) * rng.uniform(1.5, 5.5)
            if difficulty in ("hard", "expert"):
                # Clean multiples of 5 for exact grid reading without labels
                vals = [
                    int(round((base + trend * x + rng.uniform(-18, 18)) / 5.0) * 5)
                    for x in x_values
                ]
            else:
                vals = [round(base + trend * x + rng.uniform(-10, 10), 1) for x in x_values]
            series_data.append({"name": series_names[i], "values": vals})

        task_id = f"VB-{seed:05d}-LINE"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        styles = ["-", "--", "-.", ":"]
        markers = ["o", "s", "^", "D"]

        fig, ax = plt.subplots(figsize=(9.6, 5.6))

        if difficulty == "expert" and n_series >= 4:
            # Dual Y-Axis: Series A & B on Left Axis; Series C & D (scaled x10) on Right Axis
            for idx in (2, 3):
                series_data[idx]["values"] = [v * 10 for v in series_data[idx]["values"]]
                series_data[idx]["axis"] = "right"
            for idx in (0, 1):
                series_data[idx]["axis"] = "left"

            ax_right = ax.twinx()
            lines = []
            for i in (0, 1):
                ln, = ax.plot(
                    x_values, series_data[i]["values"],
                    linestyle=styles[i], marker=markers[i],
                    color=_COLORS[i], label=f"{series_data[i]['name']} (Left)",
                    linewidth=2.0, markersize=6,
                )
                lines.append(ln)
            for i in (2, 3):
                ln, = ax_right.plot(
                    x_values, series_data[i]["values"],
                    linestyle=styles[i], marker=markers[i],
                    color=_COLORS[i], label=f"{series_data[i]['name']} (Right)",
                    linewidth=2.0, markersize=6,
                )
                lines.append(ln)

            ax.set_ylabel("Left Scale (Series A, B)", fontsize=10, fontweight="bold")
            ax_right.set_ylabel("Right Scale (Series C, D)", fontsize=10, fontweight="bold")
            labels_legend = [l.get_label() for l in lines]
            ax.legend(lines, labels_legend, loc="upper left", framealpha=0.92, fontsize=9)
            ax.set_title("Dual-Axis Multi-Series Crossing Trends", fontsize=13, fontweight="bold", pad=12)
        else:
            for i, s in enumerate(series_data):
                color = _COLORS[i % len(_COLORS)]
                ax.plot(
                    x_values, s["values"],
                    linestyle=styles[i % len(styles)],
                    marker=markers[i % len(markers)],
                    color=color,
                    label=s["name"], linewidth=2.1, markersize=6,
                )
                if difficulty == "easy":
                    for xv, yv in zip(x_values, s["values"]):
                        ax.annotate(
                            f"{yv:.1f}",
                            (xv, yv),
                            textcoords="offset points",
                            xytext=(0, 7),
                            ha="center",
                            fontsize=8,
                            color=color,
                            fontweight="bold",
                        )

            ax.set_ylabel("Value", fontsize=11)
            if n_series > 1:
                ax.legend(framealpha=0.92)
            ax.set_title("Trend Analysis", fontsize=14, fontweight="bold", pad=12)

        ax.set_xticks(x_values)
        ax.set_xlabel("Time Period", fontsize=11)
        ax.spines["top"].set_visible(False)
        if difficulty != "expert":
            ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.35)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)

        return {
            "task_id": task_id,
            "category": "line_chart",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": {
                "x_values": x_values,
                "series": series_data,
                "title": "Trend Analysis",
                "x_label": "Time Period",
                "y_label": "Value",
                "is_dual_axis": difficulty == "expert",
            },
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }
