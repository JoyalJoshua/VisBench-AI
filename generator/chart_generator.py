"""
VisBench AI — Chart generator.

Generates bar, pie, and line charts from synthetic data with configurable
difficulty levels.  Every output is deterministic for a given seed.
"""

from __future__ import annotations

import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import GENERATED_DIR, GENERATOR_VERSION


# High-contrast, colorblind-friendly chart palette (no violet/lavender)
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
        np_rng = np.random.RandomState(seed)

        # Difficulty-driven parameters
        if difficulty == "easy":
            n_cats = rng.randint(3, 5)
            value_range = (20, 200)
        elif difficulty == "medium":
            n_cats = rng.randint(5, 8)
            value_range = (50, 200)
        else:  # hard
            n_cats = rng.randint(8, 12)
            value_range = (80, 200)

        pool = rng.choice(_CATEGORY_POOLS)
        categories = rng.sample(pool, min(n_cats, len(pool)))
        values = [rng.randint(*value_range) for _ in categories]

        # For easy, ensure a clear winner
        if difficulty == "easy":
            max_idx = values.index(max(values))
            values[max_idx] = max(values) + rng.randint(20, 60)

        task_id = f"VB-{seed:05d}-BAR"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        bar_colors = [_COLORS[i % len(_COLORS)] for i in range(len(categories))]
        bars = ax.bar(categories, values, color=bar_colors, edgecolor="white", linewidth=0.5)
        ax.bar_label(bars, padding=4, fontsize=9, fontweight="bold", color="#141414")
        ax.set_ylim(0, max(values) * 1.16)
        ax.set_title("Sales Analysis", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Categories", fontsize=11)
        ax.set_ylabel("Sales", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", rotation=45 if n_cats > 6 else 0)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)

        return {
            "task_id": task_id,
            "category": "bar_chart",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": {
                "categories": categories,
                "values": values,
                "title": "Sales Analysis",
                "x_label": "Categories",
                "y_label": "Sales",
            },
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
        else:
            n_segments = rng.randint(7, 8)

        pool = rng.choice(_CATEGORY_POOLS)
        labels = rng.sample(pool, min(n_segments, len(pool)))

        # Generate raw values then convert to percentages
        raw = [rng.randint(10, 100) for _ in labels]
        if difficulty == "easy":
            # Make one segment dominant
            max_idx = raw.index(max(raw))
            raw[max_idx] = sum(raw)
        total = sum(raw)
        values = [round(v / total * 100, 1) for v in raw]
        # Adjust rounding so they sum to 100
        diff = round(100 - sum(values), 1)
        values[0] = round(values[0] + diff, 1)

        task_id = f"VB-{seed:05d}-PIE"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        colors = [_COLORS[i % len(_COLORS)] for i in range(len(labels))]
        wedges, texts, autotexts = ax.pie(
            values, labels=labels, colors=colors, autopct="%1.1f%%",
            startangle=90, pctdistance=0.72, labeldistance=1.08,
        )
        for t in autotexts:
            t.set_fontsize(9)
            t.set_fontweight("bold")
            t.set_color("white")
        ax.set_title("Distribution Analysis", fontsize=14, fontweight="bold", pad=16)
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
                "title": "Distribution Analysis",
            },
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }

    # ------------------------------------------------------------------
    # Line chart
    # ------------------------------------------------------------------
    def generate_line_chart(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)
        np_rng = np.random.RandomState(seed)

        n_points = rng.randint(6, 12)
        x_values = list(range(1, n_points + 1))

        if difficulty == "easy":
            n_series = 1
        elif difficulty == "medium":
            n_series = 2
        else:
            n_series = rng.randint(3, 4)

        series_names = [f"Series {chr(65 + i)}" for i in range(n_series)]
        series_data = []
        for i in range(n_series):
            base = rng.randint(20, 80)
            trend = rng.choice([-1, 0, 1]) * rng.uniform(1, 5)
            vals = [round(base + trend * x + rng.uniform(-10, 10), 1) for x in x_values]
            series_data.append({"name": series_names[i], "values": vals})

        task_id = f"VB-{seed:05d}-LINE"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(9.5, 5.4))
        for i, s in enumerate(series_data):
            color = _COLORS[i % len(_COLORS)]
            ax.plot(
                x_values, s["values"],
                marker="o", color=color,
                label=s["name"], linewidth=2.2, markersize=6,
            )
            if n_series <= 2:
                y_offset = 6 if i == 0 else -12
                for xv, yv in zip(x_values, s["values"]):
                    ax.annotate(
                        f"{yv:.1f}",
                        (xv, yv),
                        textcoords="offset points",
                        xytext=(0, y_offset),
                        ha="center",
                        fontsize=8,
                        color=color,
                        fontweight="bold",
                    )

        ax.set_xticks(x_values)
        ax.set_title("Trend Analysis", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Time Period", fontsize=11)
        ax.set_ylabel("Value", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.3)
        if n_series > 1:
            ax.legend(framealpha=0.9)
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
            },
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }
