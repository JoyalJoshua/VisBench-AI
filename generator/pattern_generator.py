"""
VisBench AI — Pattern generator.

Creates visual patterns with escalating rule complexity:
  - easy: 1D repeating sequence
  - medium: 2D diagonal-shift grid
  - hard: 2D Latin-square color+symbol grid (each row & column has every item once)
  - expert: 2D dual-rule Latin-square (color + inner dot count progression)
"""

from __future__ import annotations

import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import GENERATED_DIR, GENERATOR_VERSION

_PATTERN_COLORS = {
    "red": "#ef4444",
    "blue": "#3b82f6",
    "green": "#22c55e",
    "yellow": "#eab308",
    "orange": "#f97316",
    "teal": "#0f5257",
}


class PatternGenerator:
    """Generate visual pattern images with a missing element."""

    def __init__(self, output_dir: str | None = None) -> None:
        self.output_dir = output_dir or str(GENERATED_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_pattern(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)
        color_names = list(_PATTERN_COLORS.keys())

        dot_counts: list[int] | None = None

        if difficulty == "easy":
            rows, cols = 1, rng.randint(6, 8)
            n_colors = 2
            palette = rng.sample(color_names, n_colors)
            pattern_unit = [rng.choice(palette) for _ in range(2)]
            if len(set(pattern_unit)) == 1:
                pattern_unit[1] = [c for c in palette if c != pattern_unit[0]][0]
            full_pattern = [pattern_unit[i % len(pattern_unit)] for i in range(rows * cols)]
        elif difficulty == "medium":
            rows, cols = rng.randint(3, 4), rng.randint(4, 5)
            n_colors = 3
            palette = rng.sample(color_names, n_colors)
            # 2D diagonal modular shift rule
            full_pattern = [
                palette[(r + c) % n_colors]
                for r in range(rows)
                for c in range(cols)
            ]
        elif difficulty == "hard":
            # 4x4 or 5x5 True Latin Square
            size = rng.choice([4, 5])
            rows, cols = size, size
            palette = rng.sample(color_names, size)
            row_perm = list(range(size))
            col_perm = list(range(size))
            rng.shuffle(row_perm)
            rng.shuffle(col_perm)
            full_pattern = [
                palette[(row_perm[r] + col_perm[c]) % size]
                for r in range(rows)
                for c in range(cols)
            ]
        else:  # expert
            # 4x4 Dual-rule Latin Square: color + inner dot count (1..4)
            size = 4
            rows, cols = size, size
            palette = rng.sample(color_names, size)
            row_perm = list(range(size))
            col_perm = list(range(size))
            rng.shuffle(row_perm)
            rng.shuffle(col_perm)
            full_pattern = [
                palette[(row_perm[r] + col_perm[c]) % size]
                for r in range(rows)
                for c in range(cols)
            ]
            dot_counts = [
                ((r * 2 + c) % size) + 1
                for r in range(rows)
                for c in range(cols)
            ]

        total_cells = rows * cols
        missing_index = rng.randint(0, total_cells - 1)
        missing_value = full_pattern[missing_index]
        missing_dots = dot_counts[missing_index] if dot_counts is not None else None

        display_pattern = list(full_pattern)
        display_pattern[missing_index] = "?"

        task_id = f"VB-{seed:05d}-PAT"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(max(cols * 1.25, 5.2), max(rows * 1.25, 3.2)))
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(-0.5, rows - 0.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()

        for idx in range(total_cells):
            r, c = divmod(idx, cols)
            if idx == missing_index:
                ax.add_patch(plt.Rectangle(
                    (c - 0.45, r - 0.45), 0.9, 0.9,
                    facecolor="#f1f5f9", edgecolor="#141414",
                    linewidth=2, linestyle="--",
                ))
                ax.text(
                    c, r, "?", ha="center", va="center", fontsize=22,
                    fontweight="bold", color="#141414",
                )
            else:
                color_hex = _PATTERN_COLORS.get(display_pattern[idx], "#cbd5e1")
                ax.add_patch(plt.Rectangle(
                    (c - 0.45, r - 0.45), 0.9, 0.9,
                    facecolor=color_hex, edgecolor="white", linewidth=1.6,
                ))
                if dot_counts is not None:
                    n_dots = dot_counts[idx]
                    offsets = {
                        1: [(0, 0)],
                        2: [(-0.15, 0), (0.15, 0)],
                        3: [(-0.18, 0.14), (0.18, 0.14), (0, -0.16)],
                        4: [(-0.16, -0.16), (0.16, -0.16), (-0.16, 0.16), (0.16, 0.16)],
                    }[n_dots]
                    for dx, dy in offsets:
                        ax.add_patch(plt.Circle((c + dx, r + dy), 0.08, facecolor="white", edgecolor="#141414", linewidth=1))

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        title = (
            "Dual-Rule Pattern Matrix (Deduce Color & Dot Rule for ?)"
            if difficulty == "expert"
            else ("Latin-Square Pattern — Deduce the Missing Cell (?)" if difficulty == "hard" else "Visual Pattern — Find the Missing Element")
        )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)

        source_data: dict[str, Any] = {
            "pattern": full_pattern,
            "display_pattern": display_pattern,
            "missing_index": missing_index,
            "missing_value": missing_value,
            "grid_size": [rows, cols],
            "palette": palette,
        }
        if dot_counts is not None:
            source_data["dot_counts"] = dot_counts
            source_data["missing_dots"] = missing_dots

        return {
            "task_id": task_id,
            "category": "visual_pattern",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": source_data,
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }
