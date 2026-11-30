"""
VisBench AI — Pattern generator.

Creates visual patterns (colour grids) with a missing element for reasoning
tasks.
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

_PATTERN_COLORS = {
    "red": "#ef4444",
    "blue": "#3b82f6",
    "green": "#22c55e",
    "yellow": "#eab308",
    "purple": "#a855f7",
    "orange": "#f97316",
}


class PatternGenerator:
    """Generate visual pattern images with a missing element."""

    def __init__(self, output_dir: str | None = None) -> None:
        self.output_dir = output_dir or str(GENERATED_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_pattern(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)
        color_names = list(_PATTERN_COLORS.keys())

        if difficulty == "easy":
            # Simple repeating 1D sequence
            rows, cols = 1, rng.randint(6, 8)
            n_colors = 2
        elif difficulty == "medium":
            rows, cols = rng.randint(3, 4), rng.randint(4, 5)
            n_colors = 3
        else:
            rows, cols = rng.randint(4, 6), rng.randint(5, 7)
            n_colors = rng.randint(3, 5)

        palette = rng.sample(color_names, min(n_colors, len(color_names)))

        # Build a repeating pattern
        pattern_unit = [rng.choice(palette) for _ in range(min(n_colors, 3))]
        total_cells = rows * cols
        full_pattern = [pattern_unit[i % len(pattern_unit)] for i in range(total_cells)]

        # Pick a cell to hide
        missing_index = rng.randint(0, total_cells - 1)
        missing_value = full_pattern[missing_index]

        # Create the display grid with "?" in the missing cell
        display_pattern = list(full_pattern)
        display_pattern[missing_index] = "?"

        task_id = f"VB-{seed:05d}-PAT"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(max(cols * 1.2, 5), max(rows * 1.2, 3)))
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(-0.5, rows - 0.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()

        for idx in range(total_cells):
            r, c = divmod(idx, cols)
            if idx == missing_index:
                ax.add_patch(plt.Rectangle((c - 0.45, r - 0.45), 0.9, 0.9,
                                            facecolor="#f1f5f9", edgecolor="#94a3b8",
                                            linewidth=2, linestyle="--"))
                ax.text(c, r, "?", ha="center", va="center", fontsize=20,
                        fontweight="bold", color="#64748b")
            else:
                color_hex = _PATTERN_COLORS.get(display_pattern[idx], "#cbd5e1")
                ax.add_patch(plt.Rectangle((c - 0.45, r - 0.45), 0.9, 0.9,
                                            facecolor=color_hex, edgecolor="white", linewidth=1.5))

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title("Visual Pattern — Find the Missing Element", fontsize=13,
                      fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(image_path, dpi=100, facecolor="white")
        plt.close(fig)

        return {
            "task_id": task_id,
            "category": "visual_pattern",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": {
                "pattern": full_pattern,
                "display_pattern": display_pattern,
                "missing_index": missing_index,
                "missing_value": missing_value,
                "grid_size": [rows, cols],
                "palette": palette,
            },
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }
