"""
VisBench AI — Shape generator.

Renders geometric shapes on a white canvas for visual reasoning tasks.
"""

from __future__ import annotations

import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from config import GENERATED_DIR, GENERATOR_VERSION

_SHAPE_TYPES = ["circle", "square", "triangle", "rectangle", "pentagon", "hexagon"]
_SHAPE_COLORS_MAP = {
    "red": "#ef4444",
    "blue": "#3b82f6",
    "green": "#22c55e",
    "yellow": "#eab308",
    "purple": "#a855f7",
    "orange": "#f97316",
    "pink": "#ec4899",
    "cyan": "#06b6d4",
    "brown": "#92400e",
    "gray": "#6b7280",
}


class ShapeGenerator:
    """Generate images of geometric shapes."""

    def __init__(self, output_dir: str | None = None) -> None:
        self.output_dir = output_dir or str(GENERATED_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_shapes(self, seed: int = 42, difficulty: str = "easy") -> dict[str, Any]:
        rng = random.Random(seed)

        if difficulty == "easy":
            n_shapes = rng.randint(2, 3)
            available_types = ["circle", "square", "triangle"]
        elif difficulty == "medium":
            n_shapes = rng.randint(4, 6)
            available_types = ["circle", "square", "triangle", "rectangle"]
        else:
            n_shapes = rng.randint(7, 10)
            available_types = _SHAPE_TYPES

        color_names = list(_SHAPE_COLORS_MAP.keys())
        shapes_info: list[dict[str, Any]] = []

        for _ in range(n_shapes):
            shape_type = rng.choice(available_types)
            color_name = rng.choice(color_names[:6] if difficulty == "easy" else color_names)
            size = round(rng.uniform(0.3, 1.0) if difficulty != "hard" else rng.uniform(0.2, 0.8), 2)
            x = round(rng.uniform(0.15, 0.85), 2)
            y = round(rng.uniform(0.15, 0.85), 2)

            shapes_info.append({
                "type": shape_type,
                "color": color_name,
                "size": size,
                "position": [x, y],
            })

        task_id = f"VB-{seed:05d}-SHP"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_facecolor("white")
        ax.set_title("Geometric Shapes", fontsize=14, fontweight="bold", pad=12)

        for s in shapes_info:
            color_hex = _SHAPE_COLORS_MAP[s["color"]]
            x, y = s["position"]
            sz = s["size"] * 0.15  # scale down for canvas

            if s["type"] == "circle":
                patch = patches.Circle((x, y), sz, facecolor=color_hex, edgecolor="black", linewidth=1)
            elif s["type"] == "square":
                patch = patches.Rectangle((x - sz, y - sz), sz * 2, sz * 2,
                                           facecolor=color_hex, edgecolor="black", linewidth=1)
            elif s["type"] == "rectangle":
                patch = patches.Rectangle((x - sz * 1.3, y - sz * 0.7), sz * 2.6, sz * 1.4,
                                           facecolor=color_hex, edgecolor="black", linewidth=1)
            elif s["type"] == "triangle":
                tri = plt.Polygon(
                    [(x, y + sz), (x - sz, y - sz), (x + sz, y - sz)],
                    facecolor=color_hex, edgecolor="black", linewidth=1,
                )
                ax.add_patch(tri)
                continue
            elif s["type"] == "pentagon":
                angles = np.linspace(0, 2 * np.pi, 6)[:-1] + np.pi / 2
                pts = [(x + sz * np.cos(a), y + sz * np.sin(a)) for a in angles]
                patch = plt.Polygon(pts, facecolor=color_hex, edgecolor="black", linewidth=1)
            elif s["type"] == "hexagon":
                angles = np.linspace(0, 2 * np.pi, 7)[:-1]
                pts = [(x + sz * np.cos(a), y + sz * np.sin(a)) for a in angles]
                patch = plt.Polygon(pts, facecolor=color_hex, edgecolor="black", linewidth=1)
            else:
                patch = patches.Circle((x, y), sz, facecolor=color_hex, edgecolor="black", linewidth=1)

            ax.add_patch(patch)

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout()
        fig.savefig(image_path, dpi=100, facecolor="white")
        plt.close(fig)

        return {
            "task_id": task_id,
            "category": "geometric_shapes",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": {"shapes": shapes_info},
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }
