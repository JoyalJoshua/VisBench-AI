"""
VisBench AI — Shape generator.

Renders geometric shapes on a white canvas with escalating overlap,
vertex-counting, and filled/hollow complexity across difficulty tiers.
"""

from __future__ import annotations

import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from config import GENERATED_DIR, GENERATOR_VERSION

_SHAPE_TYPES = ["circle", "square", "triangle", "rectangle", "pentagon", "hexagon"]
_SHAPE_VERTICES = {
    "circle": 0,
    "triangle": 3,
    "square": 4,
    "rectangle": 4,
    "pentagon": 5,
    "hexagon": 6,
}
_SHAPE_COLORS_MAP = {
    "red": "#ef4444",
    "blue": "#3b82f6",
    "green": "#22c55e",
    "yellow": "#eab308",
    "orange": "#f97316",
    "teal": "#0f5257",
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
            palette = list(_SHAPE_COLORS_MAP.keys())[:6]
        elif difficulty == "medium":
            n_shapes = rng.randint(4, 6)
            available_types = ["circle", "square", "triangle", "rectangle"]
            palette = list(_SHAPE_COLORS_MAP.keys())[:6]
        elif difficulty == "hard":
            n_shapes = rng.randint(8, 11)
            available_types = _SHAPE_TYPES
            palette = list(_SHAPE_COLORS_MAP.keys())[:6]
        else:  # expert
            n_shapes = rng.randint(12, 16)
            available_types = _SHAPE_TYPES
            palette = list(_SHAPE_COLORS_MAP.keys())[:5]

        shapes_info: list[dict[str, Any]] = []
        for _ in range(n_shapes):
            shape_type = rng.choice(available_types)
            color_name = rng.choice(palette)
            size = round(rng.uniform(0.35, 0.95) if difficulty in ("easy", "medium") else rng.uniform(0.28, 0.72), 2)
            x = round(rng.uniform(0.16, 0.84), 2)
            y = round(rng.uniform(0.16, 0.84), 2)
            filled = True if difficulty != "expert" else rng.choice([True, False])
            rotation = 0.0 if difficulty in ("easy", "medium") else round(rng.uniform(0, 60), 1)

            shapes_info.append({
                "type": shape_type,
                "color": color_name,
                "size": size,
                "position": [x, y],
                "vertices": _SHAPE_VERTICES[shape_type],
                "filled": filled,
                "rotation": rotation,
            })

        task_id = f"VB-{seed:05d}-SHP"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_facecolor("white")
        title = "Geometric Shapes (Filled & Hollow)" if difficulty == "expert" else "Geometric Shapes"
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)

        for s in shapes_info:
            color_hex = _SHAPE_COLORS_MAP[s["color"]]
            x, y = s["position"]
            sz = s["size"] * 0.14
            rot_rad = np.radians(s["rotation"])
            is_filled = s["filled"]
            face = color_hex if is_filled else "none"
            edge = "#141414" if is_filled else color_hex
            lw = 1.2 if is_filled else 2.8
            alpha = 0.82 if (difficulty in ("hard", "expert") and is_filled) else 1.0

            if s["type"] == "circle":
                patch = patches.Circle(
                    (x, y), sz, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha,
                )
            elif s["type"] == "square":
                angles = np.linspace(0, 2 * np.pi, 5)[:-1] + np.pi / 4 + rot_rad
                r = sz * 1.25
                pts = [(x + r * np.cos(a), y + r * np.sin(a)) for a in angles]
                patch = patches.Polygon(pts, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha)
            elif s["type"] == "rectangle":
                w, h = sz * 1.35, sz * 0.72
                corners = [(-w, -h), (w, -h), (w, h), (-w, h)]
                pts = [
                    (
                        x + cx * np.cos(rot_rad) - cy * np.sin(rot_rad),
                        y + cx * np.sin(rot_rad) + cy * np.cos(rot_rad),
                    )
                    for cx, cy in corners
                ]
                patch = patches.Polygon(pts, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha)
            elif s["type"] == "triangle":
                angles = np.linspace(0, 2 * np.pi, 4)[:-1] + np.pi / 2 + rot_rad
                pts = [(x + sz * 1.15 * np.cos(a), y + sz * 1.15 * np.sin(a)) for a in angles]
                patch = patches.Polygon(pts, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha)
            elif s["type"] == "pentagon":
                angles = np.linspace(0, 2 * np.pi, 6)[:-1] + np.pi / 2 + rot_rad
                pts = [(x + sz * np.cos(a), y + sz * np.sin(a)) for a in angles]
                patch = patches.Polygon(pts, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha)
            elif s["type"] == "hexagon":
                angles = np.linspace(0, 2 * np.pi, 7)[:-1] + rot_rad
                pts = [(x + sz * np.cos(a), y + sz * np.sin(a)) for a in angles]
                patch = patches.Polygon(pts, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha)
            else:
                patch = patches.Circle((x, y), sz, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha)

            ax.add_patch(patch)

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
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
