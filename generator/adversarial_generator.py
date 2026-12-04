"""
VisBench AI — Adversarial visual challenge generator.

Generates high-complexity visual reasoning tasks specifically designed to
test spatial transforms and multi-hop visual decoding:
  - ``water_image``: Vertical (top-to-bottom) reflection of codes, clocks, and grids
  - ``mirror_image``: Horizontal (left-to-right) reflection of codes, clocks, and grids
  - ``encoded_data``: Visual cipher matrices and binary bit-column bar charts
"""

from __future__ import annotations

import io
import math
import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from config import GENERATED_DIR, GENERATOR_VERSION

# Characters that remain visually distinct under vertical & horizontal reflection
_ASYMMETRIC_CHARS = list("2345679ABCDEFGJKLMNPQRSTZ")

_DIRECTION_ANGLES = {
    "up": 90,
    "right": 0,
    "down": 270,
    "left": 180,
}

_CIPHER_SHAPES = ["circle", "triangle", "square", "diamond"]
_CIPHER_COLORS = {
    "teal": ("#0f5257", 1),
    "orange": ("#ea580c", 2),
    "crimson": ("#dc2626", -1),
}


class AdversarialGenerator:
    """Generate deterministic water-image, mirror-image, and encoded-data tasks."""

    def __init__(self, output_dir: str | None = None) -> None:
        self.output_dir = output_dir or str(GENERATED_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Water Image (vertical flip)
    # ------------------------------------------------------------------
    def generate_water_image(self, seed: int = 42, difficulty: str = "hard") -> dict[str, Any]:
        rng = random.Random(seed)
        task_id = f"VB-{seed:05d}-WAT"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        if difficulty == "easy":
            subtype = "code"
            code = "".join(rng.choice(_ASYMMETRIC_CHARS) for _ in range(5))
            stimulus_img = self._render_code_canvas(code, subtitle="Original token")
            flipped = ImageOps.flip(stimulus_img)
            self._save_reflection_frame(
                flipped,
                image_path,
                header="Water Reflection (Vertical Flip)",
                axis_label="~ ~ ~ ~ ~  WATER SURFACE  ~ ~ ~ ~ ~",
                orientation="horizontal",
            )
            source_data = {"subtype": subtype, "original_code": code}

        elif difficulty == "medium":
            subtype = "code"
            code = "".join(rng.choice(_ASYMMETRIC_CHARS) for _ in range(7))
            stimulus_img = self._render_code_canvas(code, subtitle="Alphanumeric sequence")
            flipped = ImageOps.flip(stimulus_img)
            self._save_reflection_frame(
                flipped,
                image_path,
                header="Water Reflection (Vertical Flip)",
                axis_label="~ ~ ~ ~ ~  WATER SURFACE  ~ ~ ~ ~ ~",
                orientation="horizontal",
            )
            source_data = {"subtype": subtype, "original_code": code}

        elif difficulty == "hard":
            subtype = rng.choice(["clock", "grid"])
            if subtype == "clock":
                hour = rng.choice([1, 2, 4, 5, 7, 8, 10, 11])
                minute = rng.choice([5, 10, 15, 20, 25, 35, 40, 45, 50, 55])
                time_str = f"{hour:02d}:{minute:02d}"
                stimulus_img = self._render_clock_canvas(hour, minute)
                flipped = ImageOps.flip(stimulus_img)
                self._save_reflection_frame(
                    flipped,
                    image_path,
                    header="Water Reflection Clock (Top-to-Bottom Flip)",
                    axis_label="~ ~ ~ ~ ~  WATER SURFACE  ~ ~ ~ ~ ~",
                    orientation="horizontal",
                )
                source_data = {"subtype": "clock", "true_time": time_str, "hour": hour, "minute": minute}
            else:
                grid_size = 4
                rows_chars = [
                    [rng.choice(_ASYMMETRIC_CHARS) for _ in range(grid_size)]
                    for _ in range(grid_size)
                ]
                target_row = rng.randint(1, grid_size)
                row_code = "".join(rows_chars[target_row - 1])
                stimulus_img = self._render_char_grid_canvas(rows_chars)
                flipped = ImageOps.flip(stimulus_img)
                self._save_reflection_frame(
                    flipped,
                    image_path,
                    header="Water Reflection Matrix (Top-to-Bottom Flip)",
                    axis_label="~ ~ ~ ~ ~  WATER SURFACE  ~ ~ ~ ~ ~",
                    orientation="horizontal",
                )
                source_data = {
                    "subtype": "grid",
                    "grid": rows_chars,
                    "target_row": target_row,
                    "row_code": row_code,
                }

        else:  # expert
            subtype = "clock" if rng.random() < 0.5 else "grid"
            if subtype == "clock":
                hour = rng.choice([1, 2, 4, 5, 7, 8, 10, 11])
                minute = rng.choice([5, 10, 20, 25, 35, 40, 50, 55])
                time_str = f"{hour:02d}:{minute:02d}"
                stimulus_img = self._render_clock_canvas(hour, minute, show_red_12=False)
                flipped = ImageOps.flip(stimulus_img)
                # Add subtle horizontal water ripple distortion lines
                flipped = self._add_water_ripples(flipped, rng)
                self._save_reflection_frame(
                    flipped,
                    image_path,
                    header="Water Reflection Clock (Vertical Flip — 12 is inverted to bottom)",
                    axis_label="~ ~ ~ ~ ~  WATER SURFACE  ~ ~ ~ ~ ~",
                    orientation="horizontal",
                )
                source_data = {"subtype": "clock", "true_time": time_str, "hour": hour, "minute": minute}
            else:
                grid_size = 4
                rows_chars = [
                    [rng.choice(_ASYMMETRIC_CHARS) for _ in range(grid_size)]
                    for _ in range(grid_size)
                ]
                diag_code = "".join(rows_chars[i][i] for i in range(grid_size))
                stimulus_img = self._render_char_grid_canvas(rows_chars)
                flipped = ImageOps.flip(stimulus_img)
                flipped = self._add_water_ripples(flipped, rng)
                self._save_reflection_frame(
                    flipped,
                    image_path,
                    header="Water Reflection Matrix (Top-to-Bottom Flip)",
                    axis_label="~ ~ ~ ~ ~  WATER SURFACE  ~ ~ ~ ~ ~",
                    orientation="horizontal",
                )
                source_data = {
                    "subtype": "grid_diag",
                    "grid": rows_chars,
                    "diag_code": diag_code,
                }

        return {
            "task_id": task_id,
            "category": "water_image",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": source_data,
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }

    # ------------------------------------------------------------------
    # Mirror Image (horizontal flip)
    # ------------------------------------------------------------------
    def generate_mirror_image(self, seed: int = 42, difficulty: str = "hard") -> dict[str, Any]:
        rng = random.Random(seed)
        task_id = f"VB-{seed:05d}-MIR"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        if difficulty == "easy":
            code = "".join(rng.choice(_ASYMMETRIC_CHARS) for _ in range(5))
            stimulus_img = self._render_code_canvas(code, subtitle="Mirrored token")
            mirrored = ImageOps.mirror(stimulus_img)
            self._save_reflection_frame(
                mirrored,
                image_path,
                header="Mirror Reflection (Left-to-Right Flip)",
                axis_label="MIRROR AXIS",
                orientation="vertical",
            )
            source_data = {"subtype": "code", "original_code": code}

        elif difficulty == "medium":
            a = rng.randint(14, 89)
            b = rng.randint(12, 79)
            expr = f"{a} + {b}"
            stimulus_img = self._render_code_canvas(expr, subtitle="Mirrored arithmetic")
            mirrored = ImageOps.mirror(stimulus_img)
            self._save_reflection_frame(
                mirrored,
                image_path,
                header="Mirror Reflection Arithmetic (Left-to-Right Flip)",
                axis_label="MIRROR AXIS",
                orientation="vertical",
            )
            source_data = {"subtype": "arithmetic", "expression": expr, "result": a + b}

        elif difficulty == "hard":
            subtype = rng.choice(["clock", "grid"])
            if subtype == "clock":
                hour = rng.choice([1, 2, 4, 5, 7, 8, 10, 11])
                minute = rng.choice([5, 10, 15, 20, 25, 35, 40, 45, 50, 55])
                time_str = f"{hour:02d}:{minute:02d}"
                stimulus_img = self._render_clock_canvas(hour, minute)
                mirrored = ImageOps.mirror(stimulus_img)
                self._save_reflection_frame(
                    mirrored,
                    image_path,
                    header="Mirror Reflection Clock (Left-to-Right Flip)",
                    axis_label="MIRROR AXIS",
                    orientation="vertical",
                )
                source_data = {"subtype": "clock", "true_time": time_str, "hour": hour, "minute": minute}
            else:
                grid_size = 4
                rows_chars = [
                    [rng.choice(_ASYMMETRIC_CHARS) for _ in range(grid_size)]
                    for _ in range(grid_size)
                ]
                target_row = rng.randint(1, grid_size)
                row_code = "".join(rows_chars[target_row - 1])
                stimulus_img = self._render_char_grid_canvas(rows_chars)
                mirrored = ImageOps.mirror(stimulus_img)
                self._save_reflection_frame(
                    mirrored,
                    image_path,
                    header="Mirror Reflection Matrix (Left-to-Right Flip)",
                    axis_label="MIRROR AXIS",
                    orientation="vertical",
                )
                source_data = {
                    "subtype": "grid",
                    "grid": rows_chars,
                    "target_row": target_row,
                    "row_code": row_code,
                }

        else:  # expert
            subtype = rng.choice(["clock", "expr_mult"])
            if subtype == "clock":
                hour = rng.choice([1, 2, 4, 5, 7, 8, 10, 11])
                minute = rng.choice([5, 10, 20, 25, 35, 40, 50, 55])
                time_str = f"{hour:02d}:{minute:02d}"
                stimulus_img = self._render_clock_canvas(hour, minute, show_red_12=False)
                mirrored = ImageOps.mirror(stimulus_img)
                self._save_reflection_frame(
                    mirrored,
                    image_path,
                    header="Mirror Reflection Clock (Horizontal Flip — read true time)",
                    axis_label="MIRROR AXIS",
                    orientation="vertical",
                )
                source_data = {"subtype": "clock", "true_time": time_str, "hour": hour, "minute": minute}
            else:
                a = rng.randint(13, 29)
                b = rng.randint(4, 9)
                c = rng.randint(11, 45)
                expr = f"{a} x {b} - {c}"
                stimulus_img = self._render_code_canvas(expr, subtitle="Mirrored expression")
                mirrored = ImageOps.mirror(stimulus_img)
                self._save_reflection_frame(
                    mirrored,
                    image_path,
                    header="Mirror Reflection Expression (Left-to-Right Flip)",
                    axis_label="MIRROR AXIS",
                    orientation="vertical",
                )
                source_data = {"subtype": "arithmetic", "expression": expr, "result": a * b - c}

        return {
            "task_id": task_id,
            "category": "mirror_image",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": source_data,
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }

    # ------------------------------------------------------------------
    # Encoded Data (ciphers & binary bit columns)
    # ------------------------------------------------------------------
    def generate_encoded_data(self, seed: int = 42, difficulty: str = "hard") -> dict[str, Any]:
        rng = random.Random(seed)
        task_id = f"VB-{seed:05d}-ENC"
        image_path = os.path.join(self.output_dir, f"{task_id}.png")

        if difficulty == "easy":
            # 2x3 shape-value cipher grid
            shape_vals = {s: rng.randint(2, 9) for s in _CIPHER_SHAPES}
            rows, cols = 2, 3
            grid = [[rng.choice(_CIPHER_SHAPES) for _ in range(cols)] for _ in range(rows)]
            total_sum = sum(shape_vals[cell] for row in grid for cell in row)
            self._render_cipher_grid(
                image_path=image_path,
                shape_vals=shape_vals,
                grid_shapes=grid,
                grid_colors=[["teal" for _ in range(cols)] for _ in range(rows)],
                use_multipliers=False,
                title="Encoded Symbol Grid — Use Key to Decode Values",
            )
            source_data = {
                "subtype": "cipher_sum",
                "shape_values": shape_vals,
                "grid_shapes": grid,
                "total_sum": total_sum,
            }

        elif difficulty == "medium":
            # 4-bit Binary Bar Chart (4 categories, values 3..15)
            cats = rng.sample(["Alpha", "Beta", "Gamma", "Delta", "Omega", "Sigma"], 4)
            vals = rng.sample(range(3, 16), 4)
            self._render_binary_bar_chart(
                image_path=image_path,
                categories=cats,
                values=vals,
                n_bits=4,
                title="Binary-Encoded Bar Chart (Top bit = 8, Bottom bit = 1)",
            )
            max_cat = cats[vals.index(max(vals))]
            source_data = {
                "subtype": "binary_max",
                "categories": cats,
                "values": vals,
                "n_bits": 4,
                "max_category": max_cat,
            }

        elif difficulty == "hard":
            # 5-bit Binary Bar Chart (6 categories, values 4..31), sum of top 2 or max-min
            cats = rng.sample(["Node A", "Node B", "Node C", "Node D", "Node E", "Node F", "Node G"], 6)
            vals = rng.sample(range(4, 32), 6)
            self._render_binary_bar_chart(
                image_path=image_path,
                categories=cats,
                values=vals,
                n_bits=5,
                title="5-Bit Binary Encoded Data (Top bit = 16, Bottom bit = 1)",
            )
            sorted_vals = sorted(vals, reverse=True)
            source_data = {
                "subtype": "binary_calc",
                "categories": cats,
                "values": vals,
                "n_bits": 5,
                "top_two_sum": sorted_vals[0] + sorted_vals[1],
                "range_diff": max(vals) - min(vals),
            }

        else:  # expert
            # 4x4 Dual-layer Shape + Color Multiplier Matrix
            shape_vals = {s: rng.randint(2, 9) for s in _CIPHER_SHAPES}
            color_keys = list(_CIPHER_COLORS.keys())
            rows, cols = 4, 4
            grid_shapes = [[rng.choice(_CIPHER_SHAPES) for _ in range(cols)] for _ in range(rows)]
            grid_colors = [[rng.choice(color_keys) for _ in range(cols)] for _ in range(rows)]

            target_row = rng.randint(1, rows)
            row_sum = sum(
                shape_vals[grid_shapes[target_row - 1][c]] * _CIPHER_COLORS[grid_colors[target_row - 1][c]][1]
                for c in range(cols)
            )
            diag_sum = sum(
                shape_vals[grid_shapes[i][i]] * _CIPHER_COLORS[grid_colors[i][i]][1]
                for i in range(rows)
            )
            self._render_cipher_grid(
                image_path=image_path,
                shape_vals=shape_vals,
                grid_shapes=grid_shapes,
                grid_colors=grid_colors,
                use_multipliers=True,
                title="Dual-Cipher Matrix (Shape Value x Color Multiplier)",
            )
            source_data = {
                "subtype": "dual_cipher",
                "shape_values": shape_vals,
                "grid_shapes": grid_shapes,
                "grid_colors": grid_colors,
                "target_row": target_row,
                "row_sum": row_sum,
                "diag_sum": diag_sum,
            }

        return {
            "task_id": task_id,
            "category": "encoded_data",
            "difficulty": difficulty,
            "image_path": image_path,
            "source_data": source_data,
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
        }

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _render_code_canvas(code: str, subtitle: str = "") -> Image.Image:
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(patches.FancyBboxPatch(
            (0.06, 0.12), 0.88, 0.76,
            boxstyle="round,pad=0.02",
            facecolor="#f8fafc", edgecolor="#141414", linewidth=2,
        ))
        ax.text(
            0.5, 0.50, code,
            ha="center", va="center",
            fontsize=40, fontweight="bold", fontfamily="DejaVu Sans",
            color="#141414",
        )
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    @staticmethod
    def _render_char_grid_canvas(grid: list[list[str]]) -> Image.Image:
        rows = len(grid)
        cols = len(grid[0])
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.set_xlim(0, cols)
        ax.set_ylim(0, rows)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")

        for r in range(rows):
            for c in range(cols):
                bg = "#e2edf5" if (r + c) % 2 == 0 else "#ffffff"
                ax.add_patch(patches.Rectangle(
                    (c, r), 1, 1, facecolor=bg, edgecolor="#141414", linewidth=1.5,
                ))
                ax.text(
                    c + 0.5, r + 0.5, grid[r][c],
                    ha="center", va="center",
                    fontsize=26, fontweight="bold", color="#141414",
                )

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    @staticmethod
    def _render_clock_canvas(hour: int, minute: int, show_red_12: bool = True) -> Image.Image:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")

        # Dial circle
        ax.add_patch(patches.Circle((0, 0), 1.0, facecolor="#ffffff", edgecolor="#141414", linewidth=3))

        # Hour tick marks (no numbers — tests true spatial reading)
        for h in range(12):
            ang = math.radians(90 - h * 30)
            r_in = 0.78 if h % 3 == 0 else 0.86
            lw = 3.2 if h % 3 == 0 else 1.5
            ax.plot(
                [r_in * math.cos(ang), 0.96 * math.cos(ang)],
                [r_in * math.sin(ang), 0.96 * math.sin(ang)],
                color="#141414", linewidth=lw,
            )

        if show_red_12:
            # Tiny crimson marker outside 12-o'clock tick so inversion is unmistakable
            ax.add_patch(patches.Circle((0, 1.08), 0.045, facecolor="#dc2626", edgecolor="#141414", linewidth=1))

        # Hour hand (short, thick, teal)
        hour_angle = math.radians(90 - ((hour % 12) + minute / 60.0) * 30.0)
        ax.plot(
            [0, 0.52 * math.cos(hour_angle)],
            [0, 0.52 * math.sin(hour_angle)],
            color="#0f5257", linewidth=6.5, solid_capstyle="round",
        )

        # Minute hand (long, thinner, dark ink)
        min_angle = math.radians(90 - minute * 6.0)
        ax.plot(
            [0, 0.82 * math.cos(min_angle)],
            [0, 0.82 * math.sin(min_angle)],
            color="#141414", linewidth=3.5, solid_capstyle="round",
        )
        ax.add_patch(patches.Circle((0, 0), 0.05, facecolor="#141414", zorder=5))

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    @staticmethod
    def _add_water_ripples(img: Image.Image, rng: random.Random) -> Image.Image:
        """Add subtle translucent horizontal wave lines without obscuring shapes."""
        draw = ImageDraw.Draw(img)
        w, h = img.size
        for y in range(20, h, 26):
            offset = rng.randint(-6, 6)
            draw.line([(0, y), (w, y + offset)], fill=(195, 215, 229), width=1)
        return img

    @staticmethod
    def _save_reflection_frame(
        flipped_img: Image.Image,
        output_path: str,
        header: str,
        axis_label: str,
        orientation: str = "horizontal",
    ) -> None:
        w, h = flipped_img.size
        pad_top = 62
        pad_side = 44 if orientation == "vertical" else 20
        canvas_w = w + (pad_side * 2 if orientation == "vertical" else 40)
        canvas_h = h + pad_top + 48

        canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
        draw = ImageDraw.Draw(canvas)

        try:
            font_hdr = ImageFont.truetype("arial.ttf", 18)
            font_sub = ImageFont.truetype("arial.ttf", 13)
        except Exception:
            font_hdr = ImageFont.load_default()
            font_sub = ImageFont.load_default()

        draw.text((20, 14), header, fill="#141414", font=font_hdr)

        if orientation == "horizontal":
            # Dashed water surface line above flipped image
            y_line = 48
            for x in range(20, canvas_w - 20, 18):
                draw.line([(x, y_line), (min(x + 10, canvas_w - 20), y_line)], fill="#0f5257", width=2)
            draw.text((20, y_line - 15), axis_label, fill="#0f5257", font=font_sub)
            canvas.paste(flipped_img, (20, pad_top))
        else:
            # Vertical mirror line on the left of the mirrored image
            x_line = 36
            for y in range(pad_top, pad_top + h, 16):
                draw.line([(x_line, y), (x_line, min(y + 9, pad_top + h))], fill="#0f5257", width=3)
            draw.text((14, pad_top + h + 12), f"| {axis_label} (Left-Right Reflected)", fill="#0f5257", font=font_sub)
            canvas.paste(flipped_img, (pad_side + 12, pad_top))

        canvas.save(output_path)

    @staticmethod
    def _render_binary_bar_chart(
        image_path: str,
        categories: list[str],
        values: list[int],
        n_bits: int,
        title: str,
    ) -> None:
        fig, ax = plt.subplots(figsize=(9.0, 5.6))
        n_cats = len(categories)

        for idx, (cat, val) in enumerate(zip(categories, values)):
            bits = [(val >> b) & 1 for b in range(n_bits - 1, -1, -1)]
            for r_idx, bit in enumerate(bits):
                y_pos = n_bits - 1 - r_idx
                face = "#0f5257" if bit == 1 else "#ffffff"
                ax.add_patch(patches.Rectangle(
                    (idx - 0.28, y_pos + 0.12), 0.56, 0.76,
                    facecolor=face, edgecolor="#141414", linewidth=1.8,
                ))

        ax.set_xlim(-0.7, n_cats - 0.3)
        ax.set_ylim(0, n_bits + 0.35)
        ax.set_xticks(range(n_cats))
        ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
        bit_weights = [2 ** b for b in range(n_bits)]
        ax.set_yticks([i + 0.5 for i in range(n_bits)])
        ax.set_yticklabels([f"Bit {2**i}" for i in range(n_bits)], fontsize=10)
        ax.set_title(f"{title}\n(Filled teal = 1, White = 0)", fontsize=13, fontweight="bold", pad=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)

    @staticmethod
    def _draw_cipher_shape(ax, shape: str, cx: float, cy: float, r: float, color_hex: str) -> None:
        if shape == "circle":
            patch = patches.Circle((cx, cy), r, facecolor=color_hex, edgecolor="#141414", linewidth=1.6)
        elif shape == "square":
            patch = patches.Rectangle((cx - r, cy - r), 2 * r, 2 * r, facecolor=color_hex, edgecolor="#141414", linewidth=1.6)
        elif shape == "triangle":
            patch = patches.Polygon([(cx, cy + r), (cx - r, cy - r), (cx + r, cy - r)], facecolor=color_hex, edgecolor="#141414", linewidth=1.6)
        else:  # diamond
            patch = patches.Polygon([(cx, cy + r), (cx + r, cy), (cx, cy - r), (cx - r, cy)], facecolor=color_hex, edgecolor="#141414", linewidth=1.6)
        ax.add_patch(patch)

    def _render_cipher_grid(
        self,
        image_path: str,
        shape_vals: dict[str, int],
        grid_shapes: list[list[str]],
        grid_colors: list[list[str]],
        use_multipliers: bool,
        title: str,
    ) -> None:
        rows = len(grid_shapes)
        cols = len(grid_shapes[0])
        fig, (ax_key, ax_grid) = plt.subplots(
            2, 1, figsize=(7.5, 7.2), gridspec_kw={"height_ratios": [1.15, 2.5]},
        )

        # Top Key Panel
        ax_key.set_xlim(0, 4)
        ax_key.set_ylim(0, 1.8 if use_multipliers else 1.2)
        ax_key.axis("off")
        ax_key.set_title(title, fontsize=13, fontweight="bold", pad=8)

        for i, shape in enumerate(_CIPHER_SHAPES):
            cx = i + 0.35
            cy = 1.25 if use_multipliers else 0.6
            self._draw_cipher_shape(ax_key, shape, cx, cy, 0.18, "#475569")
            ax_key.text(cx + 0.28, cy, f"= {shape_vals[shape]}", va="center", fontsize=12, fontweight="bold", color="#141414")

        if use_multipliers:
            for j, (cname, (chex, mult)) in enumerate(_CIPHER_COLORS.items()):
                x0 = j * 1.3 + 0.2
                ax_key.add_patch(patches.Rectangle((x0, 0.28), 0.26, 0.26, facecolor=chex, edgecolor="#141414", linewidth=1.3))
                sign_label = f"x{mult}" if mult > 0 else f"x({mult})"
                ax_key.text(x0 + 0.34, 0.41, f"{cname.title()} = {sign_label}", va="center", fontsize=11, fontweight="bold", color="#141414")

        # Bottom Matrix Panel
        ax_grid.set_xlim(-0.5, cols)
        ax_grid.set_ylim(0, rows + 0.45)
        ax_grid.set_aspect("equal")
        ax_grid.invert_yaxis()
        ax_grid.axis("off")

        for c in range(cols):
            ax_grid.text(c + 0.5, -0.18, f"Col {c + 1}", ha="center", va="center", fontsize=10, fontweight="bold", color="#4a5068")
        for r in range(rows):
            ax_grid.text(-0.25, r + 0.5, f"R{r + 1}", ha="center", va="center", fontsize=10, fontweight="bold", color="#4a5068")
            for c in range(cols):
                ax_grid.add_patch(patches.Rectangle((c, r), 1, 1, facecolor="#f8fafc", edgecolor="#141414", linewidth=1.4))
                chex = _CIPHER_COLORS[grid_colors[r][c]][0]
                self._draw_cipher_shape(ax_grid, grid_shapes[r][c], c + 0.5, r + 0.5, 0.28, chex)

        fig.tight_layout()
        fig.savefig(image_path, dpi=110, facecolor="white")
        plt.close(fig)
