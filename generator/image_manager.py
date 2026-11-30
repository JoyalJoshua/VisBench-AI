"""
VisBench AI — Image manager.

Handles saving, validating, and locating generated images.
"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image as PILImage

from config import GENERATED_DIR


class ImageManager:
    """Manage generated task images."""

    def __init__(self, output_dir: Path | str | None = None) -> None:
        self.output_dir = Path(output_dir or GENERATED_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_image(self, fig, task_id: str) -> str:  # noqa: ANN001 (matplotlib Figure)
        """Save a matplotlib *fig* and return the file path."""
        path = self.get_image_path(task_id)
        fig.savefig(path, dpi=100, bbox_inches="tight", facecolor="white")
        return path

    def validate_image(self, image_path: str) -> bool:
        """Check that the image exists and is a valid, reasonably-sized PNG."""
        p = Path(image_path)
        if not p.exists() or p.stat().st_size == 0:
            return False
        try:
            with PILImage.open(p) as img:
                w, h = img.size
                return 50 <= w <= 5000 and 50 <= h <= 5000
        except Exception:
            return False

    def get_image_path(self, task_id: str) -> str:
        """Return the canonical path for a task image."""
        return str(self.output_dir / f"{task_id}.png")
