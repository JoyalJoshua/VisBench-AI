"""
VisBench AI — Seed manager.

Deterministic seed management for reproducible task generation.
"""

from __future__ import annotations

import random
from config import GENERATOR_VERSION


class SeedManager:
    """Manage random seeds for reproducible generation."""

    def __init__(self) -> None:
        self._current_seed: int | None = None
        self.generator_version: str = GENERATOR_VERSION

    def set_seed(self, seed: int) -> None:
        self._current_seed = seed

    def get_seed(self) -> int | None:
        return self._current_seed

    def generate_seed(self) -> int:
        """Generate a random seed in [1, 99999]."""
        seed = random.randint(1, 99999)
        self._current_seed = seed
        return seed

    @staticmethod
    def get_rng(seed: int) -> random.Random:
        """Return a seeded ``Random`` instance."""
        return random.Random(seed)
