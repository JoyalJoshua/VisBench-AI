"""
VisBench AI — Difficulty manager.

Controls which question types are available at each difficulty level.
"""

from __future__ import annotations


class DifficultyManager:
    """Manage difficulty-level rules."""

    DIFFICULTY_LEVELS = ["easy", "medium", "hard"]

    @staticmethod
    def validate_difficulty(difficulty: str) -> bool:
        return difficulty in DifficultyManager.DIFFICULTY_LEVELS

    @staticmethod
    def get_question_types(difficulty: str) -> list[str]:
        """Return allowed question types for a difficulty level."""
        if difficulty == "easy":
            return ["identification", "counting"]
        elif difficulty == "medium":
            return ["identification", "counting", "comparison"]
        else:  # hard
            return ["identification", "counting", "comparison", "numerical", "trend"]

    @staticmethod
    def get_num_distractors(difficulty: str) -> int:
        if difficulty == "easy":
            return 0
        elif difficulty == "medium":
            return 1
        return 2
