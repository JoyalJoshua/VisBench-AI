"""
VisBench AI — Difficulty manager.

Controls which question types are available at each difficulty level.
"""

from __future__ import annotations


class DifficultyManager:
    """Manage difficulty-level rules."""

    DIFFICULTY_LEVELS = ["easy", "medium", "hard", "expert"]

    @staticmethod
    def validate_difficulty(difficulty: str) -> bool:
        return difficulty in DifficultyManager.DIFFICULTY_LEVELS

    @staticmethod
    def get_question_types(difficulty: str) -> list[str]:
        """Return allowed question types for a difficulty level."""
        if difficulty == "easy":
            return ["identification", "counting"]
        if difficulty == "medium":
            return ["identification", "counting", "comparison"]
        if difficulty == "hard":
            return ["identification", "counting", "comparison", "numerical", "trend"]
        return ["identification", "counting", "comparison", "numerical", "trend", "multi_hop"]

    @staticmethod
    def get_num_distractors(difficulty: str) -> int:
        if difficulty == "easy":
            return 0
        if difficulty == "medium":
            return 1
        if difficulty == "hard":
            return 2
        return 3
