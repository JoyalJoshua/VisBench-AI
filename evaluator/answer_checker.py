"""
VisBench AI — Answer checker.

Compares an AI answer against ground truth using text or numeric matching.
"""

from __future__ import annotations

from typing import Any, Optional

from .answer_normalizer import AnswerNormalizer
from config import NUMERIC_TOLERANCE


class AnswerChecker:
    """Check whether an AI answer matches the ground truth."""

    def __init__(self, tolerance: float = NUMERIC_TOLERANCE) -> None:
        self._tolerance = tolerance
        self._normalizer = AnswerNormalizer()

    def check_answer(
        self,
        ai_answer: str,
        ground_truth: str,
        answer_type: str = "text",
        tolerance: float | None = None,
    ) -> dict[str, Any]:
        """
        Returns
        -------
        dict
            ``status``, ``is_correct``, ``normalized_ai``, ``normalized_truth``
        """
        tol = tolerance if tolerance is not None else self._tolerance

        # Invalid input
        if not isinstance(ai_answer, str) or not isinstance(ground_truth, str):
            return self._invalid()
        if not ai_answer.strip():
            return self._invalid()

        normalized_ai = self._normalizer.normalize_answer(ai_answer, answer_type)
        normalized_truth = self._normalizer.normalize_answer(ground_truth, answer_type)

        if answer_type == "numeric":
            is_correct = self._numeric_match(normalized_ai, normalized_truth, tol)
        else:
            is_correct = normalized_ai == normalized_truth

        status = "completed_correct" if is_correct else "completed_incorrect"

        return {
            "status": status,
            "is_correct": is_correct,
            "normalized_ai": normalized_ai,
            "normalized_truth": normalized_truth,
        }

    # ------------------------------------------------------------------

    @staticmethod
    def _numeric_match(ai: str, truth: str, tolerance: float) -> bool:
        try:
            a = float(ai)
            t = float(truth)
        except (ValueError, TypeError):
            return ai == truth
        if t == 0:
            return abs(a - t) <= tolerance
        return abs(a - t) / max(abs(t), 1) <= tolerance

    @staticmethod
    def _invalid() -> dict[str, Any]:
        return {
            "status": "invalid_response",
            "is_correct": None,
            "normalized_ai": "",
            "normalized_truth": "",
        }
