"""
VisBench AI — Answer checker.

Compares an AI answer against ground truth using text, set, or numeric matching.
"""

from __future__ import annotations

import re
from typing import Any

from .answer_normalizer import AnswerNormalizer
from config import NUMERIC_TOLERANCE

_FILLER_WORDS = (
    "category",
    "segment",
    "series",
    "color",
    "colour",
    "cell",
    "cells",
    "shape",
    "shapes",
    "trend",
    "generally",
    "mostly",
    "overall",
)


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
            is_correct = self._text_match(normalized_ai, normalized_truth)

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

    @classmethod
    def _text_match(cls, ai: str, truth: str) -> bool:
        if ai == truth:
            return True

        # Normalize leading-zero clock times: "4:20" == "04:20"
        m_ai = re.fullmatch(r"0?(\d{1,2}):(\d{2})(?:\s*(?:am|pm))?", ai)
        m_tr = re.fullmatch(r"0?(\d{1,2}):(\d{2})(?:\s*(?:am|pm))?", truth)
        if m_ai and m_tr:
            if int(m_ai.group(1)) == int(m_tr.group(1)) and int(m_ai.group(2)) == int(m_tr.group(2)):
                return True

        # Handle comma-separated shape/item lists regardless of order or pluralization
        if "," in truth:
            ai_set = AnswerNormalizer.normalize_token_set(ai)
            truth_set = AnswerNormalizer.normalize_token_set(truth)
            if ai_set and ai_set == truth_set:
                return True

        # Handle equal-tie ground truth like "equal (circle and square)"
        if truth.startswith("equal ("):
            if ai in {"equal", "same", "tie", "tied"} or ai.startswith("equal"):
                return True

        # Strip harmless trailing/leading category descriptors ("blue color" == "blue")
        ai_stripped = cls._strip_descriptors(ai)
        truth_stripped = cls._strip_descriptors(truth)
        if ai_stripped and ai_stripped == truth_stripped:
            return True

        return False

    @staticmethod
    def _strip_descriptors(text: str) -> str:
        tokens = [t for t in re.split(r"\s+", text) if t and t not in _FILLER_WORDS]
        return " ".join(tokens)

    @staticmethod
    def _invalid() -> dict[str, Any]:
        return {
            "status": "invalid_response",
            "is_correct": None,
            "normalized_ai": "",
            "normalized_truth": "",
        }
