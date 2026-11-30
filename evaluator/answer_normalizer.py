"""
VisBench AI — Answer normalizer.

Strips whitespace, case, units, and noise so that answers from different
sources can be compared fairly.
"""

from __future__ import annotations

import re
from typing import Optional


class AnswerNormalizer:
    """Normalize raw answers for comparison."""

    @staticmethod
    def normalize_text(value: str) -> str:
        """Lowercase, strip, collapse whitespace."""
        return " ".join(value.strip().casefold().split())

    @staticmethod
    def normalize_numeric(value: str) -> Optional[float]:
        """Extract the first number from *value*; return ``None`` on failure."""
        if not value:
            return None
        cleaned = AnswerNormalizer.remove_units(value)
        # Try direct conversion
        try:
            return float(cleaned)
        except ValueError:
            pass
        # Regex fallback
        m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
        return float(m.group()) if m else None

    @staticmethod
    def remove_units(value: str) -> str:
        """Strip common suffixes like %, $, units, etc."""
        return re.sub(r"[%$€£°,]", "", value).strip()

    @staticmethod
    def normalize_answer(value: str, answer_type: str = "text") -> str:
        """Dispatch to text or numeric normalisation."""
        if answer_type == "numeric":
            num = AnswerNormalizer.normalize_numeric(value)
            return str(num) if num is not None else AnswerNormalizer.normalize_text(value)
        return AnswerNormalizer.normalize_text(value)
