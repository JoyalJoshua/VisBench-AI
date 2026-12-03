"""
VisBench AI — Answer normalizer.

Strips whitespace, case, markdown noise, units, and harmless framing so
that accurate answers from different models can be compared fairly.
"""

from __future__ import annotations

import re
from typing import Optional

_WORD_NUMBERS: dict[str, float] = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0,
    "fourteen": 14.0, "fifteen": 15.0, "sixteen": 16.0, "seventeen": 17.0,
    "eighteen": 18.0, "nineteen": 19.0, "twenty": 20.0,
}

_SINGULAR_MAP: dict[str, str] = {
    "circles": "circle",
    "squares": "square",
    "triangles": "triangle",
    "rectangles": "rectangle",
    "pentagons": "pentagon",
    "hexagons": "hexagon",
}


class AnswerNormalizer:
    """Normalize raw answers for comparison."""

    @staticmethod
    def normalize_text(value: str) -> str:
        """Lowercase, strip markdown/quotes/trailing punctuation, collapse whitespace."""
        cleaned = value.strip()
        # Strip trailing sentence punctuation and surrounding markdown/quotes
        cleaned = re.sub(r"[.!?]+$", "", cleaned).strip()
        cleaned = re.sub(r"^[\s\"'`*]+|[\s\"'`*]+$", "", cleaned)
        cleaned = " ".join(cleaned.casefold().split())
        # Strip harmless answer prefixes
        cleaned = re.sub(
            r"^(?:the\s+final\s+answer\s+is|final\s+answer\s*[:\-]?|the\s+answer\s+is|answer\s*[:\-]?)\s+",
            "",
            cleaned,
        ).strip()
        # Strip any remaining markdown/quotes exposed after prefix removal
        cleaned = re.sub(r"^[\s\"'`*]+|[\s\"'`*]+$", "", cleaned)
        cleaned = re.sub(r"[.!?]+$", "", cleaned).strip()
        return cleaned

    @staticmethod
    def normalize_numeric(value: str) -> Optional[float]:
        """Extract the numeric value from *value*; return ``None`` on failure."""
        if not value:
            return None
        cleaned = AnswerNormalizer.remove_units(value)
        # Try direct conversion
        try:
            return float(cleaned)
        except ValueError:
            pass
        # If expression like "400 - 120 = 280" or "Total: 280", check right-hand side first
        if "=" in cleaned or ":" in cleaned:
            rhs = re.split(r"[=:]", cleaned)[-1].strip()
            m_rhs = re.search(r"-?\d+(?:\.\d+)?", rhs)
            if m_rhs:
                return float(m_rhs.group())
        # Regex fallback for first number
        m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
        if m:
            return float(m.group())
        # Spelled-out number fallback (e.g., "five" or "there are five")
        for tok in re.findall(r"[a-z]+", cleaned.casefold()):
            if tok in _WORD_NUMBERS:
                return _WORD_NUMBERS[tok]
        return None

    @staticmethod
    def remove_units(value: str) -> str:
        """Strip common suffixes like %, $, commas, etc."""
        return re.sub(r"[%$€£°,]", "", value).strip()

    @staticmethod
    def normalize_token_set(value: str) -> set[str]:
        """Normalize a comma/'and'-separated list into a canonical set of tokens."""
        text = AnswerNormalizer.normalize_text(value)
        parts = re.split(r"\s*(?:,|&|\band\b)\s*", text)
        tokens: set[str] = set()
        for part in parts:
            tok = part.strip()
            if not tok:
                continue
            tok = _SINGULAR_MAP.get(tok, tok)
            tokens.add(tok)
        return tokens

    @staticmethod
    def normalize_answer(value: str, answer_type: str = "text") -> str:
        """Dispatch to text or numeric normalisation."""
        if answer_type == "numeric":
            num = AnswerNormalizer.normalize_numeric(value)
            return str(num) if num is not None else AnswerNormalizer.normalize_text(value)
        return AnswerNormalizer.normalize_text(value)
