"""
VisBench AI — Response processing and JSON extraction.

Handles the messy reality of LLM outputs: extra prose around JSON,
markdown code-fences, trailing commas, list/numeric JSON values,
and plain-text fallback extraction.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


class ResponseProcessor:
    """Parse, validate, and normalise raw LLM responses."""

    # Fields that every valid evaluation response must contain
    REQUIRED_FIELDS: tuple[str, ...] = ("answer", "explanation", "confidence")
    VALID_CONFIDENCE: set[str] = {"high", "medium", "low"}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_response(self, raw_response: str) -> Dict[str, Any]:
        """Extract structured fields from a raw LLM response string."""
        if not raw_response or not raw_response.strip():
            return self._empty_result()

        extracted = self.extract_json_from_text(raw_response)
        if extracted is None:
            return self._empty_result()

        raw_ans = extracted.get("answer", "")
        if isinstance(raw_ans, list):
            answer = ", ".join(str(x).strip() for x in raw_ans if str(x).strip())
        elif raw_ans is None:
            answer = ""
        else:
            answer = str(raw_ans).strip()

        explanation = str(extracted.get("explanation", "") or "").strip()
        confidence = str(extracted.get("confidence", "low") or "low").strip().lower()

        if confidence not in self.VALID_CONFIDENCE:
            confidence = "low"

        return {
            "answer": answer,
            "explanation": explanation,
            "confidence": confidence,
            "parse_success": True,
        }

    def parse_response_with_fallback(self, raw_response: str) -> Dict[str, Any]:
        """Parse JSON first; fall back to extracting a plain-text answer.

        Used by live API adapters so models that ignore JSON formatting
        still have their actual answer evaluated fairly.
        """
        parsed = self.parse_response(raw_response)
        if parsed.get("parse_success") and parsed.get("answer"):
            if not parsed.get("explanation"):
                parsed["explanation"] = "Structured JSON answer returned by model."
            parsed["parse_mode"] = "json"
            return parsed

        text = (raw_response or "").strip()
        if not text:
            res = self._empty_result()
            res["parse_mode"] = "empty"
            return res

        # Try common "Answer: X" / "Final answer: X" patterns
        m = re.search(
            r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)",
            text,
            re.IGNORECASE,
        )
        if m:
            candidate = m.group(1).strip().splitlines()[0].strip(" .\"'`*")
        else:
            # Take last non-empty short line if multi-line reasoning, else first line
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            candidate = lines[-1] if len(lines) > 1 and len(lines[-1]) <= 80 else lines[0]
            candidate = candidate.strip(" .\"'`*")

        return {
            "answer": candidate,
            "explanation": text,
            "confidence": "medium",
            "parse_success": bool(candidate),
            "parse_mode": "fallback_text",
        }

    def validate_response(self, parsed: Dict[str, Any]) -> bool:
        """Check that all required fields exist and are non-empty."""
        if not isinstance(parsed, dict):
            return False

        if not parsed.get("parse_success", False):
            return False

        for field in self.REQUIRED_FIELDS:
            value = parsed.get(field)
            if not isinstance(value, str) or not value.strip():
                return False

        return True

    def extract_json_from_text(self, text: str) -> Optional[Dict[str, Any]]:
        """Find and return the first valid JSON object in *text*."""
        if not text or not text.strip():
            return None

        # Strategy 1: direct parse of the whole string
        result = self._try_parse(text.strip())
        if result is not None:
            return result

        # Strategy 2: extract from markdown code fence
        code_block = self._extract_code_block(text)
        if code_block is not None:
            result = self._try_parse(code_block)
            if result is not None:
                return result

        # Strategy 3: find outermost { … } by brace matching
        result = self._extract_braces(text)
        if result is not None:
            return result

        # Strategy 4: aggressive cleanup & retry
        cleaned = self._aggressive_clean(text)
        if cleaned is not None:
            result = self._try_parse(cleaned)
            if result is not None:
                return result

        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _try_parse(text: str) -> Optional[Dict[str, Any]]:
        """Attempt ``json.loads`` with light cleanup; return dict or None."""
        for candidate in (text, text.strip().rstrip(",")):
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except (json.JSONDecodeError, ValueError):
                continue
        return None

    @staticmethod
    def _extract_code_block(text: str) -> Optional[str]:
        """Return the content of the first markdown fenced code block."""
        pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1).strip() if match else None

    def _extract_braces(self, text: str) -> Optional[Dict[str, Any]]:
        """Find the first balanced ``{ … }`` substring and parse it."""
        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escape = False

        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    result = self._try_parse(candidate)
                    if result is not None:
                        return result
                    cleaned = self._remove_trailing_commas(candidate)
                    result = self._try_parse(cleaned)
                    if result is not None:
                        return result
                    break
        return None

    @staticmethod
    def _remove_trailing_commas(text: str) -> str:
        """Remove trailing commas before ``}`` or ``]``."""
        return re.sub(r",\s*([}\]])", r"\1", text)

    def _aggressive_clean(self, text: str) -> Optional[str]:
        """Last-resort cleanup: single quotes -> double quotes, etc."""
        cleaned = text.strip()
        idx = cleaned.find("{")
        if idx == -1:
            return None
        cleaned = cleaned[idx:]
        idx = cleaned.rfind("}")
        if idx == -1:
            return None
        cleaned = cleaned[: idx + 1]

        cleaned = re.sub(r"(?<=[\[{,:\s])'|'(?=[\]},:.\s])", '"', cleaned)
        cleaned = self._remove_trailing_commas(cleaned)
        return cleaned

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        """Return a parse-failure placeholder."""
        return {
            "answer": "",
            "explanation": "",
            "confidence": "",
            "parse_success": False,
        }
