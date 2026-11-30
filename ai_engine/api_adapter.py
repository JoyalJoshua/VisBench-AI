"""
VisBench AI — Real vision API adapter.

Supports Google Gemini and OpenAI GPT-4V through a provider-agnostic
interface.  Uses environment variables for credentials.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import requests

from .base_adapter import BaseVisionAdapter
from .prompt_manager import PromptManager
from .response_processor import ResponseProcessor
import config


class APIVisionAdapter(BaseVisionAdapter):
    """Call a real vision-capable API (Gemini or OpenAI)."""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.provider = provider or config.AI_PROVIDER
        self.api_key = api_key or config.AI_API_KEY
        self.model = model or config.AI_MODEL
        self.timeout = config.AI_TIMEOUT_SECONDS
        self.max_retries = config.AI_MAX_RETRIES

        if not self.api_key:
            raise ValueError(
                f"API key not set for provider '{self.provider}'. "
                "Set AI_API_KEY in your .env file."
            )

        self._prompt_mgr = PromptManager()
        self._processor = ResponseProcessor()

    # ------------------------------------------------------------------
    # BaseVisionAdapter interface
    # ------------------------------------------------------------------

    def evaluate(self, image_path: str, question: str) -> dict[str, Any]:
        image_b64 = self._encode_image(image_path)
        if image_b64 is None:
            return self._make_error_response(
                self.API_ERROR,
                message=f"Could not read image: {image_path}",
            )

        prompt = self._prompt_mgr.get_evaluation_prompt(question)
        last_error = ""

        for attempt in range(1, self.max_retries + 1):
            start = time.time()
            try:
                if self.provider == "google":
                    raw = self._call_gemini(image_b64, prompt)
                elif self.provider == "openai":
                    raw = self._call_openai(image_b64, prompt)
                else:
                    return self._make_error_response(
                        self.API_ERROR,
                        message=f"Unsupported provider: {self.provider}",
                    )
                latency_ms = (time.time() - start) * 1000

                parsed = self._processor.parse_response(raw)
                if self._processor.validate_response(parsed):
                    return {
                        "answer": parsed["answer"],
                        "explanation": parsed["explanation"],
                        "confidence": parsed["confidence"],
                        "raw_response": raw,
                        "latency_ms": latency_ms,
                        "status": self.SUCCESS,
                    }
                else:
                    return {
                        "answer": parsed.get("answer", ""),
                        "explanation": parsed.get("explanation", ""),
                        "confidence": "low",
                        "raw_response": raw,
                        "latency_ms": latency_ms,
                        "status": self.INVALID_RESPONSE,
                    }

            except requests.Timeout:
                latency_ms = (time.time() - start) * 1000
                last_error = "Request timed out"
                if attempt == self.max_retries:
                    return self._make_error_response(
                        self.TIMEOUT, latency_ms=latency_ms, message=last_error,
                    )
                time.sleep(2 ** attempt)

            except requests.RequestException as exc:
                latency_ms = (time.time() - start) * 1000
                last_error = str(exc)
                if attempt == self.max_retries:
                    return self._make_error_response(
                        self.API_ERROR, latency_ms=latency_ms, message=last_error,
                    )
                time.sleep(2 ** attempt)

            except Exception as exc:
                latency_ms = (time.time() - start) * 1000
                return self._make_error_response(
                    self.API_ERROR, latency_ms=latency_ms, message=str(exc),
                )

        return self._make_error_response(self.API_ERROR, message=last_error)

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model or f"{self.provider}-default",
            "provider": self.provider,
            "is_mock": False,
        }

    # ------------------------------------------------------------------
    # Provider-specific call methods
    # ------------------------------------------------------------------

    def _call_gemini(self, image_b64: str, prompt: str) -> str:
        """Call Google Gemini generateContent API."""
        model_name = self.model or "gemini-2.0-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{model_name}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{
                "parts": [
                    {"text": self._prompt_mgr.get_system_prompt() + "\n\n" + prompt},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ],
            }],
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return parts[0].get("text", "") if parts else ""

    def _call_openai(self, image_b64: str, prompt: str) -> str:
        """Call OpenAI Chat Completions API with vision."""
        model_name = self.model or "gpt-4o"
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": self._prompt_mgr.get_system_prompt()},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                            },
                        },
                    ],
                },
            ],
            "max_tokens": 500,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_image(image_path: str) -> str | None:
        """Read an image file and return its base64 encoding."""
        p = Path(image_path)
        if not p.exists():
            return None
        return base64.b64encode(p.read_bytes()).decode("utf-8")
