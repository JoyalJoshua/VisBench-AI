"""
VisBench AI — Multi-provider real vision API adapter.

Supports Google Gemini, OpenAI, Anthropic Claude, OpenRouter, Groq,
xAI Grok, Ollama (local), and custom OpenAI-compatible vision endpoints.
Includes full request/response trace metadata so users can verify every
AI call directly in the UI.
"""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

from .base_adapter import BaseVisionAdapter
from .prompt_manager import PromptManager
from .response_processor import ResponseProcessor
import config


class APIVisionAdapter(BaseVisionAdapter):
    """Call a real vision-capable API across multiple providers."""

    OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openrouter", "groq", "xai", "custom"}

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.provider = (provider or config.AI_PROVIDER).strip().lower()
        catalog_entry = config.PROVIDER_CATALOG.get(self.provider, {})

        resolved_key = (
            api_key
            if api_key is not None and api_key.strip()
            else config.get_api_key_for_provider(self.provider)
        )
        self.api_key = resolved_key.strip()

        default_model = catalog_entry.get("default_model", "")
        self.model = (model or config.AI_MODEL or default_model).strip()
        self.base_url = (
            base_url
            or config.AI_API_BASE_URL
            or catalog_entry.get("base_url", "")
        ).strip()
        self.timeout = config.AI_TIMEOUT_SECONDS
        self.max_retries = config.AI_MAX_RETRIES

        requires_key = catalog_entry.get("requires_key", True)
        if requires_key and not self.api_key:
            raise ValueError(
                f"API key not set for provider '{self.provider}'. "
                "Enter it in the UI or set it in your .env file."
            )

        self._prompt_mgr = PromptManager()
        self._processor = ResponseProcessor()

    # ------------------------------------------------------------------
    # BaseVisionAdapter interface
    # ------------------------------------------------------------------

    def evaluate(
        self,
        image_path: str,
        question: str,
        answer_type: str | None = None,
    ) -> dict[str, Any]:
        encoded = self._encode_image_with_meta(image_path)
        if encoded is None:
            return self._make_error_response(
                self.API_ERROR,
                message=f"Could not read image: {image_path}",
            )

        image_b64, mime_type, image_bytes, image_sha256 = encoded
        system_prompt = self._prompt_mgr.get_system_prompt()
        prompt = self._prompt_mgr.get_evaluation_prompt(question, answer_type=answer_type)
        last_error = ""

        for attempt in range(1, self.max_retries + 1):
            start = time.time()
            try:
                raw, endpoint_used, http_status = self._dispatch_call(
                    image_b64=image_b64,
                    mime_type=mime_type,
                    system_prompt=system_prompt,
                    prompt=prompt,
                )
                latency_ms = (time.time() - start) * 1000

                parsed = self._processor.parse_response_with_fallback(raw)
                trace = {
                    "is_mock": False,
                    "provider": self.provider,
                    "model": self.model,
                    "endpoint": self._redact_url(endpoint_used),
                    "http_status": http_status,
                    "attempt": attempt,
                    "system_prompt": system_prompt,
                    "user_prompt": prompt,
                    "image_path": image_path,
                    "mime_type": mime_type,
                    "image_bytes": image_bytes,
                    "image_sha256": image_sha256[:16],
                    "ground_truth_included": False,
                    "parse_mode": parsed.get("parse_mode", "unknown"),
                    "raw_response": raw,
                }

                if parsed.get("parse_success") and parsed.get("answer"):
                    return {
                        "answer": parsed["answer"],
                        "explanation": parsed.get("explanation", ""),
                        "confidence": parsed.get("confidence", "medium"),
                        "raw_response": raw,
                        "latency_ms": latency_ms,
                        "status": self.SUCCESS,
                        "trace": trace,
                    }

                return {
                    "answer": parsed.get("answer", ""),
                    "explanation": parsed.get("explanation", "Model returned empty or unparseable output."),
                    "confidence": "low",
                    "raw_response": raw,
                    "latency_ms": latency_ms,
                    "status": self.INVALID_RESPONSE,
                    "trace": trace,
                }

            except requests.Timeout:
                latency_ms = (time.time() - start) * 1000
                last_error = f"Request timed out after {self.timeout}s"
                if attempt == self.max_retries:
                    err = self._make_error_response(
                        self.TIMEOUT, latency_ms=latency_ms, message=last_error,
                    )
                    err["trace"] = self._error_trace(system_prompt, prompt, image_path, last_error)
                    return err
                time.sleep(min(2 ** attempt, 4))

            except requests.HTTPError as exc:
                latency_ms = (time.time() - start) * 1000
                detail = ""
                status_code = None
                if exc.response is not None:
                    status_code = exc.response.status_code
                    detail = exc.response.text[:300]
                last_error = f"HTTP {status_code}: {detail}" if status_code else str(exc)
                # Do not retry auth / bad-request errors
                if status_code in (400, 401, 403, 404) or attempt == self.max_retries:
                    err = self._make_error_response(
                        self.API_ERROR, latency_ms=latency_ms, message=last_error,
                    )
                    err["trace"] = self._error_trace(
                        system_prompt, prompt, image_path, last_error, http_status=status_code
                    )
                    return err
                time.sleep(min(2 ** attempt, 4))

            except requests.RequestException as exc:
                latency_ms = (time.time() - start) * 1000
                last_error = str(exc)
                if attempt == self.max_retries:
                    err = self._make_error_response(
                        self.API_ERROR, latency_ms=latency_ms, message=last_error,
                    )
                    err["trace"] = self._error_trace(system_prompt, prompt, image_path, last_error)
                    return err
                time.sleep(min(2 ** attempt, 4))

            except Exception as exc:
                latency_ms = (time.time() - start) * 1000
                err = self._make_error_response(
                    self.API_ERROR, latency_ms=latency_ms, message=str(exc),
                )
                err["trace"] = self._error_trace(system_prompt, prompt, image_path, str(exc))
                return err

        return self._make_error_response(self.API_ERROR, message=last_error)

    def test_connection(self) -> dict[str, Any]:
        """Send a minimal live probe to verify API connectivity and credentials."""
        start = time.time()
        probe_prompt = (
            'Reply with ONLY this JSON object: {"status": "connected", "model_ok": true}'
        )
        try:
            if self.provider == "google":
                model_name = self.model or "gemini-2.5-flash"
                base = self.base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
                url = f"{base}/models/{model_name}:generateContent?key={self.api_key}"
                payload = {
                    "contents": [{"parts": [{"text": probe_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 60},
                }
                resp = requests.post(url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                raw = parts[0].get("text", "") if parts else ""
                endpoint_used = url
                http_status = resp.status_code

            elif self.provider == "anthropic":
                url = self.base_url or "https://api.anthropic.com/v1/messages"
                headers = {
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": self.model or "claude-sonnet-4-20250514",
                    "max_tokens": 60,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": probe_prompt}],
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                content = data.get("content", [])
                raw = content[0].get("text", "") if content else ""
                endpoint_used = url
                http_status = resp.status_code

            elif self.provider == "ollama":
                url = self.base_url or "http://localhost:11434/api/chat"
                payload = {
                    "model": self.model or "llama3.2-vision",
                    "stream": False,
                    "messages": [{"role": "user", "content": probe_prompt}],
                }
                resp = requests.post(url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                raw = data.get("message", {}).get("content", "")
                endpoint_used = url
                http_status = resp.status_code

            elif self.provider in self.OPENAI_COMPATIBLE_PROVIDERS:
                url = self.base_url or config.PROVIDER_CATALOG.get(self.provider, {}).get(
                    "base_url", "https://api.openai.com/v1/chat/completions"
                )
                headers = {"Content-Type": "application/json"}
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": probe_prompt}],
                }
                if self._is_reasoning_model(self.model):
                    payload["max_completion_tokens"] = 60
                else:
                    payload["max_tokens"] = 60
                    payload["temperature"] = 0.0
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices", [])
                raw = choices[0].get("message", {}).get("content", "") if choices else ""
                endpoint_used = url
                http_status = resp.status_code
            else:
                return {
                    "ok": False,
                    "message": f"Unsupported provider: {self.provider}",
                    "latency_ms": (time.time() - start) * 1000,
                }

            return {
                "ok": True,
                "provider": self.provider,
                "model": self.model,
                "endpoint": self._redact_url(endpoint_used),
                "http_status": http_status,
                "latency_ms": round((time.time() - start) * 1000, 1),
                "raw_response": raw,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model,
                "latency_ms": round((time.time() - start) * 1000, 1),
                "message": str(exc),
            }

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model or f"{self.provider}-default",
            "provider": self.provider,
            "is_mock": False,
        }

    # ------------------------------------------------------------------
    # Provider dispatch & call methods
    # ------------------------------------------------------------------

    def _dispatch_call(
        self,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        prompt: str,
    ) -> tuple[str, str, int]:
        if self.provider == "google":
            return self._call_gemini(image_b64, mime_type, system_prompt, prompt)
        if self.provider in self.OPENAI_COMPATIBLE_PROVIDERS:
            return self._call_openai_compatible(image_b64, mime_type, system_prompt, prompt)
        if self.provider == "anthropic":
            return self._call_anthropic(image_b64, mime_type, system_prompt, prompt)
        if self.provider == "ollama":
            return self._call_ollama(image_b64, system_prompt, prompt)
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_gemini(
        self,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        prompt: str,
    ) -> tuple[str, str, int]:
        """Call Google Gemini generateContent API."""
        model_name = self.model or "gemini-2.5-flash"
        base = self.base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{model_name}:generateContent?key={self.api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": image_b64}},
                ],
            }],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 700,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        if resp.status_code == 400 and "responseMimeType" in resp.text:
            payload["generationConfig"].pop("responseMimeType", None)
            resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return "", url, resp.status_code
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return text, url, resp.status_code

    def _call_openai_compatible(
        self,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        prompt: str,
    ) -> tuple[str, str, int]:
        """Call OpenAI, OpenRouter, Groq, xAI, or custom OpenAI-compatible vision API."""
        default_url = config.PROVIDER_CATALOG.get(self.provider, {}).get(
            "base_url", "https://api.openai.com/v1/chat/completions"
        )
        url = self.base_url or default_url
        model_name = self.model or config.PROVIDER_CATALOG.get(self.provider, {}).get(
            "default_model", "gpt-4o"
        )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://visbench-ai.local"
            headers["X-Title"] = "VisBench AI"

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_b64}",
                            },
                        },
                    ],
                },
            ],
        }

        if self._is_reasoning_model(model_name):
            payload["max_completion_tokens"] = 800
        else:
            payload["max_tokens"] = 700
            payload["temperature"] = 0.0

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return "", url, resp.status_code
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(
                item.get("text", "") for item in content if isinstance(item, dict)
            )
        return str(content), url, resp.status_code

    def _call_anthropic(
        self,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        prompt: str,
    ) -> tuple[str, str, int]:
        """Call Anthropic Messages API with vision."""
        url = self.base_url or "https://api.anthropic.com/v1/messages"
        model_name = self.model or "claude-sonnet-4-20250514"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model_name,
            "max_tokens": 700,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content", [])
        text = "".join(
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        )
        return text, url, resp.status_code

    def _call_ollama(
        self,
        image_b64: str,
        system_prompt: str,
        prompt: str,
    ) -> tuple[str, str, int]:
        """Call local Ollama /api/chat endpoint with vision."""
        url = self.base_url or "http://localhost:11434/api/chat"
        model_name = self.model or "llama3.2-vision"
        payload = {
            "model": model_name,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                },
            ],
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        return str(text), url, resp.status_code

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_reasoning_model(model_name: str) -> bool:
        m = model_name.lower()
        return m.startswith(("o1", "o3", "o4")) or "/o1" in m or "/o3" in m or "/o4" in m

    @staticmethod
    def _redact_url(url: str) -> str:
        if "key=" in url:
            prefix, _, rest = url.partition("key=")
            tail = "&" + rest.split("&", 1)[1] if "&" in rest else ""
            return f"{prefix}key=***REDACTED***{tail}"
        return url

    def _error_trace(
        self,
        system_prompt: str,
        prompt: str,
        image_path: str,
        error_msg: str,
        http_status: int | None = None,
    ) -> dict[str, Any]:
        return {
            "is_mock": False,
            "provider": self.provider,
            "model": self.model,
            "endpoint": self._redact_url(self.base_url),
            "http_status": http_status,
            "system_prompt": system_prompt,
            "user_prompt": prompt,
            "image_path": image_path,
            "ground_truth_included": False,
            "error": error_msg,
        }

    @staticmethod
    def _encode_image(image_path: str) -> str | None:
        """Read an image file and return its base64 encoding."""
        p = Path(image_path)
        if not p.exists():
            return None
        return base64.b64encode(p.read_bytes()).decode("utf-8")

    @staticmethod
    def _encode_image_with_meta(image_path: str) -> tuple[str, str, int, str] | None:
        """Read image file and return ``(base64_str, mime_type, byte_len, sha256)``."""
        p = Path(image_path)
        if not p.exists():
            return None
        raw_bytes = p.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(p))
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/png"
        sha = hashlib.sha256(raw_bytes).hexdigest()
        return base64.b64encode(raw_bytes).decode("utf-8"), mime_type, len(raw_bytes), sha
