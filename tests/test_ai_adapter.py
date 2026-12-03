"""
VisBench AI — Test suite for AI adapters.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ai_engine.mock_adapter import MockVisionAdapter
from ai_engine.api_adapter import APIVisionAdapter
from ai_engine.base_adapter import BaseVisionAdapter
from ai_engine.prompt_manager import PromptManager
from ai_engine.response_processor import ResponseProcessor
import config


class TestMockAdapter:
    def test_returns_success(self):
        adapter = MockVisionAdapter(seed=42, error_rate=0, timeout_rate=0)
        result = adapter.evaluate("dummy.png", "What is the highest?")
        assert result["status"] == "success"
        assert result["answer"]
        assert result["latency_ms"] > 0

    def test_model_info(self):
        adapter = MockVisionAdapter()
        info = adapter.get_model_info()
        assert info["is_mock"] is True
        assert info["provider"] == "mock"

    def test_deterministic_with_seed(self):
        a = MockVisionAdapter(seed=42, error_rate=0, timeout_rate=0)
        b = MockVisionAdapter(seed=42, error_rate=0, timeout_rate=0)
        r1 = a.evaluate("img.png", "question")
        r2 = b.evaluate("img.png", "question")
        assert r1["answer"] == r2["answer"]

    def test_simulates_errors(self):
        adapter = MockVisionAdapter(seed=1, error_rate=1.0, timeout_rate=0)
        result = adapter.evaluate("img.png", "question")
        assert result["status"] in ("api_error", "timeout")

    def test_simulates_timeouts(self):
        adapter = MockVisionAdapter(seed=1, timeout_rate=1.0)
        result = adapter.evaluate("img.png", "question")
        assert result["status"] == "timeout"


class TestPromptManager:
    def test_evaluation_prompt_contains_question(self):
        pm = PromptManager()
        prompt = pm.get_evaluation_prompt("What is the highest value?")
        assert "What is the highest value?" in prompt

    def test_system_prompt_non_empty(self):
        pm = PromptManager()
        assert len(pm.get_system_prompt()) > 50

    def test_format_prompt(self):
        pm = PromptManager()
        result = pm.format_prompt("Hello {name}", name="World")
        assert result == "Hello World"

    def test_prompt_version(self):
        assert PromptManager.PROMPT_VERSION


class TestResponseProcessor:
    def test_parse_valid_json(self):
        rp = ResponseProcessor()
        raw = '{"answer": "Furniture", "explanation": "It is the highest", "confidence": "high"}'
        parsed = rp.parse_response(raw)
        assert parsed["parse_success"] is True
        assert parsed["answer"] == "Furniture"

    def test_parse_json_in_code_block(self):
        rp = ResponseProcessor()
        raw = '```json\n{"answer": "42", "explanation": "sum", "confidence": "medium"}\n```'
        parsed = rp.parse_response(raw)
        assert parsed["parse_success"] is True
        assert parsed["answer"] == "42"

    def test_parse_empty_string(self):
        rp = ResponseProcessor()
        parsed = rp.parse_response("")
        assert parsed["parse_success"] is False

    def test_parse_with_extra_text(self):
        rp = ResponseProcessor()
        raw = 'Here is my answer:\n{"answer": "blue", "explanation": "color", "confidence": "high"}\nThanks!'
        parsed = rp.parse_response(raw)
        assert parsed["parse_success"] is True
        assert parsed["answer"] == "blue"

    def test_validate_valid(self):
        rp = ResponseProcessor()
        assert rp.validate_response({"answer": "X", "explanation": "Y", "confidence": "high", "parse_success": True})

    def test_validate_invalid_missing_field(self):
        rp = ResponseProcessor()
        assert not rp.validate_response({"answer": "", "explanation": "", "confidence": "", "parse_success": True})

    def test_parse_list_answer_and_fallback_text(self):
        rp = ResponseProcessor()
        parsed_list = rp.parse_response('{"answer": ["circle", "square"], "explanation": "seen", "confidence": "high"}')
        assert parsed_list["answer"] == "circle, square"

        fallback = rp.parse_response_with_fallback("Answer: Furniture")
        assert fallback["parse_success"] is True
        assert fallback["answer"] == "Furniture"
        assert fallback["parse_mode"] == "fallback_text"


class TestMultiProviderAPIVisionAdapter:
    def test_catalog_has_multiple_providers_and_models(self):
        real_providers = [p for p in config.PROVIDER_CATALOG if p != "mock"]
        assert len(real_providers) >= 7
        assert len(config.PROVIDER_CATALOG["google"]["models"]) >= 4
        assert len(config.PROVIDER_CATALOG["openai"]["models"]) >= 4
        assert "anthropic" in config.PROVIDER_CATALOG
        assert "openrouter" in config.PROVIDER_CATALOG
        assert "groq" in config.PROVIDER_CATALOG
        assert "ollama" in config.PROVIDER_CATALOG

    def test_ollama_does_not_require_key(self):
        adapter = APIVisionAdapter(provider="ollama", model="llama3.2-vision")
        info = adapter.get_model_info()
        assert info["provider"] == "ollama"
        assert info["model_name"] == "llama3.2-vision"
        assert info["is_mock"] is False

    def test_evaluate_returns_trace_and_redacts_key(self, tmp_path, monkeypatch):
        img = tmp_path / "chart.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfakeimg")

        class FakeResp:
            status_code = 200
            text = '{"candidates":[{"content":{"parts":[{"text":"{\\"answer\\": \\"Furniture\\", \\"explanation\\": \\"tallest bar\\", \\"confidence\\": \\"high\\"}"}]}}]}'

            def raise_for_status(self):
                return None

            def json(self):
                import json
                return json.loads(self.text)

        monkeypatch.setattr("requests.post", lambda *a, **kw: FakeResp())

        adapter = APIVisionAdapter(provider="google", api_key="secret-test-key", model="gemini-2.5-flash")
        res = adapter.evaluate(str(img), "Which category is highest?", answer_type="text")
        assert res["status"] == "success"
        assert res["answer"] == "Furniture"
        assert res["trace"]["ground_truth_included"] is False
        assert res["trace"]["http_status"] == 200
        assert "secret-test-key" not in res["trace"]["endpoint"]
        assert "***REDACTED***" in res["trace"]["endpoint"]
        assert res["trace"]["image_bytes"] == len(b"\x89PNG\r\n\x1a\nfakeimg")

    def test_anthropic_dispatch(self, tmp_path, monkeypatch):
        img = tmp_path / "chart.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfakeimg")

        class FakeAnthropicResp:
            status_code = 200
            text = ""

            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "content": [
                        {"type": "text", "text": '{"answer": "42", "explanation": "read from bar", "confidence": "high"}'}
                    ]
                }

        monkeypatch.setattr("requests.post", lambda *a, **kw: FakeAnthropicResp())

        adapter = APIVisionAdapter(provider="anthropic", api_key="anth-key", model="claude-sonnet-4-20250514")
        res = adapter.evaluate(str(img), "What is the value?", answer_type="numeric")
        assert res["status"] == "success"
        assert res["answer"] == "42"
        assert res["trace"]["provider"] == "anthropic"
