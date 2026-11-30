"""
VisBench AI — Mock vision adapter.

Simulates AI responses for pipeline testing.  Results are CLEARLY LABELED
as mock and must never be presented as real model performance.
"""

from __future__ import annotations

import random
import time
from typing import Any

from .base_adapter import BaseVisionAdapter


class MockVisionAdapter(BaseVisionAdapter):
    """Deterministic mock adapter for testing the evaluation pipeline.

    ⚠️  MOCK ADAPTER — results do not reflect real AI model performance.
    """

    def __init__(
        self,
        accuracy: float = 0.7,
        error_rate: float = 0.05,
        timeout_rate: float = 0.02,
        seed: int | None = None,
    ) -> None:
        self._accuracy = accuracy
        self._error_rate = error_rate
        self._timeout_rate = timeout_rate
        self._rng = random.Random(seed)
        self._call_count = 0

    # ------------------------------------------------------------------
    # BaseVisionAdapter interface
    # ------------------------------------------------------------------

    def evaluate(self, image_path: str, question: str) -> dict[str, Any]:
        self._call_count += 1
        start = time.time()

        # Simulate latency 100-500 ms
        latency_ms = self._rng.uniform(100, 500)
        time.sleep(latency_ms / 5000)  # keep tests fast

        # Decide outcome
        roll = self._rng.random()

        # Simulate timeout
        if roll < self._timeout_rate:
            return self._make_error_response(
                self.TIMEOUT,
                latency_ms=latency_ms,
                message="[MOCK] Simulated timeout",
            )

        # Simulate API error
        if roll < self._timeout_rate + self._error_rate:
            return self._make_error_response(
                self.API_ERROR,
                latency_ms=latency_ms,
                message="[MOCK] Simulated API error",
            )

        # Generate answer — correct with probability self._accuracy
        is_correct_roll = self._rng.random() < self._accuracy

        if is_correct_roll:
            # Return the "correct" answer placeholder
            answer = self._extract_likely_answer(question)
            confidence = "high"
        else:
            answer = self._generate_wrong_answer(question)
            confidence = self._rng.choice(["medium", "low"])

        return {
            "answer": answer,
            "explanation": f"[MOCK] Simulated response (call #{self._call_count})",
            "confidence": confidence,
            "raw_response": f'{{"answer": "{answer}", "explanation": "[MOCK]", "confidence": "{confidence}"}}',
            "latency_ms": latency_ms,
            "status": self.SUCCESS,
        }

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": "MockVision v1.0",
            "provider": "mock",
            "is_mock": True,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_likely_answer(question: str) -> str:
        """Return a plausible mock answer based on the question text."""
        q = question.lower()
        if "how many" in q:
            return "5"
        if "highest" in q or "largest" in q or "maximum" in q:
            return "Category A"
        if "lowest" in q or "smallest" in q or "minimum" in q:
            return "Category B"
        if "total" in q:
            return "500"
        if "average" in q:
            return "100"
        if "difference" in q:
            return "50"
        if "increasing" in q or "decreasing" in q or "stable" in q or "trend" in q:
            return "increasing"
        if "color" in q or "colour" in q:
            return "red"
        if "missing" in q or "?" in q:
            return "blue"
        return "Mock Answer"

    def _generate_wrong_answer(self, question: str) -> str:
        """Return a plausible but incorrect mock answer."""
        q = question.lower()
        if "how many" in q:
            return str(self._rng.randint(1, 10))
        if "highest" in q or "lowest" in q:
            return self._rng.choice(["Region X", "Product Z", "Category C"])
        if "total" in q or "average" in q or "difference" in q:
            return str(self._rng.randint(10, 999))
        if "trend" in q:
            return self._rng.choice(["increasing", "decreasing", "stable"])
        if "color" in q or "missing" in q:
            return self._rng.choice(["red", "blue", "green", "yellow"])
        return "Wrong Mock Answer"
