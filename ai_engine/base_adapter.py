"""
VisBench AI — Abstract base class for all vision model adapters.

Every concrete adapter (mock, Gemini, GPT-4V, …) must subclass
`BaseVisionAdapter` and implement the two abstract methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict


class BaseVisionAdapter(ABC):
    """Base class that every vision adapter must implement."""

    # ------------------------------------------------------------------
    # Status constants returned in the ``status`` field of evaluate()
    # ------------------------------------------------------------------
    SUCCESS: str = "success"
    API_ERROR: str = "api_error"
    TIMEOUT: str = "timeout"
    INVALID_RESPONSE: str = "invalid_response"

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def evaluate(self, image_path: str, question: str) -> Dict[str, object]:
        """Run vision evaluation on *image_path* given the *question*.

        Returns
        -------
        dict
            {
                "answer": str,
                "explanation": str,
                "confidence": str,          # "high" | "medium" | "low"
                "raw_response": str,
                "latency_ms": float,
                "status": str,              # one of the class constants
            }
        """

    @abstractmethod
    def get_model_info(self) -> Dict[str, object]:
        """Return metadata about the underlying model.

        Returns
        -------
        dict
            {
                "model_name": str,
                "provider": str,
                "is_mock": bool,
            }
        """

    # ------------------------------------------------------------------
    # Convenience helpers available to all adapters
    # ------------------------------------------------------------------

    def _make_error_response(
        self,
        status: str,
        *,
        latency_ms: float = 0.0,
        raw_response: str = "",
        message: str = "",
    ) -> Dict[str, object]:
        """Build a standard error-response dict."""
        return {
            "answer": "",
            "explanation": message or f"Evaluation failed with status: {status}",
            "confidence": "low",
            "raw_response": raw_response,
            "latency_ms": latency_ms,
            "status": status,
        }

    def __repr__(self) -> str:
        info = self.get_model_info()
        return (
            f"<{self.__class__.__name__} "
            f"model={info.get('model_name', '?')} "
            f"provider={info.get('provider', '?')}>"
        )
