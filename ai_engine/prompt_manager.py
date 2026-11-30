"""
VisBench AI — Prompt management for vision evaluation tasks.

Manages system prompts, evaluation prompts, and prompt versioning
based on the VisBench blueprint (Section 8.2).
"""

from __future__ import annotations

from string import Template
from typing import Dict


class PromptManager:
    """Builds and formats prompts used by vision adapters."""

    PROMPT_VERSION: str = "1.0.0"

    # ------------------------------------------------------------------
    # Core templates
    # ------------------------------------------------------------------

    _SYSTEM_PROMPT: str = (
        "You are an expert data-visualization analyst. "
        "You will be shown a chart or graph image together with a question. "
        "Analyze the image carefully, then answer the question. "
        "Always return your response as a JSON object with exactly three keys: "
        '"answer", "explanation", and "confidence". '
        'The "answer" field should contain only the direct answer. '
        'The "explanation" field should describe how you derived the answer. '
        'The "confidence" field must be one of "high", "medium", or "low".'
    )

    _EVALUATION_TEMPLATE: str = (
        "Look at the provided chart/graph image and answer the following question.\n\n"
        "Question: {question}\n\n"
        "Instructions:\n"
        "1. Carefully examine the chart, including axes, labels, legends, and data points.\n"
        "2. Provide your answer in a JSON object with these exact keys:\n"
        '   - "answer": Your direct answer to the question (string).\n'
        '   - "explanation": A brief explanation of how you arrived at the answer.\n'
        '   - "confidence": One of "high", "medium", or "low".\n\n'
        "Return ONLY the JSON object, with no additional text before or after it."
    )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_system_prompt(self) -> str:
        """Return the system-level prompt sent before every evaluation."""
        return self._SYSTEM_PROMPT

    def get_evaluation_prompt(self, question: str) -> str:
        """Return the user/evaluation prompt for a given *question*.

        Parameters
        ----------
        question:
            The natural-language question about the chart image.

        Returns
        -------
        str
            Fully-rendered prompt text ready to send to the model.
        """
        return self._EVALUATION_TEMPLATE.format(question=question)

    def format_prompt(self, template: str, **kwargs: str) -> str:
        """Substitute *kwargs* into *template* using ``str.format``.

        Falls back to ``string.Template`` safe-substitution when
        ``str.format`` raises, so callers can use either ``{key}`` or
        ``$key`` style placeholders.
        """
        try:
            return template.format(**kwargs)
        except (KeyError, IndexError):
            return Template(template).safe_substitute(**kwargs)

    def get_prompt_info(self) -> Dict[str, str]:
        """Return metadata about the current prompt set."""
        return {
            "version": self.PROMPT_VERSION,
            "system_prompt_length": str(len(self._SYSTEM_PROMPT)),
            "evaluation_template_length": str(len(self._EVALUATION_TEMPLATE)),
        }
