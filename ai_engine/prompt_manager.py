"""
VisBench AI — Prompt management for vision evaluation tasks.

Manages system prompts, evaluation prompts, and prompt versioning
based on the VisBench blueprint.
"""

from __future__ import annotations

from string import Template
from typing import Dict


class PromptManager:
    """Builds and formats prompts used by vision adapters."""

    PROMPT_VERSION: str = "1.1.0"

    # ------------------------------------------------------------------
    # Core templates
    # ------------------------------------------------------------------

    _SYSTEM_PROMPT: str = (
        "You are an expert data-visualization and visual-reasoning analyst. "
        "You will be shown an image together with a question. "
        "Examine every axis, tick mark, data label, legend, percentage, shape, "
        "color, and pattern rule carefully and verify any arithmetic step by step "
        "in your explanation before giving the final answer. "
        "Always return your response as a single valid JSON object with exactly three keys: "
        '"answer", "explanation", and "confidence". '
        'The "answer" field must contain ONLY the concise direct answer with no extra sentence or commentary. '
        'The "explanation" field should concisely show how you read the image and calculated the answer. '
        'The "confidence" field must be one of "high", "medium", or "low".'
    )

    _EVALUATION_TEMPLATE: str = (
        "Examine the provided image carefully and answer the question.\n\n"
        "Question: {question}\n"
        "{type_hint}"
        "\nInstructions:\n"
        "1. Read all titles, axis labels, legends, data labels, percentages, shapes, and colors directly from the image.\n"
        "2. Double-check any counting or arithmetic in your reasoning.\n"
        "3. Return ONLY a valid JSON object with these exact keys:\n"
        '   - "answer": ONLY the direct final answer (string).\n'
        '   - "explanation": Brief step-by-step justification from the image.\n'
        '   - "confidence": One of "high", "medium", or "low".\n\n'
        "Return ONLY the JSON object, with no markdown fences or extra text outside the JSON."
    )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_system_prompt(self) -> str:
        """Return the system-level prompt sent before every evaluation."""
        return self._SYSTEM_PROMPT

    def get_evaluation_prompt(
        self,
        question: str,
        answer_type: str | None = None,
    ) -> str:
        """Return the user/evaluation prompt for a given *question*.

        Parameters
        ----------
        question:
            The natural-language question about the image.
        answer_type:
            Optional hint (``"numeric"`` or ``"text"``) to tighten answer
            formatting for higher evaluation accuracy.
        """
        type_hint = ""
        if answer_type == "numeric":
            type_hint = (
                "Format rule: The \"answer\" value must be a single exact number "
                "(e.g. \"42\" or \"15.2\"), without extra words, units, or symbols.\n"
            )
        elif answer_type == "text":
            type_hint = (
                "Format rule: The \"answer\" value must match the exact label, color, "
                "trend word (increasing/decreasing/stable), or comma-separated singular "
                "noun list shown in the image, without extra commentary.\n"
            )

        return self._EVALUATION_TEMPLATE.format(
            question=question,
            type_hint=type_hint,
        )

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
