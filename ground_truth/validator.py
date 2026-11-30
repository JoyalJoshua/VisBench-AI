"""
VisBench AI — Task validator.

Validates that image, question, and answer are consistent before marking
a task ready for evaluation.
"""

from __future__ import annotations

import os
from typing import Any


class TaskValidator:
    """Validate task completeness and consistency."""

    def validate_task(
        self,
        task_data: dict[str, Any],
        question_data: dict[str, Any],
        answer_data: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Returns ``{"is_valid": bool, "validation_status": str, "issues": [str]}``.
        """
        issues: list[str] = []

        # Image exists
        image_path = task_data.get("image_path", "")
        if not image_path or not os.path.exists(image_path):
            issues.append(f"Image file not found: {image_path}")

        # Question present
        question = question_data.get("question", "")
        if not question or not question.strip():
            issues.append("Question is empty")

        # Ground truth present
        gt = answer_data.get("ground_truth")
        if gt is None or (isinstance(gt, str) and not gt.strip()):
            issues.append("Ground truth is empty")

        # Answer type present
        if not question_data.get("answer_type"):
            issues.append("Answer type missing")

        # Confidence
        if answer_data.get("confidence") != "verified":
            issues.append("Answer confidence is not 'verified'")

        is_valid = len(issues) == 0
        status = "valid" if is_valid else "invalid"

        return {
            "is_valid": is_valid,
            "validation_status": status,
            "issues": issues,
        }

    def validate_consistency(
        self,
        task_data: dict[str, Any],
        question: str,
        ground_truth: str,
    ) -> bool:
        """Quick check that required fields are non-empty."""
        return bool(
            task_data.get("image_path")
            and question
            and ground_truth
        )
