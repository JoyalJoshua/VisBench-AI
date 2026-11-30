"""
VisBench AI — Answer repository.

Thin wrapper around the database layer for answer-key storage.
Private answer keys must NEVER be included in model-facing payloads.
"""

from __future__ import annotations

from typing import Any

from database.db import DatabaseManager
from database.models import AnswerKey
from database.repositories import TaskRepository


class AnswerRepository:
    """Store and retrieve private ground-truth answer keys."""

    def __init__(self, db: DatabaseManager) -> None:
        self._repo = TaskRepository(db)

    def store_answer_key(
        self,
        task_id: str,
        ground_truth: str,
        source_metadata: dict[str, Any],
        validation_status: str = "valid",
    ) -> None:
        key = AnswerKey(
            task_id=task_id,
            ground_truth=ground_truth,
            source_metadata=source_metadata,
            validation_status=validation_status,
        )
        self._repo.save_answer_key(key)

    def get_answer_key(self, task_id: str) -> dict[str, Any] | None:
        key = self._repo.get_answer_key(task_id)
        if key is None:
            return None
        return {
            "task_id": key.task_id,
            "ground_truth": key.ground_truth,
            "source_metadata": key.source_metadata,
            "validation_status": key.validation_status,
        }
