"""
VisBench AI — Data models.

Lightweight dataclasses that mirror the SQLite schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


@dataclass
class Task:
    """A single visual reasoning task."""

    task_id: str
    category: str
    difficulty: str
    question: str
    image_path: str
    answer_type: str = "text"
    seed: int = 0
    generator_version: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: Any) -> "Task":
        return cls(
            task_id=row["task_id"],
            category=row["category"],
            difficulty=row["difficulty"],
            question=row["question"],
            image_path=row["image_path"],
            answer_type=row["answer_type"],
            seed=row["seed"],
            generator_version=row["generator_version"],
            created_at=row["created_at"],
        )


@dataclass
class AnswerKey:
    """Private ground-truth answer for a task."""

    task_id: str
    ground_truth: str
    source_metadata: dict[str, Any] = field(default_factory=dict)
    validation_status: str = "pending"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["source_metadata"] = json.dumps(d["source_metadata"])
        return d

    @classmethod
    def from_row(cls, row: Any) -> "AnswerKey":
        meta_raw = row["source_metadata"]
        if isinstance(meta_raw, str):
            try:
                meta = json.loads(meta_raw)
            except (json.JSONDecodeError, TypeError):
                meta = {}
        else:
            meta = meta_raw or {}
        return cls(
            task_id=row["task_id"],
            ground_truth=row["ground_truth"],
            source_metadata=meta,
            validation_status=row["validation_status"],
        )


@dataclass
class ModelRun:
    """A benchmark evaluation run."""

    run_id: str
    model_name: str
    provider: str
    dataset_version: str = ""
    started_at: str | None = None
    completed_at: str | None = None
    status: str = "pending"
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config"] = json.dumps(d["config"])
        return d

    @classmethod
    def from_row(cls, row: Any) -> "ModelRun":
        cfg_raw = row["config"]
        if isinstance(cfg_raw, str):
            try:
                cfg = json.loads(cfg_raw)
            except (json.JSONDecodeError, TypeError):
                cfg = {}
        else:
            cfg = cfg_raw or {}
        return cls(
            run_id=row["run_id"],
            model_name=row["model_name"],
            provider=row["provider"],
            dataset_version=row["dataset_version"] or "",
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            status=row["status"],
            config=cfg,
        )


@dataclass
class EvaluationResult:
    """Single evaluation result for one task in one run."""

    result_id: str
    run_id: str
    task_id: str
    ai_response: str = ""
    normalized_response: str = ""
    is_correct: bool | None = None
    evaluation_status: str = "pending"
    error_category: str | None = None
    latency_ms: float | None = None
    scored_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: Any) -> "EvaluationResult":
        is_correct_raw = row["is_correct"]
        if is_correct_raw is None:
            is_correct = None
        else:
            is_correct = bool(is_correct_raw)
        return cls(
            result_id=row["result_id"],
            run_id=row["run_id"],
            task_id=row["task_id"],
            ai_response=row["ai_response"] or "",
            normalized_response=row["normalized_response"] or "",
            is_correct=is_correct,
            evaluation_status=row["evaluation_status"],
            error_category=row["error_category"],
            latency_ms=row["latency_ms"],
            scored_at=row["scored_at"],
        )
