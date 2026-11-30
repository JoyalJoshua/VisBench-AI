"""
VisBench AI — Database manager.

Provides SQLite connection management, schema creation, and foreign-key
enforcement.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from config import DATABASE_PATH


class DatabaseManager:
    """Thread-safe SQLite database manager."""

    _local = threading.local()

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = str(db_path or DATABASE_PATH)

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------
    def get_connection(self) -> sqlite3.Connection:
        """Return a thread-local connection with foreign keys enabled."""
        conn = getattr(self._local, "connection", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.row_factory = sqlite3.Row
            self._local.connection = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "connection", None)
        if conn is not None:
            conn.close()
            self._local.connection = None

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    def initialize_database(self) -> None:
        """Create all tables if they do not exist."""
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id         TEXT PRIMARY KEY,
                category        TEXT NOT NULL,
                difficulty      TEXT NOT NULL,
                question        TEXT NOT NULL,
                image_path      TEXT NOT NULL,
                answer_type     TEXT NOT NULL DEFAULT 'text',
                seed            INTEGER NOT NULL,
                generator_version TEXT NOT NULL,
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS task_answer_keys (
                task_id             TEXT PRIMARY KEY,
                ground_truth        TEXT NOT NULL,
                source_metadata     TEXT,
                validation_status   TEXT NOT NULL DEFAULT 'pending',
                FOREIGN KEY (task_id) REFERENCES tasks(task_id)
                    ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_runs (
                run_id          TEXT PRIMARY KEY,
                model_name      TEXT NOT NULL,
                provider        TEXT NOT NULL,
                dataset_version TEXT,
                started_at      TEXT,
                completed_at    TEXT,
                status          TEXT NOT NULL DEFAULT 'pending',
                config          TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_results (
                result_id           TEXT PRIMARY KEY,
                run_id              TEXT NOT NULL,
                task_id             TEXT NOT NULL,
                ai_response         TEXT,
                normalized_response TEXT,
                is_correct          INTEGER,
                evaluation_status   TEXT NOT NULL,
                error_category      TEXT,
                latency_ms          REAL,
                scored_at           TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (run_id) REFERENCES model_runs(run_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (task_id) REFERENCES tasks(task_id)
                    ON DELETE CASCADE,
                UNIQUE (run_id, task_id)
            )
        """)

        conn.commit()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------
    def __enter__(self) -> "DatabaseManager":
        self.get_connection()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.close()

    def __bool__(self) -> bool:
        return True
