"""
VisBench AI — Central configuration module.

Loads settings from environment variables (.env) with sensible defaults
for local development.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env from project root (if present)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------------
APP_NAME: str = os.getenv("APP_NAME", "VisBench AI")
APP_VERSION: str = "1.0.0"
ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = _PROJECT_ROOT
DATABASE_PATH: Path = _PROJECT_ROOT / "visbench.db"
GENERATED_DIR: Path = _PROJECT_ROOT / "generated"
DATASETS_DIR: Path = _PROJECT_ROOT / "datasets"
EXPORTS_DIR: Path = _PROJECT_ROOT / "reports" / "exports"

# Ensure runtime directories exist
GENERATED_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# AI provider settings
# ---------------------------------------------------------------------------
AI_PROVIDER: str = os.getenv("AI_PROVIDER", "mock")
AI_API_KEY: str = os.getenv("AI_API_KEY", "")
AI_MODEL: str = os.getenv("AI_MODEL", "")
AI_API_BASE_URL: str = os.getenv("AI_API_BASE_URL", "")
AI_TIMEOUT_SECONDS: int = int(os.getenv("AI_TIMEOUT_SECONDS", "30"))
AI_MAX_RETRIES: int = int(os.getenv("AI_MAX_RETRIES", "2"))

# ---------------------------------------------------------------------------
# Generator settings
# ---------------------------------------------------------------------------
GENERATOR_VERSION: str = "1.0.0"
DEFAULT_IMAGE_WIDTH: int = 800
DEFAULT_IMAGE_HEIGHT: int = 500
DEFAULT_DPI: int = 100

# ---------------------------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------------------------
NUMERIC_TOLERANCE: float = float(os.getenv("NUMERIC_TOLERANCE", "0.01"))
DEFAULT_TIMEOUT_MS: int = int(os.getenv("DEFAULT_TIMEOUT_MS", "30000"))

# ---------------------------------------------------------------------------
# Dashboard settings
# ---------------------------------------------------------------------------
STREAMLIT_PAGE_TITLE: str = APP_NAME
STREAMLIT_PAGE_ICON: str = "🔬"
STREAMLIT_LAYOUT: str = "wide"
