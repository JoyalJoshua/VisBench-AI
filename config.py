"""
VisBench AI — Central configuration module.

Loads settings from environment variables (.env) with sensible defaults
for local development, and defines the supported vision AI provider and
model catalog.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env from project root (if present)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env", override=True)

# ---------------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------------
APP_NAME: str = os.getenv("APP_NAME", "VisBench AI")
APP_VERSION: str = "1.1.0"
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
AI_TIMEOUT_SECONDS: int = int(os.getenv("AI_TIMEOUT_SECONDS", "45"))
AI_MAX_RETRIES: int = int(os.getenv("AI_MAX_RETRIES", "2"))

# Optional per-provider environment keys
PROVIDER_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "AI_API_KEY"),
    "openai": ("OPENAI_API_KEY", "AI_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "AI_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY", "AI_API_KEY"),
    "groq": ("GROQ_API_KEY", "AI_API_KEY"),
    "xai": ("XAI_API_KEY", "AI_API_KEY"),
    "ollama": ("OLLAMA_API_KEY",),
    "custom": ("CUSTOM_API_KEY", "AI_API_KEY"),
    "mock": (),
}

# Supported Vision AI Providers & Models Catalog
PROVIDER_CATALOG: dict[str, dict[str, Any]] = {
    "google": {
        "label": "Google Gemini",
        "requires_key": True,
        "default_model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "models": [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-1.5-pro",
        ],
    },
    "openai": {
        "label": "OpenAI Vision",
        "requires_key": True,
        "default_model": "gpt-4o",
        "base_url": "https://api.openai.com/v1/chat/completions",
        "models": [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4.1",
            "gpt-4.1-mini",
            "o4-mini",
        ],
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "requires_key": True,
        "default_model": "claude-sonnet-4-20250514",
        "base_url": "https://api.anthropic.com/v1/messages",
        "models": [
            "claude-sonnet-4-20250514",
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
        ],
    },
    "openrouter": {
        "label": "OpenRouter (Multi-Model)",
        "requires_key": True,
        "default_model": "google/gemini-2.5-flash",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "models": [
            "google/gemini-2.5-flash",
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4",
            "meta-llama/llama-3.2-90b-vision-instruct",
            "qwen/qwen2.5-vl-72b-instruct",
        ],
    },
    "groq": {
        "label": "Groq Vision",
        "requires_key": True,
        "default_model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "models": [
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "llama-3.2-90b-vision-preview",
            "llama-3.2-11b-vision-preview",
        ],
    },
    "xai": {
        "label": "xAI Grok Vision",
        "requires_key": True,
        "default_model": "grok-2-vision-1212",
        "base_url": "https://api.x.ai/v1/chat/completions",
        "models": [
            "grok-2-vision-1212",
        ],
    },
    "ollama": {
        "label": "Ollama (Local Vision)",
        "requires_key": False,
        "default_model": "llama3.2-vision",
        "base_url": "http://localhost:11434/api/chat",
        "models": [
            "llama3.2-vision",
            "qwen2.5vl",
            "llava",
            "gemma3",
        ],
    },
    "custom": {
        "label": "Custom OpenAI-Compatible",
        "requires_key": False,
        "default_model": "custom-vision-model",
        "base_url": "http://localhost:8000/v1/chat/completions",
        "models": [
            "custom-vision-model",
        ],
    },
    "mock": {
        "label": "Mock Vision (Pipeline Testing Only)",
        "requires_key": False,
        "default_model": "MockVision v1.0",
        "base_url": "local://mock",
        "models": [
            "MockVision v1.0",
        ],
    },
}


def get_api_key_for_provider(provider: str) -> str:
    """Resolve the API key for *provider* from environment variables."""
    for env_var in PROVIDER_ENV_KEYS.get(provider, ("AI_API_KEY",)):
        val = os.getenv(env_var, "").strip()
        if val:
            return val
    return ""


# ---------------------------------------------------------------------------
# Generator settings
# ---------------------------------------------------------------------------
GENERATOR_VERSION: str = "1.1.0"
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
STREAMLIT_PAGE_ICON: str = "VB"
STREAMLIT_LAYOUT: str = "wide"
