"""
VisBench AI — Settings Page

Configure application settings, API keys, and system preferences.
"""

from __future__ import annotations

import streamlit as st
import os
from pathlib import Path

import config
from database.db import DatabaseManager


def render() -> None:
    """Render the settings page."""
    st.markdown("# ⚙️ Settings")
    st.caption("Application configuration and system information")
    st.divider()

    tab_general, tab_ai, tab_db, tab_about = st.tabs([
        "🔧 General",
        "🤖 AI Provider",
        "🗄️ Database",
        "ℹ️ About",
    ])

    with tab_general:
        st.markdown("### Application Settings")

        st.markdown(f"**App Name:** {config.APP_NAME}")
        st.markdown(f"**Version:** {config.APP_VERSION}")
        st.markdown(f"**Environment:** {config.ENVIRONMENT}")
        st.markdown(f"**Generator Version:** {config.GENERATOR_VERSION}")

        st.divider()

        st.markdown("### Paths")
        st.markdown(f"**Project Root:** `{config.PROJECT_ROOT}`")
        st.markdown(f"**Generated Images:** `{config.GENERATED_DIR}`")
        st.markdown(f"**Exports:** `{config.EXPORTS_DIR}`")
        st.markdown(f"**Database:** `{config.DATABASE_PATH}`")

        st.divider()

        st.markdown("### Evaluation Settings")
        st.markdown(f"**Numeric Tolerance:** {config.NUMERIC_TOLERANCE}")
        st.markdown(f"**Default Timeout:** {config.DEFAULT_TIMEOUT_MS}ms")

    with tab_ai:
        st.markdown("### AI Provider Configuration")

        st.markdown(f"**Current Provider:** `{config.AI_PROVIDER}`")
        st.markdown(f"**Model:** `{config.AI_MODEL or 'Not set'}`")

        api_configured = bool(config.AI_API_KEY)
        if api_configured:
            st.success("✅ API key is configured")
            st.markdown(f"**Key (masked):** `{config.AI_API_KEY[:4]}{'*' * 20}`")
        else:
            st.warning("⚠️ No API key configured")

        st.markdown(f"**Timeout:** {config.AI_TIMEOUT_SECONDS}s")
        st.markdown(f"**Max Retries:** {config.AI_MAX_RETRIES}")

        st.divider()

        st.markdown("### How to Configure")
        st.markdown("""
        1. Copy `.env.example` to `.env` in the project root
        2. Set your API key and provider:
        ```
        AI_PROVIDER=google
        AI_API_KEY=your-api-key-here
        AI_MODEL=gemini-2.0-flash
        ```
        3. Restart the application

        **Supported providers:**
        - `mock` — Simulated responses for testing (no API key needed)
        - `google` — Google Gemini API
        - `openai` — OpenAI GPT-4V API
        """)

    with tab_db:
        st.markdown("### Database Management")

        db = DatabaseManager()
        db.initialize_database()

        # Show database stats
        db_path = config.DATABASE_PATH
        if db_path.exists():
            size_mb = db_path.stat().st_size / (1024 * 1024)
            st.markdown(f"**Database Size:** {size_mb:.2f} MB")
            st.success("✅ Database is active")

            # Table counts
            from database.repositories import TaskRepository, RunRepository, ResultRepository
            task_repo = TaskRepository(db)
            run_repo = RunRepository(db)
            result_repo = ResultRepository(db)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Tasks", task_repo.count_tasks())
            with col2:
                st.metric("Runs", len(run_repo.get_all_runs()))
            with col3:
                st.metric("Results", result_repo.count_results())
        else:
            st.info("Database will be created on first use.")

        st.divider()

        st.markdown("### Database Actions")

        if st.button("🔄 Re-initialize Database", help="Recreates tables if they don't exist"):
            db.initialize_database()
            st.success("Database initialized successfully!")

        st.warning("⚠️ **Caution:** The following action is destructive.")
        if st.button("🗑️ Clear All Data", type="secondary"):
            st.session_state["confirm_clear"] = True

        if st.session_state.get("confirm_clear"):
            st.error("This will permanently delete all tasks, runs, and results!")
            col_yes, col_no = st.columns(2)
            with col_yes:
                if st.button("Yes, delete everything", type="primary"):
                    try:
                        conn = db.get_connection()
                        cursor = conn.cursor()
                        cursor.execute("DELETE FROM evaluation_results")
                        cursor.execute("DELETE FROM model_runs")
                        cursor.execute("DELETE FROM task_answer_keys")
                        cursor.execute("DELETE FROM tasks")
                        conn.commit()
                        st.success("All data cleared.")
                        st.session_state["confirm_clear"] = False
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error clearing data: {e}")
            with col_no:
                if st.button("Cancel"):
                    st.session_state["confirm_clear"] = False
                    st.rerun()

    with tab_about:
        st.markdown("""
        ### About VisBench AI

        **VisBench AI** is an Automated Visual Intelligence Benchmarking and Evaluation Platform
        built for the **Innodata AI Hackathon 2026 — Challenge 02: Visual Task Factory**.

        #### What it does
        - Generates synthetic visual challenges (charts, shapes, patterns)
        - Creates questions from visual data with verified ground-truth answers
        - Evaluates vision-capable AI models automatically
        - Compares model performance across categories and difficulty levels
        - Generates downloadable benchmark reports

        #### Technology Stack
        - **Backend:** Python 3.14
        - **Frontend:** Streamlit
        - **Image Generation:** Matplotlib, Pillow, NumPy
        - **Data Processing:** Pandas
        - **Visualization:** Plotly
        - **Database:** SQLite
        - **Testing:** Pytest

        #### Key Principles
        - Ground-truth answers are calculated independently, never from AI
        - Mock results are always clearly labeled
        - API failures are reported separately from visual reasoning errors
        - All experiments are reproducible via random seeds

        ---
        *Version {version} • Generator v{gen_version}*
        """.format(version=config.APP_VERSION, gen_version=config.GENERATOR_VERSION))
