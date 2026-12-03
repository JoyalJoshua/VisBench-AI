"""
VisBench AI — Settings Page

Configure application settings, view all supported AI models/providers,
test live connectivity, and manage the SQLite database.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from ai_engine.api_adapter import APIVisionAdapter
from database.db import DatabaseManager


def render() -> None:
    """Render the settings page."""
    st.markdown("# Settings")
    st.caption("Provider catalog, API key status, evaluation tolerance, and database controls.")
    st.divider()

    tab_ai, tab_general, tab_db, tab_about = st.tabs([
        "AI providers & models",
        "General",
        "Database",
        "About",
    ])

    with tab_ai:
        st.markdown("### Supported providers and vision models")
        rows = []
        for pid, meta in config.PROVIDER_CATALOG.items():
            key_found = bool(config.get_api_key_for_provider(pid))
            rows.append({
                "Provider ID": pid,
                "Provider": meta["label"],
                "Default model": meta["default_model"],
                "Available models": ", ".join(meta["models"]),
                "Key status": "Not needed" if not meta["requires_key"] else ("Configured (.env)" if key_found else "Missing"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### Active `.env` defaults")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Default provider", config.AI_PROVIDER)
        c2.metric("Default model", config.AI_MODEL or "Provider default")
        c3.metric("Timeout", f"{config.AI_TIMEOUT_SECONDS}s")
        c4.metric("Max retries", config.AI_MAX_RETRIES)

        st.markdown("### Environment configuration")
        st.markdown("""
        Add one or more provider keys to `.env` in `VisBench-AI/` (or enter keys per session in **AI evaluation**):
        ```env
        AI_PROVIDER=google
        AI_MODEL=gemini-2.5-flash
        GEMINI_API_KEY=your-gemini-key
        OPENAI_API_KEY=your-openai-key
        ANTHROPIC_API_KEY=your-anthropic-key
        OPENROUTER_API_KEY=your-openrouter-key
        GROQ_API_KEY=your-groq-key
        XAI_API_KEY=your-xai-key
        ```
        """)

        st.divider()
        st.markdown("### Quick connection check")
        test_provider = st.selectbox(
            "Provider to test",
            options=[p for p in config.PROVIDER_CATALOG.keys() if p != "mock"],
            format_func=lambda p: config.PROVIDER_CATALOG[p]["label"],
        )
        test_model = st.selectbox(
            "Model to test",
            options=config.PROVIDER_CATALOG[test_provider]["models"],
        )
        test_key = st.text_input(
            "API key (leave blank to use .env)",
            type="password",
            key="settings_test_key",
        )
        if st.button("Test provider connection", type="primary"):
            try:
                adapter = APIVisionAdapter(
                    provider=test_provider,
                    api_key=test_key.strip() or None,
                    model=test_model,
                )
                with st.spinner(f"Testing {test_provider} / {test_model}..."):
                    res = adapter.test_connection()
                if res.get("ok"):
                    st.success(f"Connected ({res['latency_ms']} ms, HTTP {res['http_status']})")
                    st.code(res.get("raw_response", ""), language="json")
                else:
                    st.error(f"Connection failed: {res.get('message')}")
            except Exception as exc:
                st.error(f"Cannot initialize adapter: {exc}")

    with tab_general:
        st.markdown("### Application settings")
        st.markdown(f"**App name:** {config.APP_NAME}")
        st.markdown(f"**Version:** `{config.APP_VERSION}`")
        st.markdown(f"**Environment:** `{config.ENVIRONMENT}`")
        st.markdown(f"**Generator version:** `{config.GENERATOR_VERSION}`")

        st.divider()
        st.markdown("### Paths")
        st.markdown(f"**Project root:** `{config.PROJECT_ROOT}`")
        st.markdown(f"**Generated images:** `{config.GENERATED_DIR}`")
        st.markdown(f"**Exports:** `{config.EXPORTS_DIR}`")
        st.markdown(f"**Database:** `{config.DATABASE_PATH}`")

        st.divider()
        st.markdown("### Evaluation settings")
        st.markdown(f"**Numeric tolerance:** `{config.NUMERIC_TOLERANCE}`")
        st.markdown(f"**Default timeout:** `{config.DEFAULT_TIMEOUT_MS} ms`")

    with tab_db:
        st.markdown("### Database management")
        db = DatabaseManager()
        db.initialize_database()

        db_path = config.DATABASE_PATH
        if db_path.exists():
            size_mb = db_path.stat().st_size / (1024 * 1024)
            st.markdown(f"**Database size:** `{size_mb:.2f} MB`")

            from database.repositories import ResultRepository, RunRepository, TaskRepository
            task_repo = TaskRepository(db)
            run_repo = RunRepository(db)
            result_repo = ResultRepository(db)

            col1, col2, col3 = st.columns(3)
            col1.metric("Tasks", task_repo.count_tasks())
            col2.metric("Runs", len(run_repo.get_all_runs()))
            col3.metric("Results", result_repo.count_results())
        else:
            st.info("Database will be created on first use.")

        st.divider()
        if st.button("Re-initialize database"):
            db.initialize_database()
            st.success("Database schema verified.")

        st.warning("Caution: clearing data permanently removes all tasks, runs, and results.")
        if st.button("Clear all data", type="secondary"):
            st.session_state["confirm_clear"] = True

        if st.session_state.get("confirm_clear"):
            st.error("Confirm permanent deletion of all tasks, runs, and evaluation results.")
            col_yes, col_no = st.columns(2)
            with col_yes:
                if st.button("Delete all records", type="primary"):
                    try:
                        conn = db.get_connection()
                        cursor = conn.cursor()
                        cursor.execute("DELETE FROM evaluation_results")
                        cursor.execute("DELETE FROM model_runs")
                        cursor.execute("DELETE FROM task_answer_keys")
                        cursor.execute("DELETE FROM tasks")
                        conn.commit()
                        st.session_state["confirm_clear"] = False
                        st.success("All records deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Error clearing data: {exc}")
            with col_no:
                if st.button("Cancel"):
                    st.session_state["confirm_clear"] = False
                    st.rerun()

    with tab_about:
        st.markdown(f"""
        ### About {config.APP_NAME}

        Automated visual intelligence benchmarking and evaluation platform.

        - Generates synthetic charts, shapes, and patterns with deterministic seeds
        - Computes verified ground truth strictly from source data (never from AI)
        - Evaluates vision models across 8 real API providers plus local Ollama and mock testing
        - Isolates answer keys from model prompts and logs raw HTTP traces for verification

        *Version {config.APP_VERSION} · Generator v{config.GENERATOR_VERSION}*
        """)
