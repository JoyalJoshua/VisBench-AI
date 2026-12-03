"""
VisBench AI — Overview Dashboard Page

Displays benchmark metrics, recent runs, dataset breakdown, and system status.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from database.db import DatabaseManager
from database.repositories import ResultRepository, RunRepository, TaskRepository


def render() -> None:
    """Render the overview dashboard."""
    db = DatabaseManager()
    db.initialize_database()
    task_repo = TaskRepository(db)
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)

    total_tasks = task_repo.count_tasks()
    all_runs = run_repo.get_all_runs()
    total_runs = len(all_runs)

    total_evaluations = 0
    total_correct = 0
    total_completed = 0
    for run in all_runs:
        results = result_repo.get_results_by_run(run.run_id)
        for r in results:
            total_evaluations += 1
            if r.evaluation_status in ("completed_correct", "completed_incorrect"):
                total_completed += 1
            if r.evaluation_status == "completed_correct":
                total_correct += 1

    overall_accuracy = (total_correct / total_completed * 100) if total_completed > 0 else 0.0
    configured_providers = sum(
        1 for p, meta in config.PROVIDER_CATALOG.items()
        if p != "mock" and (not meta["requires_key"] or config.get_api_key_for_provider(p))
    )

    # ---- Dealt Hero Banner ----
    st.markdown(f"""
    <section class="vb-hero">
        <div class="vb-pill">
            <span>{len(config.PROVIDER_CATALOG) - 1} real AI providers</span>
            <span>·</span>
            <span>{configured_providers} ready locally</span>
        </div>
        <h1 class="vb-hero-title">Visual intelligence benchmark for vision models</h1>
        <p class="vb-hero-lead">
            Generate deterministic charts, shapes, and patterns with verified ground truth, evaluate multiple vision AI models, and inspect raw API traces.
        </p>
    </section>
    """, unsafe_allow_html=True)

    # ---- Key Metrics Row ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Stored challenges", f"{total_tasks:,}")
    col2.metric("Benchmark runs", f"{total_runs:,}")
    col3.metric("Evaluations", f"{total_evaluations:,}")
    col4.metric("Overall accuracy", f"{overall_accuracy:.1f}%")

    st.divider()

    if total_tasks == 0 and total_runs == 0:
        st.markdown("""
        <div class="empty-state">
            <h3>Start a benchmark</h3>
            <p>Generate visual challenges on <strong>Challenge generator</strong>, or test your own image or CSV data directly on <strong>AI evaluation</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---- Recent runs & Dataset summary ----
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### Recent benchmark runs")
        if total_runs > 0:
            runs_data = []
            for run in all_runs[:10]:
                results = result_repo.get_results_by_run(run.run_id)
                n_results = len(results)
                n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
                n_completed = sum(1 for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect"))
                acc = (n_correct / n_completed * 100) if n_completed > 0 else 0.0
                runs_data.append({
                    "Run ID": run.run_id[:12],
                    "Model": run.model_name,
                    "Provider": run.provider,
                    "Tasks": n_results,
                    "Accuracy": f"{acc:.1f}%",
                    "Status": run.status,
                    "Started": str(run.started_at)[:16] if run.started_at else "—",
                })
            st.dataframe(pd.DataFrame(runs_data), use_container_width=True, hide_index=True)
        else:
            st.info("No benchmark runs yet. Open AI evaluation to start one.")

    with col_right:
        st.markdown("### Dataset summary")
        if total_tasks > 0:
            categories: dict[str, int] = {}
            difficulties: dict[str, int] = {}
            for t in task_repo.get_all_tasks():
                categories[t.category] = categories.get(t.category, 0) + 1
                difficulties[t.difficulty] = difficulties.get(t.difficulty, 0) + 1

            st.markdown("**By category**")
            for cat, count in sorted(categories.items()):
                st.markdown(f"- {cat.replace('_', ' ').title()}: **{count}**")

            st.markdown("**By difficulty**")
            for diff, count in sorted(difficulties.items()):
                st.markdown(f"- {diff.title()}: **{count}**")
        else:
            st.info("No challenges generated yet.")

    st.divider()
    st.markdown("### System status")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(f"**Default provider:** `{config.AI_PROVIDER}`")
    s2.markdown(f"**Default key:** {'Configured' if config.get_api_key_for_provider(config.AI_PROVIDER) else 'Session / .env'}")
    s3.markdown(f"**Generator:** `v{config.GENERATOR_VERSION}`")
    s4.markdown("**Database:** Active")
