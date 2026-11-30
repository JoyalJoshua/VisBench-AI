"""
VisBench AI — Overview Dashboard Page

Displays key metrics, recent activity, and system status at a glance.
"""

from __future__ import annotations

import streamlit as st

from database.db import DatabaseManager
from database.repositories import TaskRepository, RunRepository, ResultRepository


def render() -> None:
    """Render the overview dashboard."""
    st.markdown("# 🏠 Overview Dashboard")
    st.caption("Real-time benchmarking metrics and system status")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    task_repo = TaskRepository(db)
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)

    # ---- Key Metrics Row ----
    total_tasks = task_repo.count_tasks()
    all_runs = run_repo.get_all_runs()
    total_runs = len(all_runs)

    # Calculate evaluation stats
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

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Challenges", f"{total_tasks:,}")
    with col2:
        st.metric("Benchmark Runs", f"{total_runs:,}")
    with col3:
        st.metric("Evaluations", f"{total_evaluations:,}")
    with col4:
        st.metric("Overall Accuracy", f"{overall_accuracy:.1f}%")

    st.divider()

    # ---- Main content ----
    if total_tasks == 0 and total_runs == 0:
        st.markdown("""
        <div class="empty-state">
            <h3>🚀 Welcome to VisBench AI</h3>
            <p>Get started by generating visual challenges from the <strong>Challenge Generator</strong> page.</p>
            <p style="margin-top: 1rem; font-size: 0.85rem;">
                1. Generate visual challenges → 2. Run AI evaluation → 3. Analyze results
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---- Recent runs ----
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 📊 Recent Benchmark Runs")
        if total_runs > 0:
            import pandas as pd
            runs_data = []
            for run in all_runs[-10:]:
                results = result_repo.get_results_by_run(run.run_id)
                n_results = len(results)
                n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
                n_completed = sum(1 for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect"))
                acc = (n_correct / n_completed * 100) if n_completed > 0 else 0.0
                is_mock = run.provider == "mock"
                runs_data.append({
                    "Run ID": run.run_id[:12] + "…",
                    "Model": run.model_name + (" 🏷️" if is_mock else ""),
                    "Tasks": n_results,
                    "Accuracy": f"{acc:.1f}%",
                    "Status": run.status,
                    "Started": str(run.started_at)[:16] if run.started_at else "—",
                })
            df = pd.DataFrame(runs_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No benchmark runs yet. Go to **AI Evaluation** to start one.")

    with col_right:
        st.markdown("### 📂 Dataset Summary")
        if total_tasks > 0:
            # Category breakdown
            categories = {}
            difficulties = {}
            all_tasks = task_repo.get_all_tasks()
            for t in all_tasks:
                categories[t.category] = categories.get(t.category, 0) + 1
                difficulties[t.difficulty] = difficulties.get(t.difficulty, 0) + 1

            st.markdown("**By Category**")
            for cat, count in sorted(categories.items()):
                label = cat.replace("_", " ").title()
                st.markdown(f"- {label}: **{count}** tasks")

            st.markdown("**By Difficulty**")
            for diff, count in sorted(difficulties.items()):
                st.markdown(f"- {diff.title()}: **{count}** tasks")
        else:
            st.info("No challenges generated yet.")

    # ---- System Status ----
    st.divider()
    st.markdown("### ⚙️ System Status")
    import config
    status_cols = st.columns(4)
    with status_cols[0]:
        st.markdown(f"**AI Provider:** `{config.AI_PROVIDER}`")
    with status_cols[1]:
        api_status = "✅ Configured" if config.AI_API_KEY else "⚠️ Not configured"
        st.markdown(f"**API Key:** {api_status}")
    with status_cols[2]:
        st.markdown(f"**Generator:** v{config.GENERATOR_VERSION}")
    with status_cols[3]:
        st.markdown(f"**Database:** {'✅ Active' if db else '❌ Error'}")
