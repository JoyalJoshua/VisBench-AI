"""
VisBench AI — Model Comparison Page

Compare accuracy, latency, and error patterns across multiple AI model runs.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from database.db import DatabaseManager
from database.repositories import TaskRepository, RunRepository, ResultRepository
from analytics.comparison import ModelComparison
from analytics.visualizations import ChartBuilder


def render() -> None:
    """Render the model comparison page."""
    st.markdown("# 📊 Model Comparison")
    st.caption("Compare performance across AI models and evaluation runs")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)
    task_repo = TaskRepository(db)
    comparison = ModelComparison(db)
    charts = ChartBuilder()

    all_runs = run_repo.get_all_runs()

    if len(all_runs) < 1:
        st.markdown("""
        <div class="empty-state">
            <h3>📊 No runs to compare</h3>
            <p>Run at least one evaluation from the <strong>AI Evaluation</strong> page.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---- Run selection ----
    run_options = {
        f"{r.run_id[:12]}… — {r.model_name} ({r.provider})": r.run_id
        for r in all_runs
    }
    selected_labels = st.multiselect(
        "Select runs to compare",
        options=list(run_options.keys()),
        default=list(run_options.keys())[:min(3, len(run_options))],
    )
    selected_run_ids = [run_options[label] for label in selected_labels]

    if not selected_run_ids:
        st.info("Select at least one run to view comparison.")
        return

    st.divider()

    # ---- Overall comparison ----
    st.markdown("### 📈 Overall Performance")

    try:
        comp_df = comparison.compare_models(selected_run_ids)
        if not comp_df.empty:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            fig = charts.create_model_comparison_chart(comp_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate comparison: {e}")

    # ---- Category breakdown ----
    st.divider()
    st.markdown("### 📂 Category Breakdown")

    try:
        cat_df = comparison.compare_by_category(selected_run_ids)
        if not cat_df.empty:
            st.dataframe(cat_df, use_container_width=True, hide_index=True)
            fig = charts.create_category_bar_chart(cat_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate category comparison: {e}")

    # ---- Difficulty breakdown ----
    st.divider()
    st.markdown("### 🎯 Difficulty Breakdown")

    try:
        diff_df = comparison.compare_by_difficulty(selected_run_ids)
        if not diff_df.empty:
            st.dataframe(diff_df, use_container_width=True, hide_index=True)
            fig = charts.create_difficulty_bar_chart(diff_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate difficulty comparison: {e}")

    # ---- Head-to-head ----
    if len(selected_run_ids) == 2:
        st.divider()
        st.markdown("### 🤝 Head-to-Head Analysis")
        try:
            h2h = comparison.get_head_to_head(selected_run_ids[0], selected_run_ids[1])
            if h2h:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Agreement Rate", f"{h2h.get('agreement_rate', 0):.1f}%")
                with col2:
                    st.metric("Disagreements", h2h.get("disagreement_count", 0))
        except Exception as e:
            st.warning(f"Head-to-head analysis unavailable: {e}")
