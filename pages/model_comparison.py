"""
VisBench AI — Model Comparison Page

Compare accuracy, latency, and error patterns across multiple AI model runs.
"""

from __future__ import annotations

import streamlit as st

from analytics.comparison import ModelComparison
from analytics.visualizations import ChartBuilder
from database.db import DatabaseManager
from database.repositories import RunRepository


def render() -> None:
    """Render the model comparison page."""
    st.markdown("# Model comparison")
    st.caption("Compare accuracy, latency, and category breakdowns across AI model runs.")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    run_repo = RunRepository(db)
    comparison = ModelComparison(db)
    charts = ChartBuilder()

    all_runs = run_repo.get_all_runs()

    if not all_runs:
        st.markdown("""
        <div class="empty-state">
            <h3>No runs to compare</h3>
            <p>Run at least one evaluation on the <strong>AI evaluation</strong> page.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    run_options = {
        f"{r.run_id[:12]} — {r.model_name} ({r.provider})": r.run_id
        for r in all_runs
    }
    selected_labels = st.multiselect(
        "Select runs to compare",
        options=list(run_options.keys()),
        default=list(run_options.keys())[:min(4, len(run_options))],
    )
    selected_run_ids = [run_options[label] for label in selected_labels]

    if not selected_run_ids:
        st.info("Select at least one run to view comparison.")
        return

    st.divider()
    st.markdown("### Overall performance")
    try:
        comp_df = comparison.compare_models(selected_run_ids)
        if not comp_df.empty:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            fig = charts.create_model_comparison_chart(comp_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not generate comparison: {exc}")

    st.divider()
    st.markdown("### Category breakdown")
    try:
        cat_df = comparison.compare_by_category(selected_run_ids)
        if not cat_df.empty:
            st.dataframe(cat_df, use_container_width=True, hide_index=True)
            fig = charts.create_category_bar_chart(cat_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not generate category comparison: {exc}")

    st.divider()
    st.markdown("### Difficulty breakdown")
    try:
        diff_df = comparison.compare_by_difficulty(selected_run_ids)
        if not diff_df.empty:
            st.dataframe(diff_df, use_container_width=True, hide_index=True)
            fig = charts.create_difficulty_bar_chart(diff_df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not generate difficulty comparison: {exc}")

    if len(selected_run_ids) == 2:
        st.divider()
        st.markdown("### Head-to-head agreement")
        try:
            h2h = comparison.get_head_to_head(selected_run_ids[0], selected_run_ids[1])
            if h2h:
                col1, col2 = st.columns(2)
                col1.metric("Agreement rate", f"{h2h.get('agreement_rate', 0):.1f}%")
                col2.metric("Disagreements", h2h.get("disagreement_count", 0))
        except Exception as exc:
            st.warning(f"Head-to-head analysis unavailable: {exc}")
