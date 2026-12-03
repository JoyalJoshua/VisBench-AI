"""
VisBench AI — Performance Analytics Page

Deep-dive analytics on model accuracy, error patterns, and latency.
"""

from __future__ import annotations

import streamlit as st

from analytics.performance import PerformanceAnalyzer
from analytics.visualizations import ChartBuilder
from database.db import DatabaseManager
from database.repositories import ResultRepository, RunRepository


def render() -> None:
    """Render the performance analytics page."""
    st.markdown("# Performance analytics")
    st.caption("Accuracy breakdowns, error patterns, and response latency across evaluation runs.")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)
    analyzer = PerformanceAnalyzer(db)
    charts = ChartBuilder()

    all_runs = run_repo.get_all_runs()

    if not all_runs:
        st.markdown("""
        <div class="empty-state">
            <h3>No data to analyze</h3>
            <p>Run evaluations on the <strong>AI evaluation</strong> page first.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    run_options = {f"{r.run_id[:12]} — {r.model_name} ({r.provider})": r.run_id for r in all_runs}
    selected_label = st.selectbox("Select evaluation run", options=list(run_options.keys()))
    selected_run_id = run_options[selected_label] if selected_label else None

    if not selected_run_id:
        return

    st.divider()
    try:
        summary = analyzer.get_run_summary(selected_run_id)
    except Exception:
        summary = {}

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Tasks evaluated", summary.get("total_evaluated", 0))
    col2.metric("Accuracy", f"{summary.get('accuracy', 0):.1f}%")
    col3.metric("Correct", summary.get("correct", 0))
    col4.metric("Incorrect", summary.get("incorrect", 0))
    col5.metric("Invalid / error", summary.get("invalid", 0) + summary.get("errors", 0))

    st.divider()

    tab_cat, tab_diff, tab_err, tab_latency = st.tabs([
        "Category analysis",
        "Difficulty analysis",
        "Error analysis",
        "Latency analysis",
    ])

    with tab_cat:
        st.markdown("### Category accuracy")
        try:
            cat_df = analyzer.get_category_performance(selected_run_id)
            if cat_df is not None and not cat_df.empty:
                st.dataframe(cat_df, use_container_width=True, hide_index=True)
                fig = charts.create_category_bar_chart(cat_df)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No category data available.")
        except Exception as exc:
            st.warning(f"Error loading category data: {exc}")

    with tab_diff:
        st.markdown("### Difficulty accuracy")
        try:
            diff_df = analyzer.get_difficulty_performance(selected_run_id)
            if diff_df is not None and not diff_df.empty:
                st.dataframe(diff_df, use_container_width=True, hide_index=True)
                fig = charts.create_difficulty_bar_chart(diff_df)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No difficulty data available.")
        except Exception as exc:
            st.warning(f"Error loading difficulty data: {exc}")

    with tab_err:
        st.markdown("### Error distribution")
        try:
            err_df = analyzer.get_error_analysis(selected_run_id)
            if err_df is not None and not err_df.empty:
                st.dataframe(err_df, use_container_width=True, hide_index=True)
                fig = charts.create_error_pie_chart(err_df)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No error records for this run.")
        except Exception as exc:
            st.warning(f"Error loading error data: {exc}")

    with tab_latency:
        st.markdown("### Response latency")
        try:
            latency = analyzer.get_latency_analysis(selected_run_id)
            if latency:
                lc1, lc2, lc3, lc4, lc5 = st.columns(5)
                lc1.metric("Mean", f"{latency.get('mean', 0):.0f} ms")
                lc2.metric("Median", f"{latency.get('median', 0):.0f} ms")
                lc3.metric("P95", f"{latency.get('p95', 0):.0f} ms")
                lc4.metric("Min", f"{latency.get('min', 0):.0f} ms")
                lc5.metric("Max", f"{latency.get('max', 0):.0f} ms")

                results = result_repo.get_results_by_run(selected_run_id)
                latencies = [r.latency_ms for r in results if r.latency_ms and r.latency_ms > 0]
                if latencies:
                    fig = charts.create_latency_histogram(latencies)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No latency data available.")
        except Exception as exc:
            st.warning(f"Error loading latency data: {exc}")
