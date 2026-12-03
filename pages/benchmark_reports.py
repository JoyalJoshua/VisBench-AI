"""
VisBench AI — Benchmark Reports Page

Export benchmark results as CSV, JSON, and PDF reports.
"""

from __future__ import annotations

import os

import streamlit as st

import config
from analytics.performance import PerformanceAnalyzer
from database.db import DatabaseManager
from database.repositories import ResultRepository, RunRepository
from reports.report_generator import ReportGenerator


def render() -> None:
    """Render the benchmark reports page."""
    st.markdown("# Benchmark reports")
    st.caption("Generate and download benchmark reports in CSV, JSON, and PDF formats.")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)
    analyzer = PerformanceAnalyzer(db)
    report_gen = ReportGenerator(db, analyzer)

    all_runs = run_repo.get_all_runs()

    if not all_runs:
        st.markdown("""
        <div class="empty-state">
            <h3>No runs available for reporting</h3>
            <p>Run evaluations on the <strong>AI evaluation</strong> page first.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    run_options = {
        f"{r.run_id[:12]} — {r.model_name} ({r.provider}) — {r.status}": r.run_id
        for r in all_runs
    }
    selected_label = st.selectbox("Select evaluation run", options=list(run_options.keys()))
    selected_run_id = run_options[selected_label] if selected_label else None

    if not selected_run_id:
        return

    run = run_repo.get_run(selected_run_id)
    results = result_repo.get_results_by_run(selected_run_id)

    if run:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Model", run.model_name)
        col2.metric("Total tasks", len(results))
        n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
        n_completed = sum(1 for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect"))
        acc = (n_correct / n_completed * 100) if n_completed > 0 else 0.0
        col3.metric("Accuracy", f"{acc:.1f}%")
        col4.metric("Mode", "Mock" if run.provider == "mock" else "Real API")

    st.divider()
    st.markdown("### Export reports")

    col_csv, col_json, col_pdf = st.columns(3)

    with col_csv:
        st.markdown("#### CSV report")
        st.caption("Tabular results for spreadsheet analysis")
        if st.button("Generate CSV", use_container_width=True):
            try:
                csv_path = report_gen.generate_csv_report(selected_run_id)
                if csv_path and os.path.exists(csv_path):
                    with open(csv_path, "r", encoding="utf-8") as f:
                        csv_data = f.read()
                    st.download_button(
                        "Download CSV",
                        data=csv_data,
                        file_name=os.path.basename(csv_path),
                        mime="text/csv",
                        use_container_width=True,
                    )
                    st.success("CSV report ready.")
                else:
                    st.error("Failed to generate CSV report.")
            except Exception as exc:
                st.error(f"Error generating CSV: {exc}")

    with col_json:
        st.markdown("#### JSON report")
        st.caption("Full benchmark data with metadata")
        if st.button("Generate JSON", use_container_width=True):
            try:
                json_path = report_gen.generate_json_report(selected_run_id)
                if json_path and os.path.exists(json_path):
                    with open(json_path, "r", encoding="utf-8") as f:
                        json_data = f.read()
                    st.download_button(
                        "Download JSON",
                        data=json_data,
                        file_name=os.path.basename(json_path),
                        mime="application/json",
                        use_container_width=True,
                    )
                    st.success("JSON report ready.")
                else:
                    st.error("Failed to generate JSON report.")
            except Exception as exc:
                st.error(f"Error generating JSON: {exc}")

    with col_pdf:
        st.markdown("#### PDF report")
        st.caption("Printable benchmark summary")
        if st.button("Generate PDF", use_container_width=True):
            try:
                pdf_path = report_gen.generate_pdf_report(selected_run_id)
                if pdf_path and os.path.exists(pdf_path):
                    with open(pdf_path, "rb") as f:
                        pdf_data = f.read()
                    st.download_button(
                        "Download PDF",
                        data=pdf_data,
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                        use_container_width=True,
                    )
                    st.success("PDF report ready.")
                else:
                    st.error("Failed to generate PDF report.")
            except Exception as exc:
                st.error(f"Error generating PDF: {exc}")

    st.divider()
    st.markdown("### Existing reports")

    exports_dir = config.EXPORTS_DIR
    if exports_dir.exists():
        files = sorted(exports_dir.iterdir())
        visible_files = [f for f in files if f.name != ".gitkeep"]
        if visible_files:
            for f in visible_files:
                size_kb = f.stat().st_size / 1024
                st.markdown(f"- `{f.name}` ({size_kb:.1f} KB)")
        else:
            st.info("No exported reports yet.")
    else:
        st.info("Export directory not found.")
