"""
VisBench AI — Benchmark Reports Page

Export benchmark results as CSV, JSON, and PDF reports.
"""

from __future__ import annotations

import streamlit as st
import os

from database.db import DatabaseManager
from database.repositories import RunRepository, ResultRepository
from analytics.performance import PerformanceAnalyzer
from reports.report_generator import ReportGenerator
import config


def render() -> None:
    """Render the benchmark reports page."""
    st.markdown("# 📋 Benchmark Reports")
    st.caption("Generate and download benchmark reports in multiple formats")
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
            <h3>📋 No runs available for reporting</h3>
            <p>Run evaluations from the <strong>AI Evaluation</strong> page first.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---- Run selection ----
    run_options = {
        f"{r.run_id[:12]}… — {r.model_name} ({r.provider}) — {r.status}": r.run_id
        for r in all_runs
    }
    selected_label = st.selectbox("Select evaluation run", options=list(run_options.keys()))
    selected_run_id = run_options[selected_label] if selected_label else None

    if not selected_run_id:
        return

    # ---- Run summary ----
    run = run_repo.get_run(selected_run_id)
    results = result_repo.get_results_by_run(selected_run_id)

    if run:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Model", run.model_name)
        with col2:
            st.metric("Total Tasks", len(results))
        with col3:
            n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
            n_completed = sum(1 for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect"))
            acc = (n_correct / n_completed * 100) if n_completed > 0 else 0.0
            st.metric("Accuracy", f"{acc:.1f}%")
        with col4:
            mock_label = "🏷️ Mock" if run.provider == "mock" else "✅ Real"
            st.metric("Provider", mock_label)

    st.divider()

    # ---- Export buttons ----
    st.markdown("### 📥 Export Reports")

    col_csv, col_json, col_pdf = st.columns(3)

    with col_csv:
        st.markdown("#### CSV Report")
        st.caption("Tabular results for spreadsheet analysis")
        if st.button("📄 Generate CSV", use_container_width=True):
            try:
                csv_path = report_gen.generate_csv_report(selected_run_id)
                if csv_path and os.path.exists(csv_path):
                    with open(csv_path, "r") as f:
                        csv_data = f.read()
                    st.download_button(
                        "⬇️ Download CSV",
                        data=csv_data,
                        file_name=os.path.basename(csv_path),
                        mime="text/csv",
                        use_container_width=True,
                    )
                    st.success("CSV report generated!")
                else:
                    st.error("Failed to generate CSV report.")
            except Exception as e:
                st.error(f"Error generating CSV: {e}")

    with col_json:
        st.markdown("#### JSON Report")
        st.caption("Full benchmark data with metadata")
        if st.button("📋 Generate JSON", use_container_width=True):
            try:
                json_path = report_gen.generate_json_report(selected_run_id)
                if json_path and os.path.exists(json_path):
                    with open(json_path, "r") as f:
                        json_data = f.read()
                    st.download_button(
                        "⬇️ Download JSON",
                        data=json_data,
                        file_name=os.path.basename(json_path),
                        mime="application/json",
                        use_container_width=True,
                    )
                    st.success("JSON report generated!")
                else:
                    st.error("Failed to generate JSON report.")
            except Exception as e:
                st.error(f"Error generating JSON: {e}")

    with col_pdf:
        st.markdown("#### PDF Report")
        st.caption("Professional benchmark summary")
        if st.button("📕 Generate PDF", use_container_width=True):
            try:
                pdf_path = report_gen.generate_pdf_report(selected_run_id)
                if pdf_path and os.path.exists(pdf_path):
                    with open(pdf_path, "rb") as f:
                        pdf_data = f.read()
                    st.download_button(
                        "⬇️ Download PDF",
                        data=pdf_data,
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                        use_container_width=True,
                    )
                    st.success("PDF report generated!")
                else:
                    st.error("Failed to generate PDF report.")
            except Exception as e:
                st.error(f"Error generating PDF: {e}")

    # ---- Existing exports ----
    st.divider()
    st.markdown("### 📂 Existing Reports")

    exports_dir = config.EXPORTS_DIR
    if exports_dir.exists():
        files = sorted(exports_dir.iterdir())
        if files:
            for f in files:
                if f.name == ".gitkeep":
                    continue
                size_kb = f.stat().st_size / 1024
                st.markdown(f"- `{f.name}` ({size_kb:.1f} KB)")
        else:
            st.info("No exported reports yet.")
    else:
        st.info("Export directory not found.")
