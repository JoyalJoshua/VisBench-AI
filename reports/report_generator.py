"""
VisBench AI — Report generator.

Exports benchmark results as CSV, JSON, and PDF.
All data comes from the database — nothing is fabricated.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from database.db import DatabaseManager
from database.repositories import TaskRepository, RunRepository, ResultRepository
from analytics.performance import PerformanceAnalyzer
import config


class ReportGenerator:
    """Generate downloadable benchmark reports."""

    def __init__(
        self,
        db: DatabaseManager,
        analyzer: PerformanceAnalyzer | None = None,
    ) -> None:
        self._db = db
        self._tasks = TaskRepository(db)
        self._runs = RunRepository(db)
        self._results = ResultRepository(db)
        self._analyzer = analyzer or PerformanceAnalyzer(db)

    # ------------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------------
    def generate_csv_report(self, run_id: str, output_path: str | None = None) -> str:
        path = output_path or str(config.EXPORTS_DIR / self._filename(run_id, "csv"))
        run = self._runs.get_run(run_id)
        results = self._results.get_results_by_run(run_id)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "result_id", "task_id", "category", "difficulty", "question",
                "answer_type", "ai_response", "ground_truth", "is_correct",
                "evaluation_status", "error_category", "latency_ms",
                "model_name", "provider",
            ])
            for r in results:
                task = self._tasks.get_task(r.task_id)
                ak = self._tasks.get_answer_key(r.task_id)
                writer.writerow([
                    r.result_id, r.task_id,
                    task.category if task else "", task.difficulty if task else "",
                    task.question if task else "", task.answer_type if task else "",
                    r.ai_response, ak.ground_truth if ak else "",
                    r.is_correct, r.evaluation_status, r.error_category or "",
                    r.latency_ms or "",
                    run.model_name if run else "", run.provider if run else "",
                ])
        return path

    # ------------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------------
    def generate_json_report(self, run_id: str, output_path: str | None = None) -> str:
        path = output_path or str(config.EXPORTS_DIR / self._filename(run_id, "json"))
        run = self._runs.get_run(run_id)
        results = self._results.get_results_by_run(run_id)
        summary = self._analyzer.get_run_summary(run_id)
        cat_perf = self._analyzer.get_category_performance(run_id)
        diff_perf = self._analyzer.get_difficulty_performance(run_id)
        err_analysis = self._analyzer.get_error_analysis(run_id)
        latency = self._analyzer.get_latency_analysis(run_id)

        report = {
            "metadata": {
                "report_generated_at": datetime.now(timezone.utc).isoformat(),
                "run_id": run_id,
                "model_name": run.model_name if run else "",
                "provider": run.provider if run else "",
                "dataset_version": run.dataset_version if run else "",
                "generator_version": config.GENERATOR_VERSION,
                "prompt_version": "1.0.0",
                "app_version": config.APP_VERSION,
            },
            "summary": summary,
            "category_results": cat_perf.to_dict("records") if not cat_perf.empty else [],
            "difficulty_results": diff_perf.to_dict("records") if not diff_perf.empty else [],
            "error_analysis": err_analysis.to_dict("records") if not err_analysis.empty else [],
            "latency": latency,
            "individual_results": [],
        }

        for r in results:
            task = self._tasks.get_task(r.task_id)
            ak = self._tasks.get_answer_key(r.task_id)
            report["individual_results"].append({
                "result_id": r.result_id,
                "task_id": r.task_id,
                "category": task.category if task else "",
                "difficulty": task.difficulty if task else "",
                "question": task.question if task else "",
                "ai_response": r.ai_response,
                "ground_truth": ak.ground_truth if ak else "",
                "is_correct": r.is_correct,
                "evaluation_status": r.evaluation_status,
                "error_category": r.error_category,
                "latency_ms": r.latency_ms,
            })

        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        return path

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------
    def generate_pdf_report(self, run_id: str, output_path: str | None = None) -> str:
        path = output_path or str(config.EXPORTS_DIR / self._filename(run_id, "pdf"))
        run = self._runs.get_run(run_id)
        summary = self._analyzer.get_run_summary(run_id)
        cat_perf = self._analyzer.get_category_performance(run_id)
        diff_perf = self._analyzer.get_difficulty_performance(run_id)

        with PdfPages(path) as pdf:
            # --- Page 1: Title & Summary ---
            fig, ax = plt.subplots(figsize=(8.5, 11))
            ax.axis("off")
            ax.text(0.5, 0.92, "VisBench AI — Benchmark Report",
                    ha="center", fontsize=22, fontweight="bold", color="#0f172a")
            ax.text(0.5, 0.87, "Automated Visual Intelligence Benchmarking",
                    ha="center", fontsize=12, color="#64748b")
            ax.text(0.5, 0.80, f"Run: {run_id}", ha="center", fontsize=10, color="#334155")
            ax.text(0.5, 0.77, f"Model: {run.model_name if run else 'N/A'} ({run.provider if run else ''})",
                    ha="center", fontsize=10, color="#334155")
            ax.text(0.5, 0.74, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                    ha="center", fontsize=9, color="#94a3b8")

            # Summary box
            y = 0.62
            metrics = [
                ("Total Evaluated", summary.get("total_evaluated", 0)),
                ("Correct", summary.get("correct", 0)),
                ("Incorrect", summary.get("incorrect", 0)),
                ("Invalid/Errors", summary.get("invalid", 0) + summary.get("errors", 0)),
                ("Accuracy", f"{summary.get('accuracy', 0):.1f}%"),
            ]
            for label, value in metrics:
                ax.text(0.3, y, f"{label}:", fontsize=11, fontweight="bold", color="#334155")
                ax.text(0.7, y, str(value), fontsize=11, color="#0f172a")
                y -= 0.04

            if run and run.provider == "mock":
                ax.text(0.5, 0.35, "⚠ MOCK ADAPTER — not real model performance",
                        ha="center", fontsize=11, color="#dc2626", fontweight="bold")

            pdf.savefig(fig)
            plt.close(fig)

            # --- Page 2: Category Breakdown ---
            if not cat_perf.empty:
                fig, ax = plt.subplots(figsize=(8.5, 6))
                cat_col = "category" if "category" in cat_perf.columns else cat_perf.columns[0]
                acc_col = "accuracy" if "accuracy" in cat_perf.columns else cat_perf.columns[-1]
                bars = ax.bar(cat_perf[cat_col], cat_perf[acc_col], color="#2563eb")
                ax.set_title("Accuracy by Category", fontsize=14, fontweight="bold")
                ax.set_ylabel("Accuracy (%)")
                ax.set_ylim(0, 105)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                for bar, v in zip(bars, cat_perf[acc_col]):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f"{v:.1f}%", ha="center", fontsize=9)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

            # --- Page 3: Difficulty Breakdown ---
            if not diff_perf.empty:
                fig, ax = plt.subplots(figsize=(8.5, 6))
                diff_col = "difficulty" if "difficulty" in diff_perf.columns else diff_perf.columns[0]
                acc_col = "accuracy" if "accuracy" in diff_perf.columns else diff_perf.columns[-1]
                colors = {"easy": "#16a34a", "medium": "#ca8a04", "hard": "#dc2626"}
                bar_colors = [colors.get(str(d).lower(), "#2563eb") for d in diff_perf[diff_col]]
                bars = ax.bar(diff_perf[diff_col], diff_perf[acc_col], color=bar_colors)
                ax.set_title("Accuracy by Difficulty", fontsize=14, fontweight="bold")
                ax.set_ylabel("Accuracy (%)")
                ax.set_ylim(0, 105)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                for bar, v in zip(bars, diff_perf[acc_col]):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            f"{v:.1f}%", ha="center", fontsize=9)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        return path

    # ------------------------------------------------------------------
    @staticmethod
    def _filename(run_id: str, ext: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_id = run_id.replace("-", "")[:12]
        return f"visbench_report_{safe_id}_{ts}.{ext}"
