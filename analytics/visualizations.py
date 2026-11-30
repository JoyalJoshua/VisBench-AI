"""
VisBench AI — Plotly chart builder.

Professional interactive charts for the Streamlit dashboard.
Consistent colour palette and styling across all visualisations.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Colour palette
_PRIMARY = "#2563eb"
_SECONDARY = "#7c3aed"
_SUCCESS = "#16a34a"
_DANGER = "#dc2626"
_WARNING = "#ca8a04"
_PALETTE = ["#2563eb", "#7c3aed", "#db2777", "#ea580c", "#16a34a",
            "#0d9488", "#ca8a04", "#6366f1"]


def _base_layout(**overrides: Any) -> dict[str, Any]:
    defaults = dict(
        template="plotly_white",
        font=dict(family="Inter, system-ui, sans-serif", size=13),
        margin=dict(l=40, r=20, t=50, b=40),
        height=380,
    )
    defaults.update(overrides)
    return defaults


class ChartBuilder:
    """Create professional Plotly figures for the dashboard."""

    @staticmethod
    def create_accuracy_gauge(accuracy: float, title: str = "Overall Accuracy") -> go.Figure:
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=accuracy,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": title, "font": {"size": 16}},
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color=_PRIMARY),
                steps=[
                    dict(range=[0, 50], color="#fee2e2"),
                    dict(range=[50, 75], color="#fef3c7"),
                    dict(range=[75, 100], color="#dcfce7"),
                ],
                threshold=dict(line=dict(color=_DANGER, width=2), thickness=0.8, value=accuracy),
            ),
        ))
        fig.update_layout(**_base_layout(height=280))
        return fig

    @staticmethod
    def create_category_bar_chart(data: pd.DataFrame) -> go.Figure | None:
        if data.empty:
            return None
        cat_col = "category" if "category" in data.columns else data.columns[0]
        acc_col = "accuracy" if "accuracy" in data.columns else data.columns[-1]

        if "model_name" in data.columns:
            fig = px.bar(
                data, x=cat_col, y=acc_col, color="model_name",
                barmode="group", color_discrete_sequence=_PALETTE,
            )
        else:
            fig = go.Figure(go.Bar(
                x=data[cat_col], y=data[acc_col],
                marker_color=_PRIMARY, text=data[acc_col].apply(lambda v: f"{v:.1f}%"),
                textposition="outside",
            ))
        fig.update_layout(
            **_base_layout(title="Accuracy by Category", yaxis_title="Accuracy (%)",
                           xaxis_title="Category"),
        )
        fig.update_yaxes(range=[0, 105])
        return fig

    @staticmethod
    def create_difficulty_bar_chart(data: pd.DataFrame) -> go.Figure | None:
        if data.empty:
            return None
        diff_col = "difficulty" if "difficulty" in data.columns else data.columns[0]
        acc_col = "accuracy" if "accuracy" in data.columns else data.columns[-1]

        colors = {"easy": _SUCCESS, "medium": _WARNING, "hard": _DANGER}

        if "model_name" in data.columns:
            fig = px.bar(
                data, x=diff_col, y=acc_col, color="model_name",
                barmode="group", color_discrete_sequence=_PALETTE,
            )
        else:
            bar_colors = [colors.get(str(d).lower(), _PRIMARY) for d in data[diff_col]]
            fig = go.Figure(go.Bar(
                x=data[diff_col], y=data[acc_col],
                marker_color=bar_colors,
                text=data[acc_col].apply(lambda v: f"{v:.1f}%"),
                textposition="outside",
            ))
        fig.update_layout(
            **_base_layout(title="Accuracy by Difficulty", yaxis_title="Accuracy (%)",
                           xaxis_title="Difficulty"),
        )
        fig.update_yaxes(range=[0, 105])
        return fig

    @staticmethod
    def create_error_pie_chart(data: pd.DataFrame) -> go.Figure | None:
        if data.empty:
            return None
        label_col = "error_category" if "error_category" in data.columns else data.columns[0]
        value_col = "count" if "count" in data.columns else data.columns[1]
        fig = go.Figure(go.Pie(
            labels=data[label_col], values=data[value_col],
            marker_colors=_PALETTE[:len(data)],
            textinfo="label+percent", hole=0.4,
        ))
        fig.update_layout(**_base_layout(title="Error Distribution", height=400))
        return fig

    @staticmethod
    def create_latency_histogram(latencies: list[float]) -> go.Figure | None:
        if not latencies:
            return None
        fig = go.Figure(go.Histogram(
            x=latencies, nbinsx=20, marker_color=_PRIMARY, opacity=0.85,
        ))
        fig.update_layout(
            **_base_layout(title="Response Latency Distribution",
                           xaxis_title="Latency (ms)", yaxis_title="Count"),
        )
        return fig

    @staticmethod
    def create_model_comparison_chart(data: pd.DataFrame) -> go.Figure | None:
        if data.empty or "model_name" not in data.columns:
            return None
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=data["model_name"], y=data["accuracy"],
            name="Accuracy (%)", marker_color=_PRIMARY,
            text=data["accuracy"].apply(lambda v: f"{v:.1f}%"),
            textposition="outside",
        ))
        fig.update_layout(
            **_base_layout(title="Model Comparison — Accuracy",
                           yaxis_title="Accuracy (%)", xaxis_title="Model"),
        )
        fig.update_yaxes(range=[0, 105])
        return fig

    @staticmethod
    def create_accuracy_heatmap(
        data: pd.DataFrame, x_col: str, y_col: str, value_col: str,
    ) -> go.Figure | None:
        if data.empty:
            return None
        pivot = data.pivot_table(values=value_col, index=y_col, columns=x_col, fill_value=0)
        fig = go.Figure(go.Heatmap(
            z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
            colorscale="Blues", text=pivot.values, texttemplate="%{text:.1f}%",
        ))
        fig.update_layout(**_base_layout(title="Accuracy Heatmap", height=420))
        return fig

    @staticmethod
    def create_trend_line(run_history: list[dict[str, Any]]) -> go.Figure | None:
        if not run_history:
            return None
        x = list(range(1, len(run_history) + 1))
        y = [r.get("accuracy", 0) for r in run_history]
        fig = go.Figure(go.Scatter(
            x=x, y=y, mode="lines+markers", marker_color=_PRIMARY,
            line=dict(width=2),
        ))
        fig.update_layout(
            **_base_layout(title="Accuracy Over Runs",
                           xaxis_title="Run #", yaxis_title="Accuracy (%)"),
        )
        return fig
