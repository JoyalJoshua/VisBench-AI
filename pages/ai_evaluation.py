"""
VisBench AI — AI Evaluation Page

Run vision model benchmarks on stored challenges or custom uploaded/tabular
data, with full request/response trace verification.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from ai_engine.api_adapter import APIVisionAdapter
from ai_engine.mock_adapter import MockVisionAdapter
from ai_engine.prompt_manager import PromptManager
from ai_engine.response_processor import ResponseProcessor
from database.db import DatabaseManager
from database.models import AnswerKey, EvaluationResult, ModelRun, Task
from database.repositories import ResultRepository, RunRepository, TaskRepository
from evaluator.answer_checker import AnswerChecker
from evaluator.answer_normalizer import AnswerNormalizer
from evaluator.error_classifier import ErrorClassifier


def _render_trace_details(trace_entry: dict[str, Any]) -> None:
    """Render full request/response verification details for a single evaluation."""
    is_mock = trace_entry.get("is_mock", True)
    badge = (
        '<span class="status-badge status-mock">MOCK SIMULATION</span>'
        if is_mock
        else '<span class="status-badge status-real">REAL AI API</span>'
    )
    st.markdown(badge, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"**Provider:** `{trace_entry.get('provider', '—')}`")
    c2.markdown(f"**Model:** `{trace_entry.get('model', '—')}`")
    c3.markdown(f"**HTTP status:** `{trace_entry.get('http_status', 'N/A')}`")
    c4.markdown(f"**Latency:** `{trace_entry.get('latency_ms', 0):.0f} ms`")

    if trace_entry.get("endpoint"):
        st.markdown(f"**Endpoint called:** `{trace_entry['endpoint']}`")

    col_req, col_res = st.columns(2)
    with col_req:
        st.markdown("**Sent to AI (data isolation check)**")
        st.caption(
            f"Ground truth included in payload: `{trace_entry.get('ground_truth_included', False)}` · "
            f"Image bytes: `{trace_entry.get('image_bytes', 0):,}` · "
            f"SHA-256: `{trace_entry.get('image_sha256', '—')}`"
        )
        st.code(trace_entry.get("user_prompt", ""), language="text")

    with col_res:
        st.markdown("**Returned by AI (raw output)**")
        st.caption(f"Parse mode: `{trace_entry.get('parse_mode', '—')}` · Confidence: `{trace_entry.get('confidence', '—')}`")
        st.code(trace_entry.get("raw_response", "") or "(empty response)", language="json")

    st.markdown("**Comparison verdict**")
    v1, v2, v3 = st.columns(3)
    v1.markdown(f"Normalized AI: `{trace_entry.get('normalized_ai', '—')}`")
    v2.markdown(f"Normalized truth: `{trace_entry.get('normalized_truth', '—')}`")
    v3.markdown(f"Status: `{trace_entry.get('evaluation_status', '—')}`")
    if trace_entry.get("explanation"):
        st.info(f"Model explanation: {trace_entry['explanation']}")


def _build_adapter(
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
):
    if provider == "mock":
        return MockVisionAdapter()
    return APIVisionAdapter(
        provider=provider,
        api_key=api_key or None,
        model=model or None,
        base_url=base_url or None,
    )


def _render_custom_chart(df: pd.DataFrame, chart_kind: str, title: str) -> str:
    """Render user-supplied tabular data into a crisp labeled PNG chart."""
    label_col = df.columns[0]
    val_col = df.columns[1]
    labels = [str(x) for x in df[label_col].tolist()]
    values = [float(x) for x in df[val_col].tolist()]

    out_path = str(config.GENERATED_DIR / f"CUSTOM-{uuid.uuid4().hex[:8].upper()}.png")
    colors = [
        "#0f5257", "#2563eb", "#ea580c", "#16a34a",
        "#0284c7", "#db2777", "#ca8a04", "#475569",
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    if chart_kind == "Bar chart":
        bars = ax.bar(labels, values, color=[colors[i % len(colors)] for i in range(len(labels))])
        ax.bar_label(bars, padding=4, fontsize=9, fontweight="bold", color="#141414")
        ax.set_ylim(0, max(values) * 1.16 if values and max(values) > 0 else 10)
        ax.set_xlabel(str(label_col))
        ax.set_ylabel(str(val_col))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        if len(labels) > 6:
            ax.tick_params(axis="x", rotation=35)
    elif chart_kind == "Pie chart":
        ax.pie(
            values,
            labels=labels,
            colors=[colors[i % len(colors)] for i in range(len(labels))],
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.72,
        )
    else:  # Line chart
        x_idx = list(range(len(labels)))
        ax.plot(x_idx, values, marker="o", color="#0f5257", linewidth=2.2, markersize=6)
        for xi, yi in zip(x_idx, values):
            ax.annotate(
                f"{yi:g}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#0f5257",
            )
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=30 if len(labels) > 6 else 0)
        ax.set_xlabel(str(label_col))
        ax.set_ylabel(str(val_col))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.3)

    ax.set_title(title or "Custom Data Analysis", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, facecolor="white")
    plt.close(fig)
    return out_path


def render() -> None:
    """Render the AI evaluation page."""
    st.markdown("# AI evaluation center")
    st.caption("Evaluate vision AI models on generated challenges or custom data, with full payload and response verification.")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    task_repo = TaskRepository(db)
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)
    all_tasks = task_repo.get_all_tasks()

    # ------------------------------------------------------------------
    # Shared Model Configuration Panel
    # ------------------------------------------------------------------
    with st.container():
        st.markdown("### Model configuration")
        cfg_col1, cfg_col2, cfg_col3 = st.columns([1.2, 1.4, 1.4])

        provider_keys = list(config.PROVIDER_CATALOG.keys())
        default_idx = provider_keys.index(config.AI_PROVIDER) if config.AI_PROVIDER in provider_keys else 0

        with cfg_col1:
            provider = st.selectbox(
                "AI provider",
                options=provider_keys,
                index=default_idx,
                format_func=lambda p: config.PROVIDER_CATALOG[p]["label"],
            )

        catalog_entry = config.PROVIDER_CATALOG[provider]
        model_options = list(catalog_entry["models"]) + ["Custom model ID..."]

        with cfg_col2:
            chosen_model = st.selectbox("Model", options=model_options)
            if chosen_model == "Custom model ID...":
                selected_model = st.text_input(
                    "Custom model ID",
                    value=config.AI_MODEL or catalog_entry["default_model"],
                    placeholder="e.g. gpt-4o, gemini-2.5-pro",
                ).strip()
            else:
                selected_model = chosen_model

        env_key = config.get_api_key_for_provider(provider)
        session_key_name = f"api_key_{provider}"

        with cfg_col3:
            if catalog_entry["requires_key"]:
                api_key_input = st.text_input(
                    "API key (session override)",
                    value=st.session_state.get(session_key_name, ""),
                    type="password",
                    placeholder="Loaded from .env" if env_key else "Paste provider API key",
                )
                if api_key_input:
                    st.session_state[session_key_name] = api_key_input
                effective_api_key = api_key_input.strip() or env_key
                if effective_api_key:
                    st.caption(f"Key ready ({effective_api_key[:4]}...{effective_api_key[-2:] if len(effective_api_key) > 6 else ''})")
                else:
                    st.warning(f"No API key set for {catalog_entry['label']}.")
            else:
                effective_api_key = ""
                if provider in ("ollama", "custom"):
                    st.caption("Local or custom endpoint (API key optional)")
                else:
                    st.warning("Mock mode simulates guesses and does not inspect images.")

        base_url = catalog_entry["base_url"]
        if provider in ("ollama", "custom"):
            base_url = st.text_input(
                "Endpoint URL",
                value=config.AI_API_BASE_URL or catalog_entry["base_url"],
            ).strip()

        btn_col1, btn_col2 = st.columns([1, 3])
        with btn_col1:
            test_conn_btn = st.button("Test connection", use_container_width=True)
        with btn_col2:
            tolerance = st.slider(
                "Numeric match tolerance",
                min_value=0.0,
                max_value=0.10,
                value=float(config.NUMERIC_TOLERANCE),
                step=0.005,
                format="%.3f",
                help="Relative error allowed for numeric answers (0.01 = 1%).",
            )

        if test_conn_btn:
            if provider == "mock":
                st.info("Mock mode is local simulation only — select a real provider (Google Gemini, OpenAI, Anthropic, OpenRouter, Groq, xAI, or Ollama) to test a live AI connection.")
            else:
                try:
                    probe_adapter = _build_adapter(provider, selected_model, effective_api_key, base_url)
                    with st.spinner(f"Probing {provider} ({selected_model})..."):
                        probe = probe_adapter.test_connection()
                    if probe.get("ok"):
                        st.success(
                            f"Connected to {probe['provider']} / {probe['model']} "
                            f"(HTTP {probe['http_status']}, {probe['latency_ms']} ms)"
                        )
                        st.code(probe.get("raw_response", ""), language="json")
                    else:
                        st.error(f"Connection failed: {probe.get('message', 'Unknown error')}")
                except Exception as exc:
                    st.error(f"Configuration error: {exc}")

    st.divider()

    # ------------------------------------------------------------------
    # Evaluation Modes
    # ------------------------------------------------------------------
    tab_batch, tab_custom, tab_verify = st.tabs([
        "Benchmark stored tasks",
        "Custom data & image test",
        "Verification & trace log",
    ])

    # ==================================================================
    # TAB 1: Benchmark Stored Tasks
    # ==================================================================
    with tab_batch:
        if not all_tasks:
            st.markdown("""
            <div class="empty-state">
                <h3>No stored challenges yet</h3>
                <p>Generate challenges on the <strong>Challenge generator</strong> page, or use the <strong>Custom data &amp; image test</strong> tab.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            col_cfg, col_res = st.columns([1, 2])

            with col_cfg:
                st.markdown("### Task selection")
                categories = sorted(set(t.category for t in all_tasks))
                selected_cats = st.multiselect(
                    "Categories",
                    options=categories,
                    default=categories,
                    format_func=lambda x: x.replace("_", " ").title(),
                )
                difficulties = ["easy", "medium", "hard", "expert"]
                selected_diffs = st.multiselect(
                    "Difficulties",
                    options=difficulties,
                    default=difficulties,
                    format_func=str.title,
                )

                eval_tasks = [
                    t for t in all_tasks
                    if t.category in selected_cats and t.difficulty in selected_diffs
                ]
                st.markdown(f"**{len(eval_tasks)} tasks matched**")

                max_tasks = st.slider(
                    "Max tasks to evaluate",
                    1,
                    min(100, len(eval_tasks)) if eval_tasks else 1,
                    min(len(eval_tasks), 10) if eval_tasks else 1,
                )

                run_btn = st.button(
                    "Run evaluation",
                    use_container_width=True,
                    type="primary",
                    disabled=len(eval_tasks) == 0,
                )

            with col_res:
                st.markdown("### Results")

                if run_btn and eval_tasks:
                    tasks_to_eval = eval_tasks[:max_tasks]
                    run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"

                    try:
                        adapter = _build_adapter(provider, selected_model, effective_api_key, base_url)
                    except Exception as exc:
                        st.error(f"Failed to initialize AI adapter: {exc}")
                        st.stop()

                    model_info = adapter.get_model_info()
                    if model_info.get("is_mock"):
                        st.warning(
                            "Running in Mock mode: MockVision guesses fixed template answers without reading images, "
                            "so accuracy on generated charts will be low. Switch to a real AI provider above for actual visual evaluation."
                        )

                    run = ModelRun(
                        run_id=run_id,
                        model_name=model_info["model_name"],
                        provider=model_info["provider"],
                        dataset_version=config.GENERATOR_VERSION,
                        started_at=datetime.now(timezone.utc).isoformat(),
                        completed_at=None,
                        status="running",
                        config={
                            "max_tasks": max_tasks,
                            "categories": selected_cats,
                            "difficulties": selected_diffs,
                            "tolerance": tolerance,
                        },
                    )
                    run_repo.create_run(run)

                    checker = AnswerChecker(tolerance=tolerance)
                    normalizer = AnswerNormalizer()
                    classifier = ErrorClassifier()

                    progress = st.progress(0, text="Starting evaluation...")
                    results_list: list[EvaluationResult] = []
                    trace_records: list[dict[str, Any]] = []

                    correct_count = 0
                    incorrect_count = 0
                    invalid_count = 0
                    error_count = 0

                    for i, task in enumerate(tasks_to_eval):
                        try:
                            answer_key = task_repo.get_answer_key(task.task_id)
                            if not answer_key:
                                continue

                            start_time = time.time()
                            if provider == "mock":
                                response = adapter.evaluate(task.image_path, task.question)
                            else:
                                response = adapter.evaluate(
                                    task.image_path,
                                    task.question,
                                    answer_type=task.answer_type,
                                )
                            latency_ms = response.get("latency_ms", (time.time() - start_time) * 1000)

                            status_flag = response.get("status", "api_error")
                            ai_answer = str(response.get("answer", "") or "").strip()

                            if status_flag == "success":
                                normalized = normalizer.normalize_answer(ai_answer, task.answer_type)
                                check_result = checker.check_answer(
                                    ai_answer,
                                    answer_key.ground_truth,
                                    task.answer_type,
                                    tolerance=tolerance,
                                )
                                eval_status = check_result["status"]
                                norm_truth = check_result.get("normalized_truth", "")
                                error_cat = None
                                if eval_status == "completed_incorrect":
                                    error_cat = classifier.classify_error(
                                        {"category": task.category, "answer_type": task.answer_type},
                                        ai_answer,
                                        answer_key.ground_truth,
                                    )
                            elif status_flag == "invalid_response":
                                normalized = ""
                                norm_truth = normalizer.normalize_answer(answer_key.ground_truth, task.answer_type)
                                eval_status = "invalid_response"
                                error_cat = "invalid_response"
                            elif status_flag == "timeout":
                                ai_answer = ""
                                normalized = ""
                                norm_truth = ""
                                eval_status = "timeout"
                                error_cat = None
                            else:
                                ai_answer = response.get("error_message", ai_answer)
                                normalized = ""
                                norm_truth = ""
                                eval_status = "api_error"
                                error_cat = None

                            is_correct_val: bool | None
                            if eval_status == "completed_correct":
                                is_correct_val = True
                            elif eval_status == "completed_incorrect":
                                is_correct_val = False
                            else:
                                is_correct_val = None

                            result = EvaluationResult(
                                result_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
                                run_id=run_id,
                                task_id=task.task_id,
                                ai_response=ai_answer,
                                normalized_response=normalized,
                                is_correct=is_correct_val,
                                evaluation_status=eval_status,
                                error_category=error_cat,
                                latency_ms=latency_ms,
                            )
                            result_repo.save_result(result)
                            results_list.append(result)

                            raw_trace = response.get("trace", {})
                            img_bytes = 0
                            img_sha = "—"
                            if os.path.exists(task.image_path):
                                raw_img = Path(task.image_path).read_bytes()
                                img_bytes = len(raw_img)
                                img_sha = hashlib.sha256(raw_img).hexdigest()[:16]

                            trace_records.append({
                                "task_id": task.task_id,
                                "question": task.question,
                                "is_mock": model_info.get("is_mock", False),
                                "provider": model_info["provider"],
                                "model": model_info["model_name"],
                                "endpoint": raw_trace.get("endpoint", "local://mock"),
                                "http_status": raw_trace.get("http_status", "N/A"),
                                "latency_ms": latency_ms,
                                "user_prompt": raw_trace.get("user_prompt", task.question),
                                "image_bytes": raw_trace.get("image_bytes", img_bytes),
                                "image_sha256": raw_trace.get("image_sha256", img_sha),
                                "ground_truth_included": False,
                                "parse_mode": raw_trace.get("parse_mode", "mock" if model_info.get("is_mock") else "unknown"),
                                "confidence": response.get("confidence", "low"),
                                "raw_response": response.get("raw_response", response.get("error_message", "")),
                                "explanation": response.get("explanation", response.get("error_message", "")),
                                "normalized_ai": normalized,
                                "normalized_truth": norm_truth,
                                "evaluation_status": eval_status,
                                "ground_truth": answer_key.ground_truth,
                            })

                            if eval_status == "completed_correct":
                                correct_count += 1
                            elif eval_status == "completed_incorrect":
                                incorrect_count += 1
                            elif eval_status == "invalid_response":
                                invalid_count += 1
                            else:
                                error_count += 1

                        except Exception as exc:
                            error_count += 1
                            trace_records.append({
                                "task_id": task.task_id,
                                "question": task.question,
                                "is_mock": model_info.get("is_mock", False),
                                "provider": model_info["provider"],
                                "model": model_info["model_name"],
                                "evaluation_status": "api_error",
                                "raw_response": str(exc),
                                "explanation": str(exc),
                            })

                        progress.progress(
                            (i + 1) / len(tasks_to_eval),
                            text=f"Evaluated {i + 1}/{len(tasks_to_eval)} — {correct_count} correct, {incorrect_count} incorrect",
                        )

                    run.completed_at = datetime.now(timezone.utc).isoformat()
                    run.status = "completed"
                    run_repo.update_run(run)
                    progress.empty()

                    st.session_state["last_eval_traces"] = trace_records
                    st.session_state["last_eval_run_id"] = run_id

                    total_completed = correct_count + incorrect_count
                    accuracy = (correct_count / total_completed * 100) if total_completed > 0 else 0.0

                    st.success(f"Evaluation complete — Run {run_id} ({model_info['model_name']})")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", f"{accuracy:.1f}%")
                    m2.metric("Correct", correct_count)
                    m3.metric("Incorrect", incorrect_count)
                    m4.metric("Errors / invalid", error_count + invalid_count)

                    if results_list:
                        res_data = []
                        for r in results_list:
                            ak = task_repo.get_answer_key(r.task_id)
                            res_data.append({
                                "Task": r.task_id,
                                "Status": r.evaluation_status,
                                "AI answer": r.ai_response[:60] if r.ai_response else "—",
                                "Normalized": r.normalized_response[:40] if r.normalized_response else "—",
                                "Ground truth": ak.ground_truth[:40] if ak else "—",
                                "Latency": f"{r.latency_ms:.0f} ms" if r.latency_ms else "—",
                            })
                        st.dataframe(pd.DataFrame(res_data), use_container_width=True, hide_index=True)

                # Previous runs summary
                st.divider()
                st.markdown("### Previous runs")
                all_runs = run_repo.get_all_runs()
                if all_runs:
                    run_rows = []
                    for run in all_runs[:10]:
                        results = result_repo.get_results_by_run(run.run_id)
                        n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
                        n_total = sum(1 for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect"))
                        acc = (n_correct / n_total * 100) if n_total > 0 else 0.0
                        run_rows.append({
                            "Run ID": run.run_id,
                            "Provider": run.provider,
                            "Model": run.model_name,
                            "Mode": "Mock" if run.provider == "mock" else "Real API",
                            "Tasks": len(results),
                            "Accuracy": f"{acc:.1f}%",
                            "Status": run.status,
                        })
                    st.dataframe(pd.DataFrame(run_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No previous evaluation runs.")

    # ==================================================================
    # TAB 2: Custom Data & Image Test
    # ==================================================================
    with tab_custom:
        st.markdown("### Test your own image or tabular data")
        st.caption(
            "Provide an image or paste CSV/table data with a question and expected answer to test any AI model directly."
        )

        input_mode = st.radio(
            "Data input method",
            options=["Paste or upload CSV / table data", "Upload chart or image file"],
            horizontal=True,
        )

        test_image_path: str | None = None
        suggested_question = ""
        suggested_answer = ""
        suggested_type = "text"

        if input_mode == "Upload chart or image file":
            uploaded_img = st.file_uploader(
                "Upload image",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if uploaded_img is not None:
                ext = Path(uploaded_img.name).suffix or ".png"
                tmp_path = config.GENERATED_DIR / f"UPLOAD-{uuid.uuid4().hex[:8].upper()}{ext}"
                tmp_path.write_bytes(uploaded_img.getvalue())
                test_image_path = str(tmp_path)
                st.image(uploaded_img, caption=uploaded_img.name, width=520)
        else:
            csv_col, opt_col = st.columns([2, 1])
            with csv_col:
                sample_csv = "Category,Sales\nElectronics,145\nClothing,92\nFurniture,210\nBooks,68"
                csv_text = st.text_area(
                    "CSV data (first column = label, second column = numeric value)",
                    value=sample_csv,
                    height=150,
                )
            with opt_col:
                chart_kind = st.selectbox("Chart style", ["Bar chart", "Pie chart", "Line chart"])
                chart_title = st.text_input("Chart title", value="Custom Dataset")

            try:
                df_custom = pd.read_csv(io.StringIO(csv_text.strip()))
                if df_custom.shape[1] >= 2 and len(df_custom) >= 1:
                    df_custom.iloc[:, 1] = pd.to_numeric(df_custom.iloc[:, 1], errors="raise")
                    if st.button("Render chart from data"):
                        st.session_state["custom_chart_path"] = _render_custom_chart(df_custom, chart_kind, chart_title)

                    if "custom_chart_path" not in st.session_state or not os.path.exists(st.session_state["custom_chart_path"]):
                        st.session_state["custom_chart_path"] = _render_custom_chart(df_custom, chart_kind, chart_title)

                    test_image_path = st.session_state["custom_chart_path"]
                    st.image(test_image_path, caption="Rendered chart sent to AI", width=560)

                    # Auto-suggest an exact verified question from their data
                    labels = [str(x) for x in df_custom.iloc[:, 0].tolist()]
                    vals = [float(x) for x in df_custom.iloc[:, 1].tolist()]
                    max_idx = vals.index(max(vals))
                    suggested_question = f"Which {df_custom.columns[0]} has the highest {df_custom.columns[1]}?"
                    suggested_answer = labels[max_idx]
                    suggested_type = "text"
                else:
                    st.warning("Provide at least 2 columns (label, numeric value) and 1 row.")
            except Exception as exc:
                st.error(f"Could not parse CSV data: {exc}")

        q_col1, q_col2, q_col3 = st.columns([2, 1.2, 0.8])
        with q_col1:
            custom_question = st.text_input(
                "Question for the AI",
                value=suggested_question or "Which category has the highest value?",
            )
        with q_col2:
            custom_truth = st.text_input(
                "Expected ground truth answer",
                value=suggested_answer,
                placeholder="Enter expected answer to check accuracy",
            )
        with q_col3:
            custom_answer_type = st.selectbox(
                "Answer type",
                options=["text", "numeric"],
                index=0 if suggested_type == "text" else 1,
            )

        run_custom_btn = st.button(
            "Evaluate custom data",
            type="primary",
            disabled=not (test_image_path and custom_question.strip()),
        )

        if run_custom_btn and test_image_path:
            try:
                adapter = _build_adapter(provider, selected_model, effective_api_key, base_url)
                model_info = adapter.get_model_info()
                with st.spinner(f"Querying {model_info['model_name']}..."):
                    if provider == "mock":
                        response = adapter.evaluate(test_image_path, custom_question)
                    else:
                        response = adapter.evaluate(
                            test_image_path,
                            custom_question,
                            answer_type=custom_answer_type,
                        )

                ai_answer = str(response.get("answer", "") or "").strip()
                normalizer = AnswerNormalizer()
                checker = AnswerChecker(tolerance=tolerance)

                if response.get("status") == "success":
                    if custom_truth.strip():
                        check = checker.check_answer(
                            ai_answer,
                            custom_truth.strip(),
                            answer_type=custom_answer_type,
                            tolerance=tolerance,
                        )
                        eval_status = check["status"]
                        norm_ai = check["normalized_ai"]
                        norm_truth = check["normalized_truth"]
                    else:
                        eval_status = "unverified_no_ground_truth"
                        norm_ai = normalizer.normalize_answer(ai_answer, custom_answer_type)
                        norm_truth = "—"
                else:
                    eval_status = response.get("status", "api_error")
                    norm_ai = ""
                    norm_truth = custom_truth.strip() or "—"

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("AI answer", ai_answer or "—")
                c2.metric("Ground truth", custom_truth.strip() or "Not provided")
                c3.metric("Verdict", eval_status)
                c4.metric("Latency", f"{response.get('latency_ms', 0):.0f} ms")

                if eval_status == "completed_correct":
                    st.success("Accurate match against ground truth.")
                elif eval_status == "completed_incorrect":
                    st.error("Mismatch against ground truth. Inspect the raw trace below.")
                elif eval_status in ("api_error", "timeout", "invalid_response"):
                    st.error(f"Evaluation failed: {response.get('error_message') or response.get('raw_response')}")

                raw_trace = response.get("trace", {})
                trace_entry = {
                    "task_id": "CUSTOM-TEST",
                    "question": custom_question,
                    "is_mock": model_info.get("is_mock", False),
                    "provider": model_info["provider"],
                    "model": model_info["model_name"],
                    "endpoint": raw_trace.get("endpoint", "local://mock"),
                    "http_status": raw_trace.get("http_status", "N/A"),
                    "latency_ms": response.get("latency_ms", 0),
                    "user_prompt": raw_trace.get("user_prompt", custom_question),
                    "image_bytes": raw_trace.get("image_bytes", os.path.getsize(test_image_path)),
                    "image_sha256": raw_trace.get("image_sha256", "—"),
                    "ground_truth_included": False,
                    "parse_mode": raw_trace.get("parse_mode", "mock" if model_info.get("is_mock") else "unknown"),
                    "confidence": response.get("confidence", "low"),
                    "raw_response": response.get("raw_response", response.get("error_message", "")),
                    "explanation": response.get("explanation", response.get("error_message", "")),
                    "normalized_ai": norm_ai,
                    "normalized_truth": norm_truth,
                    "evaluation_status": eval_status,
                }
                st.session_state["last_eval_traces"] = [trace_entry] + st.session_state.get("last_eval_traces", [])[:19]
                with st.expander("Verification & AI trace", expanded=True):
                    _render_trace_details(trace_entry)

            except Exception as exc:
                st.error(f"Could not run evaluation: {exc}")

    # ==================================================================
    # TAB 3: Verification & Trace Log
    # ==================================================================
    with tab_verify:
        st.markdown("### How to verify the AI actually checked your data")
        st.markdown("""
        1. **Check the mode badge:** Every call displays `REAL AI API` or `MOCK SIMULATION`. Mock mode never sends images to an external model.
        2. **Inspect HTTP status and endpoint:** A real call prints the exact provider endpoint, HTTP `200`, and real network latency (typically `400 ms – 4000 ms`).
        3. **Inspect payload & SHA-256 image digest:** The trace confirms the image byte size, SHA-256 hash, and that `ground_truth_included` is `False`.
        4. **Read the raw model JSON and explanation:** The raw output panel shows the verbatim text returned by the model before normalization.
        """)
        st.divider()

        traces = st.session_state.get("last_eval_traces", [])
        if not traces:
            st.info("Run an evaluation in either tab above to inspect live AI request and response traces here.")
        else:
            st.markdown(f"### Recent trace records ({len(traces)})")
            for idx, tr in enumerate(traces):
                label = (
                    f"{tr.get('task_id')} — {tr.get('model')} — "
                    f"{tr.get('evaluation_status')} ({tr.get('latency_ms', 0):.0f} ms)"
                )
                with st.expander(label, expanded=(idx == 0)):
                    _render_trace_details(tr)
