"""
VisBench AI — AI Evaluation Page

Run AI model evaluations on generated visual challenges.
Submit images and questions to vision-capable models and collect responses.
"""

from __future__ import annotations

import streamlit as st
import uuid
import time
from datetime import datetime, timezone

from database.db import DatabaseManager
from database.models import ModelRun, EvaluationResult
from database.repositories import TaskRepository, RunRepository, ResultRepository
from ai_engine.mock_adapter import MockVisionAdapter
from ai_engine.api_adapter import APIVisionAdapter
from ai_engine.prompt_manager import PromptManager
from ai_engine.response_processor import ResponseProcessor
from evaluator.answer_checker import AnswerChecker
from evaluator.answer_normalizer import AnswerNormalizer
from evaluator.error_classifier import ErrorClassifier
import config


def render() -> None:
    """Render the AI evaluation page."""
    st.markdown("# 🤖 AI Evaluation Center")
    st.caption("Evaluate AI vision models against generated challenges")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    task_repo = TaskRepository(db)
    run_repo = RunRepository(db)
    result_repo = ResultRepository(db)

    all_tasks = task_repo.get_all_tasks()

    if not all_tasks:
        st.markdown("""
        <div class="empty-state">
            <h3>🤖 No challenges to evaluate</h3>
            <p>Generate challenges from the <strong>Challenge Generator</strong> page first.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---- Evaluation Config ----
    col_config, col_results = st.columns([1, 2])

    with col_config:
        st.markdown("### Evaluation Settings")

        # Model selection
        provider = st.selectbox(
            "AI Provider",
            options=["mock", "google", "openai"],
            format_func=lambda x: {
                "mock": "🏷️ Mock Vision (Testing)",
                "google": "🔮 Google Gemini",
                "openai": "🤖 OpenAI GPT-4V",
            }.get(x, x),
        )

        if provider != "mock":
            if not config.AI_API_KEY:
                st.warning(f"⚠️ No API key configured for {provider}. Set `AI_API_KEY` in your `.env` file.")

        # Task selection
        st.markdown("**Task Selection**")
        categories = sorted(set(t.category for t in all_tasks))
        selected_cats = st.multiselect(
            "Categories",
            options=categories,
            default=categories,
            format_func=lambda x: x.replace("_", " ").title(),
        )
        difficulties = ["easy", "medium", "hard"]
        selected_diffs = st.multiselect(
            "Difficulties",
            options=difficulties,
            default=difficulties,
            format_func=str.title,
        )

        # Filter tasks
        eval_tasks = [
            t for t in all_tasks
            if t.category in selected_cats and t.difficulty in selected_diffs
        ]
        st.markdown(f"**{len(eval_tasks)} tasks selected**")

        max_tasks = st.slider("Max tasks to evaluate", 1, min(100, len(eval_tasks)) if eval_tasks else 1, min(len(eval_tasks), 20) if eval_tasks else 1)

        st.divider()

        run_btn = st.button(
            "🚀 Start Evaluation",
            use_container_width=True,
            type="primary",
            disabled=len(eval_tasks) == 0,
        )

    # ---- Run evaluation ----
    with col_results:
        st.markdown("### Evaluation Results")

        if run_btn and eval_tasks:
            tasks_to_eval = eval_tasks[:max_tasks]
            run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"

            # Create model adapter
            if provider == "mock":
                adapter = MockVisionAdapter()
                st.info("🏷️ **Mock evaluation mode** — Results are simulated for pipeline testing only.")
            else:
                try:
                    adapter = APIVisionAdapter()
                except Exception as e:
                    st.error(f"Failed to initialize API adapter: {e}")
                    return

            model_info = adapter.get_model_info()

            # Create run record
            run = ModelRun(
                run_id=run_id,
                model_name=model_info["model_name"],
                provider=model_info["provider"],
                dataset_version=config.GENERATOR_VERSION,
                started_at=datetime.now(timezone.utc).isoformat(),
                completed_at=None,
                status="running",
                config={"max_tasks": max_tasks, "categories": selected_cats, "difficulties": selected_diffs},
            )
            run_repo.create_run(run)

            # Run evaluation
            checker = AnswerChecker()
            normalizer = AnswerNormalizer()
            classifier = ErrorClassifier()
            processor = ResponseProcessor()
            prompt_mgr = PromptManager()

            progress = st.progress(0, text="Starting evaluation...")
            results_list = []

            correct_count = 0
            incorrect_count = 0
            invalid_count = 0
            error_count = 0

            for i, task in enumerate(tasks_to_eval):
                try:
                    answer_key = task_repo.get_answer_key(task.task_id)
                    if not answer_key:
                        continue

                    # Send to AI model
                    start_time = time.time()
                    response = adapter.evaluate(task.image_path, task.question)
                    latency_ms = (time.time() - start_time) * 1000

                    if response["status"] == "success":
                        # Parse and normalize response
                        parsed = processor.parse_response(response.get("raw_response", response.get("answer", "")))
                        ai_answer = parsed.get("answer", response.get("answer", ""))
                        normalized = normalizer.normalize_answer(str(ai_answer), task.answer_type)

                        # Check against ground truth
                        check_result = checker.check_answer(
                            str(ai_answer),
                            answer_key.ground_truth,
                            task.answer_type,
                        )
                        eval_status = check_result["status"]

                        # Classify errors
                        error_cat = None
                        if eval_status == "completed_incorrect":
                            error_cat = classifier.classify_error(
                                {"category": task.category, "answer_type": task.answer_type},
                                str(ai_answer),
                                answer_key.ground_truth,
                            )
                    elif response["status"] == "timeout":
                        ai_answer = ""
                        normalized = ""
                        eval_status = "timeout"
                        error_cat = None
                    else:
                        ai_answer = response.get("answer", "")
                        normalized = ""
                        eval_status = "api_error"
                        error_cat = None

                    # Save result
                    result = EvaluationResult(
                        result_id=f"RES-{uuid.uuid4().hex[:8].upper()}",
                        run_id=run_id,
                        task_id=task.task_id,
                        ai_response=str(ai_answer),
                        normalized_response=normalized,
                        is_correct=eval_status == "completed_correct",
                        evaluation_status=eval_status,
                        error_category=error_cat,
                        latency_ms=response.get("latency_ms", latency_ms),
                    )
                    result_repo.save_result(result)
                    results_list.append(result)

                    # Update counters
                    if eval_status == "completed_correct":
                        correct_count += 1
                    elif eval_status == "completed_incorrect":
                        incorrect_count += 1
                    elif eval_status == "invalid_response":
                        invalid_count += 1
                    else:
                        error_count += 1

                except Exception as e:
                    error_count += 1

                progress.progress(
                    (i + 1) / len(tasks_to_eval),
                    text=f"Evaluated {i+1}/{len(tasks_to_eval)} — ✅ {correct_count} correct, ❌ {incorrect_count} incorrect"
                )

            # Complete run
            run.completed_at = datetime.now(timezone.utc).isoformat()
            run.status = "completed"
            run_repo.update_run(run)
            progress.empty()

            # Show summary
            total_completed = correct_count + incorrect_count
            accuracy = (correct_count / total_completed * 100) if total_completed > 0 else 0.0

            st.success(f"✅ Evaluation complete! Run ID: `{run_id}`")

            if model_info.get("is_mock"):
                st.warning("🏷️ These results are from a **mock adapter** and do not represent real AI model performance.")

            # Summary metrics
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Accuracy", f"{accuracy:.1f}%")
            with m2:
                st.metric("Correct", correct_count)
            with m3:
                st.metric("Incorrect", incorrect_count)
            with m4:
                st.metric("Errors/Invalid", error_count + invalid_count)

            # Results table
            if results_list:
                import pandas as pd
                res_data = []
                for r in results_list:
                    t = task_repo.get_task(r.task_id)
                    ak = task_repo.get_answer_key(r.task_id)
                    status_emoji = {
                        "completed_correct": "✅",
                        "completed_incorrect": "❌",
                        "invalid_response": "⚠️",
                        "api_error": "🔴",
                        "timeout": "⏱️",
                    }.get(r.evaluation_status, "❓")
                    res_data.append({
                        "Task": r.task_id,
                        "Status": f"{status_emoji} {r.evaluation_status}",
                        "AI Answer": r.ai_response[:40] if r.ai_response else "—",
                        "Ground Truth": ak.ground_truth[:40] if ak else "—",
                        "Latency": f"{r.latency_ms:.0f}ms" if r.latency_ms else "—",
                    })
                df = pd.DataFrame(res_data)
                st.dataframe(df, use_container_width=True, hide_index=True)

        # ---- Show previous runs ----
        st.divider()
        st.markdown("### 📜 Previous Runs")

        all_runs = run_repo.get_all_runs()
        if all_runs:
            for run in reversed(all_runs[-5:]):
                results = result_repo.get_results_by_run(run.run_id)
                n_correct = sum(1 for r in results if r.evaluation_status == "completed_correct")
                n_total = sum(1 for r in results if r.evaluation_status in ("completed_correct", "completed_incorrect"))
                acc = (n_correct / n_total * 100) if n_total > 0 else 0.0
                mock_label = " 🏷️ Mock" if run.provider == "mock" else ""
                st.markdown(
                    f"- **{run.run_id}** | {run.model_name}{mock_label} | "
                    f"{len(results)} tasks | {acc:.1f}% accuracy | {run.status}"
                )
        else:
            st.info("No previous evaluation runs.")
