"""
VisBench AI — Challenge Generator Page

Generate synthetic visual challenges with configurable categories,
difficulty levels, and random seeds.
"""

from __future__ import annotations

import streamlit as st
import uuid

from database.db import DatabaseManager
from database.models import Task, AnswerKey
from database.repositories import TaskRepository
from generator.chart_generator import ChartGenerator
from generator.shape_generator import ShapeGenerator
from generator.pattern_generator import PatternGenerator
from generator.seed_manager import SeedManager
from questions.question_generator import QuestionGenerator
from questions.question_templates import QuestionTemplates
from questions.difficulty_manager import DifficultyManager
from ground_truth.answer_calculator import AnswerCalculator
from ground_truth.validator import TaskValidator
import config


def render() -> None:
    """Render the challenge generator page."""
    st.markdown("# ⚡ Challenge Generator")
    st.caption("Generate synthetic visual reasoning challenges for AI evaluation")
    st.divider()

    # ---- Configuration sidebar ----
    col_config, col_preview = st.columns([1, 2])

    with col_config:
        st.markdown("### Generation Settings")

        category = st.selectbox(
            "Visual Category",
            options=["bar_chart", "pie_chart", "line_chart", "geometric_shapes", "visual_pattern"],
            format_func=lambda x: x.replace("_", " ").title(),
        )

        difficulty = st.selectbox(
            "Difficulty Level",
            options=["easy", "medium", "hard"],
            format_func=str.title,
        )

        num_tasks = st.slider("Number of Tasks", min_value=1, max_value=50, value=5)

        seed_mode = st.radio(
            "Seed Control",
            options=["Random", "Fixed Seed"],
            horizontal=True,
        )

        if seed_mode == "Fixed Seed":
            base_seed = st.number_input("Base Seed", min_value=1, max_value=99999, value=42)
        else:
            base_seed = None

        st.divider()

        generate_btn = st.button(
            "🚀 Generate Challenges",
            use_container_width=True,
            type="primary",
        )

    # ---- Generation logic ----
    with col_preview:
        st.markdown("### Generated Challenges")

        if generate_btn:
            db = DatabaseManager()
            db.initialize_database()
            task_repo = TaskRepository(db)
            seed_mgr = SeedManager()
            chart_gen = ChartGenerator()
            shape_gen = ShapeGenerator()
            pattern_gen = PatternGenerator()
            templates = QuestionTemplates()
            diff_mgr = DifficultyManager()
            q_gen = QuestionGenerator(templates, diff_mgr)
            calc = AnswerCalculator()
            validator = TaskValidator()

            progress = st.progress(0, text="Generating challenges...")
            generated_tasks = []
            errors = []

            for i in range(num_tasks):
                try:
                    seed = base_seed + i if base_seed is not None else seed_mgr.generate_seed()

                    # Generate visual
                    if category == "bar_chart":
                        task_data = chart_gen.generate_bar_chart(seed=seed, difficulty=difficulty)
                    elif category == "pie_chart":
                        task_data = chart_gen.generate_pie_chart(seed=seed, difficulty=difficulty)
                    elif category == "line_chart":
                        task_data = chart_gen.generate_line_chart(seed=seed, difficulty=difficulty)
                    elif category == "geometric_shapes":
                        task_data = shape_gen.generate_shapes(seed=seed, difficulty=difficulty)
                    elif category == "visual_pattern":
                        task_data = pattern_gen.generate_pattern(seed=seed, difficulty=difficulty)
                    else:
                        continue

                    # Generate question
                    question_data = q_gen.generate_question(task_data)

                    # Calculate ground truth
                    answer_data = calc.calculate_answer(task_data, question_data)

                    # Validate
                    validation = validator.validate_task(task_data, question_data, answer_data)

                    # Store in database
                    task = Task(
                        task_id=task_data["task_id"],
                        category=task_data["category"],
                        difficulty=difficulty,
                        question=question_data["question"],
                        image_path=task_data["image_path"],
                        answer_type=question_data["answer_type"],
                        seed=seed,
                        generator_version=config.GENERATOR_VERSION,
                    )
                    task_repo.save_task(task)

                    answer_key = AnswerKey(
                        task_id=task_data["task_id"],
                        ground_truth=str(answer_data["ground_truth"]),
                        source_metadata=task_data.get("source_data", {}),
                        validation_status=validation["validation_status"],
                    )
                    task_repo.save_answer_key(answer_key)

                    generated_tasks.append({
                        "task": task,
                        "question": question_data,
                        "answer": answer_data,
                        "validation": validation,
                        "image_path": task_data["image_path"],
                    })
                except Exception as e:
                    errors.append(f"Task {i+1}: {str(e)}")

                progress.progress((i + 1) / num_tasks, text=f"Generated {i+1}/{num_tasks} tasks...")

            progress.empty()

            if errors:
                with st.expander(f"⚠️ {len(errors)} error(s) during generation", expanded=False):
                    for err in errors:
                        st.error(err)

            # Show results
            st.success(f"✅ Generated {len(generated_tasks)} challenges successfully!")

            # Store in session state for preview
            st.session_state["last_generated"] = generated_tasks

        # Preview generated tasks
        if "last_generated" in st.session_state and st.session_state["last_generated"]:
            tasks = st.session_state["last_generated"]
            st.markdown(f"**Showing {len(tasks)} generated tasks:**")

            for i, item in enumerate(tasks):
                with st.expander(
                    f"Task {i+1}: {item['task'].task_id} — {item['task'].category.replace('_', ' ').title()} ({item['task'].difficulty})",
                    expanded=(i == 0),
                ):
                    img_col, info_col = st.columns([1, 1])
                    with img_col:
                        try:
                            st.image(item["image_path"], use_container_width=True)
                        except Exception:
                            st.warning("Image not found")
                    with info_col:
                        st.markdown(f"**Question:** {item['question']['question']}")
                        st.markdown(f"**Answer Type:** `{item['question']['answer_type']}`")
                        st.markdown(f"**Seed:** `{item['task'].seed}`")
                        v_status = item["validation"]["validation_status"]
                        if v_status == "valid":
                            st.markdown(f"**Validation:** ✅ {v_status}")
                        else:
                            st.markdown(f"**Validation:** ⚠️ {v_status}")
        elif not generate_btn:
            st.markdown("""
            <div class="empty-state">
                <h3>📸 No challenges generated yet</h3>
                <p>Configure the settings on the left and click <strong>Generate Challenges</strong>.</p>
            </div>
            """, unsafe_allow_html=True)
