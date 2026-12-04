"""
VisBench AI — Challenge Generator Page

Generate synthetic visual challenges across standard charts, spatial reflections
(water image, mirror image), and encoded visual ciphers.
"""

from __future__ import annotations

import streamlit as st

import config
from database.db import DatabaseManager
from database.models import AnswerKey, Task
from database.repositories import TaskRepository
from generator.adversarial_generator import AdversarialGenerator
from generator.chart_generator import ChartGenerator
from generator.pattern_generator import PatternGenerator
from generator.seed_manager import SeedManager
from generator.shape_generator import ShapeGenerator
from ground_truth.answer_calculator import AnswerCalculator
from ground_truth.validator import TaskValidator
from questions.difficulty_manager import DifficultyManager
from questions.question_generator import QuestionGenerator
from questions.question_templates import QuestionTemplates

_CATEGORY_OPTIONS = [
    "water_image",
    "mirror_image",
    "encoded_data",
    "bar_chart",
    "pie_chart",
    "line_chart",
    "geometric_shapes",
    "visual_pattern",
]

_CATEGORY_LABELS = {
    "water_image": "Water Image (Vertical Reflection)",
    "mirror_image": "Mirror Image (Horizontal Reflection)",
    "encoded_data": "Encoded Data (Ciphers & Binary Bars)",
    "bar_chart": "Bar Chart (Grouped & Diverging on Hard/Expert)",
    "pie_chart": "Pie / Donut Chart (Raw Counts on Hard/Expert)",
    "line_chart": "Line Chart (Multi-Series & Dual-Axis)",
    "geometric_shapes": "Geometric Shapes (Vertices & Hollow/Filled)",
    "visual_pattern": "Visual Pattern (Latin Square & Dual-Rule)",
}


def render() -> None:
    """Render the challenge generator page."""
    st.markdown("# Challenge generator")
    st.caption("Create synthetic and adversarial visual reasoning challenges with verified source ground truth.")
    st.divider()

    col_config, col_preview = st.columns([1, 2])

    with col_config:
        st.markdown("### Generation settings")

        category = st.selectbox(
            "Visual category",
            options=_CATEGORY_OPTIONS,
            format_func=lambda x: _CATEGORY_LABELS.get(x, x.replace("_", " ").title()),
        )

        difficulty = st.selectbox(
            "Difficulty level",
            options=["hard", "expert", "medium", "easy"],
            format_func=lambda d: {
                "easy": "Easy — Direct visual reading",
                "medium": "Medium — Unlabeled / 2D rules",
                "hard": "Hard — Multi-hop / reflections / ciphers",
                "expert": "Expert — Adversarial / dual-layer / dual-axis",
            }.get(d, d.title()),
        )

        num_tasks = st.slider("Number of tasks", min_value=1, max_value=50, value=5)

        seed_mode = st.radio(
            "Seed control",
            options=["Random", "Fixed seed"],
            horizontal=True,
        )

        if seed_mode == "Fixed seed":
            base_seed = st.number_input("Base seed", min_value=1, max_value=99999, value=42)
        else:
            base_seed = None

        st.divider()

        generate_btn = st.button(
            "Generate challenges",
            use_container_width=True,
            type="primary",
        )

    with col_preview:
        st.markdown("### Generated challenges")

        if generate_btn:
            db = DatabaseManager()
            db.initialize_database()
            task_repo = TaskRepository(db)
            seed_mgr = SeedManager()
            chart_gen = ChartGenerator()
            shape_gen = ShapeGenerator()
            pattern_gen = PatternGenerator()
            adv_gen = AdversarialGenerator()
            q_gen = QuestionGenerator(QuestionTemplates(), DifficultyManager())
            calc = AnswerCalculator()
            validator = TaskValidator()

            progress = st.progress(0, text="Generating challenges...")
            generated_tasks = []
            errors = []

            for i in range(num_tasks):
                try:
                    seed = int(base_seed) + i if base_seed is not None else seed_mgr.generate_seed()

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
                    elif category == "water_image":
                        task_data = adv_gen.generate_water_image(seed=seed, difficulty=difficulty)
                    elif category == "mirror_image":
                        task_data = adv_gen.generate_mirror_image(seed=seed, difficulty=difficulty)
                    elif category == "encoded_data":
                        task_data = adv_gen.generate_encoded_data(seed=seed, difficulty=difficulty)
                    else:
                        continue

                    question_data = q_gen.generate_question(task_data)
                    answer_data = calc.calculate_answer(task_data, question_data)
                    validation = validator.validate_task(task_data, question_data, answer_data)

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
                except Exception as exc:
                    errors.append(f"Task {i + 1}: {exc}")

                progress.progress((i + 1) / num_tasks, text=f"Generated {i + 1}/{num_tasks} tasks...")

            progress.empty()

            if errors:
                with st.expander(f"{len(errors)} error(s) during generation", expanded=False):
                    for err in errors:
                        st.error(err)

            st.success(f"Generated {len(generated_tasks)} challenge(s).")
            st.session_state["last_generated"] = generated_tasks

        if st.session_state.get("last_generated"):
            tasks = st.session_state["last_generated"]
            st.markdown(f"**Showing {len(tasks)} generated tasks**")

            for i, item in enumerate(tasks):
                with st.expander(
                    f"Task {i + 1}: {item['task'].task_id} — {item['task'].category.replace('_', ' ').title()} ({item['task'].difficulty})",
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
                        st.markdown(f"**Answer type:** `{item['question']['answer_type']}`")
                        st.markdown(f"**Ground truth:** `{item['answer']['ground_truth']}`")
                        st.markdown(f"**Seed:** `{item['task'].seed}`")
                        st.markdown(f"**Validation:** `{item['validation']['validation_status']}`")
        elif not generate_btn:
            st.markdown("""
            <div class="empty-state">
                <h3>No challenges generated yet</h3>
                <p>Select a category (such as Water Image, Mirror Image, or Encoded Data) and difficulty on the left, then click <strong>Generate challenges</strong>.</p>
            </div>
            """, unsafe_allow_html=True)
