"""
VisBench AI — Dataset Explorer Page

Browse, filter, and inspect generated visual challenges and their metadata.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from database.db import DatabaseManager
from database.repositories import TaskRepository


def render() -> None:
    """Render the dataset explorer page."""
    st.markdown("# 📂 Dataset Explorer")
    st.caption("Browse and inspect generated visual challenges")
    st.divider()

    db = DatabaseManager()
    db.initialize_database()
    task_repo = TaskRepository(db)

    all_tasks = task_repo.get_all_tasks()

    if not all_tasks:
        st.markdown("""
        <div class="empty-state">
            <h3>📂 No datasets available</h3>
            <p>Generate challenges from the <strong>Challenge Generator</strong> page first.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---- Filters ----
    filter_col1, filter_col2, filter_col3 = st.columns(3)

    categories = sorted(set(t.category for t in all_tasks))
    difficulties = sorted(set(t.difficulty for t in all_tasks))

    with filter_col1:
        selected_categories = st.multiselect(
            "Filter by Category",
            options=categories,
            default=categories,
            format_func=lambda x: x.replace("_", " ").title(),
        )
    with filter_col2:
        selected_difficulties = st.multiselect(
            "Filter by Difficulty",
            options=difficulties,
            default=difficulties,
            format_func=str.title,
        )
    with filter_col3:
        search_query = st.text_input("Search questions", placeholder="Type to filter...")

    # Apply filters
    filtered = [
        t for t in all_tasks
        if t.category in selected_categories
        and t.difficulty in selected_difficulties
        and (not search_query or search_query.lower() in t.question.lower())
    ]

    st.markdown(f"**Showing {len(filtered)} of {len(all_tasks)} tasks**")
    st.divider()

    # ---- Summary stats ----
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Tasks", len(filtered))
    with col2:
        st.metric("Categories", len(set(t.category for t in filtered)))
    with col3:
        st.metric("Avg Seed", int(sum(t.seed for t in filtered) / len(filtered)) if filtered else 0)

    # ---- Table view ----
    st.markdown("### 📋 Task List")

    df_data = []
    for t in filtered:
        answer_key = task_repo.get_answer_key(t.task_id)
        df_data.append({
            "Task ID": t.task_id,
            "Category": t.category.replace("_", " ").title(),
            "Difficulty": t.difficulty.title(),
            "Question": t.question[:80] + ("…" if len(t.question) > 80 else ""),
            "Answer Type": t.answer_type,
            "Seed": t.seed,
            "Valid": "✅" if (answer_key and answer_key.validation_status == "valid") else "⚠️",
        })

    if df_data:
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ---- Detail view ----
    st.divider()
    st.markdown("### 🔍 Task Detail")

    task_ids = [t.task_id for t in filtered]
    if task_ids:
        selected_task_id = st.selectbox("Select a task to inspect", options=task_ids)

        if selected_task_id:
            task = task_repo.get_task(selected_task_id)
            answer_key = task_repo.get_answer_key(selected_task_id)

            if task:
                detail_col1, detail_col2 = st.columns([1, 1])

                with detail_col1:
                    try:
                        st.image(task.image_path, caption=f"Task: {task.task_id}", use_container_width=True)
                    except Exception:
                        st.warning("Image file not found")

                with detail_col2:
                    st.markdown(f"**Task ID:** `{task.task_id}`")
                    st.markdown(f"**Category:** {task.category.replace('_', ' ').title()}")
                    st.markdown(f"**Difficulty:** {task.difficulty.title()}")
                    st.markdown(f"**Question:** {task.question}")
                    st.markdown(f"**Answer Type:** `{task.answer_type}`")
                    st.markdown(f"**Seed:** `{task.seed}`")
                    st.markdown(f"**Generator:** v{task.generator_version}")

                    if answer_key:
                        st.divider()
                        st.markdown("**🔐 Ground Truth (Private)**")
                        with st.expander("Show answer key", expanded=False):
                            st.markdown(f"**Answer:** `{answer_key.ground_truth}`")
                            st.markdown(f"**Validation:** {answer_key.validation_status}")
                            if answer_key.source_metadata:
                                st.json(answer_key.source_metadata)
