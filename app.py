"""
VisBench AI — Main Streamlit Application
Automated Visual Intelligence Benchmarking and Evaluation Platform

Entry point for the Streamlit dashboard.
"""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, APP_VERSION, STREAMLIT_PAGE_ICON, STREAMLIT_LAYOUT

# ---------------------------------------------------------------------------
# Page configuration (MUST be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    page_icon=STREAMLIT_PAGE_ICON,
    layout=STREAMLIT_LAYOUT,
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for professional look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1419 0%, #1a2332 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li,
    [data-testid="stSidebar"] .stMarkdown label {
        color: #e1e8f0;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    [data-testid="stMetric"] label {
        color: #64748b;
        font-size: 0.85rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0f172a;
        font-size: 1.8rem;
        font-weight: 700;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid #e2e8f0;
        margin: 1.5rem 0;
    }

    /* Header area */
    .app-header {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 1rem;
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
    }
    .app-subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-top: -0.5rem;
    }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .status-correct { background: #dcfce7; color: #166534; }
    .status-incorrect { background: #fee2e2; color: #991b1b; }
    .status-invalid { background: #fef3c7; color: #92400e; }
    .status-error { background: #fce4ec; color: #c62828; }
    .status-mock { background: #e8eaf6; color: #283593; }

    /* Empty state */
    .empty-state {
        text-align: center;
        padding: 3rem 2rem;
        color: #94a3b8;
    }
    .empty-state h3 {
        color: #64748b;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"## {STREAMLIT_PAGE_ICON} {APP_NAME}")
    st.caption(f"v{APP_VERSION} • Visual Intelligence Benchmarking")
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "🏠 Overview",
            "⚡ Challenge Generator",
            "📂 Dataset Explorer",
            "🤖 AI Evaluation",
            "📊 Model Comparison",
            "📈 Performance Analytics",
            "📋 Benchmark Reports",
            "⚙️ Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption(f"Environment: **{__import__('config').ENVIRONMENT}**")
    st.caption(f"AI Provider: **{__import__('config').AI_PROVIDER}**")

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
# Strip emoji prefix for clean page name
page_name = page.split(" ", 1)[1] if " " in page else page

if page_name == "Overview":
    from pages.overview import render
    render()
elif page_name == "Challenge Generator":
    from pages.challenge_generator import render
    render()
elif page_name == "Dataset Explorer":
    from pages.dataset_explorer import render
    render()
elif page_name == "AI Evaluation":
    from pages.ai_evaluation import render
    render()
elif page_name == "Model Comparison":
    from pages.model_comparison import render
    render()
elif page_name == "Performance Analytics":
    from pages.performance_analytics import render
    render()
elif page_name == "Benchmark Reports":
    from pages.benchmark_reports import render
    render()
elif page_name == "Settings":
    from pages.settings import render
    render()
