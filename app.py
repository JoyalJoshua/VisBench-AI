"""
VisBench AI — Main Streamlit Application
Automated Visual Intelligence Benchmarking and Evaluation Platform.
"""

from __future__ import annotations

import streamlit as st

import config
from config import APP_NAME, APP_VERSION, STREAMLIT_LAYOUT

# ---------------------------------------------------------------------------
# Page configuration (MUST be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME}: Visual intelligence benchmark for vision models",
    page_icon="VB",
    layout=STREAMLIT_LAYOUT,
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design-taste-frontend dealt system (palette: swap-pastels, type: instrument, radius: soft)
# ---------------------------------------------------------------------------
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wdth,wght@75..100,400..700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
    :root {
        --p-bg: #c3d7e5;
        --p-surface: #d0e0eb;
        --p-surface-elevated: #dde9f1;
        --p-ink: #141414;
        --p-muted: #4a5068;
        --p-accent: #0f5257;
        --p-accent-hover: #0b3f43;
        --p-accent-ink: #ffffff;
        --p-inv-bg: #141414;
        --p-inv-surface: #1e1f20;
        --p-inv-ink: #c3d7e5;
        --p-inv-muted: #808b94;
        --p-line: rgba(20, 20, 20, 0.14);
        --p-line-strong: rgba(20, 20, 20, 0.24);
        --font-display: "Instrument Sans", system-ui, sans-serif;
        --font-text: "Instrument Sans", system-ui, sans-serif;
        --font-mono: "DM Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
        --display-weight: 500;
        --display-tracking: -0.028em;
        --r-lg: 20px;
        --r-md: 12px;
        --r-sm: 8px;
        --r-btn: 8px;
    }

    html, body, [class*="css"], .stApp {
        font-family: var(--font-text);
        color: var(--p-ink);
        background-color: var(--p-bg);
    }

    /* Main container: equal edges, 1280px max width */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    /* Headings: Instrument Sans at weight 500, tight tracking, sentence case */
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        font-family: var(--font-display) !important;
        font-weight: var(--display-weight) !important;
        letter-spacing: var(--display-tracking) !important;
        color: var(--p-ink) !important;
    }
    .stMarkdown h1 {
        font-size: clamp(1.9rem, 2.5vw, 2.5rem) !important;
        line-height: 1.08 !important;
        margin-bottom: 0.25rem !important;
    }
    .stMarkdown h2 {
        font-size: clamp(1.35rem, 1.8vw, 1.75rem) !important;
        line-height: 1.15 !important;
    }
    .stMarkdown h3 {
        font-size: 1.15rem !important;
        line-height: 1.25 !important;
    }
    p, li, label, .stMarkdown p {
        font-size: 1rem;
        line-height: 1.55;
        color: var(--p-ink);
    }
    code, pre, .stCodeBlock {
        font-family: var(--font-mono) !important;
    }

    /* Hide Streamlit's auto multipage nav so only our working nav sits at the top */
    [data-testid="stSidebarNav"],
    [data-testid="stSidebarNavSeparator"] {
        display: none !important;
    }

    /* Inverse sidebar: #141414 ground, #c3d7e5 ink */
    [data-testid="stSidebar"] {
        background: var(--p-inv-bg);
        border-right: 1px solid rgba(195, 215, 229, 0.12);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }
    [data-testid="stSidebar"] * {
        color: var(--p-inv-ink) !important;
    }
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {
        color: var(--p-inv-muted) !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(195, 215, 229, 0.14);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 4px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 9px 12px;
        border-radius: var(--r-sm);
        border: 1px solid transparent;
        transition: background-color 0.16s ease, transform 0.16s ease, border-color 0.16s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background-color: var(--p-inv-surface);
        border-color: rgba(195, 215, 229, 0.14);
        transform: translateX(2px);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background-color: var(--p-accent);
        border-color: rgba(195, 215, 229, 0.25);
    }

    /* Brand lockup */
    .vb-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 0 8px 0;
    }
    .vb-brand-name {
        font-family: var(--font-display);
        font-size: 1.25rem;
        font-weight: 500;
        letter-spacing: -0.025em;
        color: var(--p-inv-ink) !important;
    }
    .vb-brand-sub {
        font-size: 0.82rem;
        color: var(--p-inv-muted) !important;
        margin-top: 2px;
    }

    /* Metric cards: surface fill + 1px hairline, subtle lift on hover */
    [data-testid="stMetric"] {
        background-color: var(--p-surface);
        border: 1px solid var(--p-line);
        border-radius: var(--r-md);
        padding: 18px 20px;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: var(--p-line-strong);
    }
    [data-testid="stMetric"] label {
        color: var(--p-muted) !important;
        font-size: 0.8125rem !important;
        font-weight: 500 !important;
        letter-spacing: 0 !important;
        text-transform: none !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--p-ink) !important;
        font-family: var(--font-display) !important;
        font-size: 1.85rem !important;
        font-weight: 500 !important;
        letter-spacing: -0.025em !important;
    }

    /* Hero frame on Overview */
    .vb-hero {
        background: var(--p-surface);
        border: 1px solid var(--p-line);
        border-radius: var(--r-lg);
        padding: 28px 32px;
        margin-bottom: 24px;
    }
    .vb-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 5px 12px;
        border-radius: 999px;
        border: 1px solid var(--p-line-strong);
        background: var(--p-surface-elevated);
        font-size: 0.8125rem;
        font-weight: 500;
        color: var(--p-ink);
        margin-bottom: 14px;
    }
    .vb-hero-title {
        font-family: var(--font-display);
        font-size: clamp(1.85rem, 3vw, 2.75rem);
        font-weight: 500;
        letter-spacing: -0.032em;
        line-height: 1.06;
        color: var(--p-ink);
        margin: 0 0 10px 0;
        max-width: 22ch;
    }
    .vb-hero-lead {
        font-size: 1.05rem;
        line-height: 1.5;
        color: var(--p-muted);
        margin: 0;
        max-width: 62ch;
    }

    /* Surface cards */
    .vb-card {
        background: var(--p-surface);
        border: 1px solid var(--p-line);
        border-radius: var(--r-md);
        padding: 20px 22px;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .vb-card:hover {
        transform: translateY(-2px);
        border-color: var(--p-line-strong);
    }

    /* Inputs and containers */
    [data-testid="stExpander"],
    [data-testid="stDataFrame"],
    .stTextInput > div > div,
    .stTextArea > div > div,
    .stSelectbox > div > div,
    .stMultiSelect > div > div,
    .stNumberInput > div > div {
        background-color: var(--p-surface-elevated) !important;
        border-color: var(--p-line) !important;
        border-radius: var(--r-sm) !important;
        color: var(--p-ink) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--p-line);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: var(--r-sm);
        padding: 10px 18px;
        font-weight: 500;
        color: var(--p-muted);
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--p-surface) !important;
        color: var(--p-ink) !important;
    }

    /* Buttons: step on hover, press on click, accent primary */
    .stButton > button,
    .stDownloadButton > button {
        min-height: 44px;
        border-radius: var(--r-btn) !important;
        font-family: var(--font-text) !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        transition: transform 0.16s ease, background-color 0.16s ease, border-color 0.16s ease !important;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--p-accent) !important;
        color: var(--p-accent-ink) !important;
        border: 1px solid var(--p-accent) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--p-accent-hover) !important;
        transform: translateY(-1px);
    }
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background-color: var(--p-surface-elevated) !important;
        color: var(--p-ink) !important;
        border: 1px solid var(--p-line-strong) !important;
    }
    .stButton > button:active {
        transform: translateY(1px);
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid var(--p-line);
        margin: 1.5rem 0;
    }

    /* Status badges (no violet) */
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.8125rem;
        font-weight: 500;
        font-family: var(--font-mono);
    }
    .status-correct { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .status-incorrect { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .status-invalid { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .status-error { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .status-real { background: #ccfbf1; color: #0f5257; border: 1px solid #5eead4; }
    .status-mock { background: #e2e8f0; color: #334155; border: 1px solid #cbd5e1; }

    /* Empty state */
    .empty-state {
        text-align: left;
        padding: 28px 32px;
        background: var(--p-surface);
        border: 1px solid var(--p-line);
        border-radius: var(--r-md);
        color: var(--p-muted);
    }
    .empty-state h3 {
        color: var(--p-ink);
        margin-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar navigation with dealt geometric arc mark
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div class="vb-brand">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="12" cy="12" r="9.5" stroke="#c3d7e5" stroke-width="1.8" stroke-dasharray="42 18"/>
            <circle cx="12" cy="12" r="3.5" fill="#0f5257" stroke="#c3d7e5" stroke-width="1.4"/>
        </svg>
        <div>
            <div class="vb-brand-name">{APP_NAME}</div>
            <div class="vb-brand-sub">v{APP_VERSION} · Visual benchmark</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "Overview",
            "Challenge generator",
            "Dataset explorer",
            "AI evaluation",
            "Model comparison",
            "Performance analytics",
            "Benchmark reports",
            "Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption(f"Environment: {config.ENVIRONMENT}")
    st.caption(f"Default provider: {config.AI_PROVIDER}")
    st.caption(f"Tolerance: {config.NUMERIC_TOLERANCE}")

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
if page == "Overview":
    from pages.overview import render
    render()
elif page == "Challenge generator":
    from pages.challenge_generator import render
    render()
elif page == "Dataset explorer":
    from pages.dataset_explorer import render
    render()
elif page == "AI evaluation":
    from pages.ai_evaluation import render
    render()
elif page == "Model comparison":
    from pages.model_comparison import render
    render()
elif page == "Performance analytics":
    from pages.performance_analytics import render
    render()
elif page == "Benchmark reports":
    from pages.benchmark_reports import render
    render()
elif page == "Settings":
    from pages.settings import render
    render()
