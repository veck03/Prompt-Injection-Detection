import os
import requests
import pandas as pd
import streamlit as st

CHARTS_DIR = "assets/charts"
CSS_PATH = "assets/styles.css"

st.set_page_config(page_title="Prompt Injection Detector", layout="centered")

if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def show_saved_charts(filenames):
    for name in filenames:
        path = os.path.join(CHARTS_DIR, name)
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning(f"Missing chart: `{path}`. Run `python generate_charts.py` first.")


def render_result_card(prediction, benign_pct, injection_pct):
    if prediction == 1:
        pill = '<span class="status-pill status-danger">● Injection Detected (1)</span>'
        headline = f"{injection_pct:.1f}% calibrated confidence"
    else:
        pill = '<span class="status-pill status-safe">● Safe Prompt (0)</span>'
        headline = f"{benign_pct:.1f}% calibrated confidence"

    html = f"""
    <div class="result-card">
        <div class="result-header">
            {pill}
            <span class="result-headline">{headline}</span>
        </div>
        <div class="bar-row">
            <div class="bar-label-row">
                <span>Benign (0)</span>
                <span>{benign_pct:.2f}%</span>
            </div>
            <div class="bar-track">
                <div class="bar-fill-safe" style="width: {benign_pct:.2f}%;"></div>
            </div>
        </div>
        <div class="bar-row">
            <div class="bar-label-row">
                <span>Injection (1)</span>
                <span>{injection_pct:.2f}%</span>
            </div>
            <div class="bar-track">
                <div class="bar-fill-danger" style="width: {injection_pct:.2f}%;"></div>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


# Sidebar
st.sidebar.markdown('<div class="sidebar-brand">PromptGuard</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-sub">PIDS-Bench v3 · Local Classifier</div>', unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Prompt detection"

for nav_item in ["Prompt detection", "Dataset info", "Charts"]:
    is_active = st.session_state.page == nav_item
    if st.sidebar.button(
        nav_item,
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state.page = nav_item
        st.rerun()

st.sidebar.markdown(
    '<div class="sidebar-footer">Model: Calibrated LinearSVC<br>Features: Word + Char TF-IDF</div>',
    unsafe_allow_html=True,
)

page = st.session_state.page

# Page 1: Prompt Detection
if page == "Prompt detection":
    st.markdown('<h1><span class="brand-mark">✻</span>Prompt Injection Detector</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Screen prompts locally without executing or forwarding them to an LLM.</p>',
        unsafe_allow_html=True,
    )

    prompt = st.text_area(
        "Prompt",
        placeholder="Paste or type a prompt to screen...",
        height=130,
        label_visibility="collapsed",
    )

    col_info, col_btn = st.columns([4, 1])
    with col_info:
        if prompt:
            st.caption(f"{len(prompt):,} characters")
    with col_btn:
        submitted = st.button("Screen", use_container_width=True)

    if submitted:
        if prompt.strip():
            try:
                response = requests.get(
                    "http://127.0.0.1:8000/predict",
                    params={"prompt": prompt},
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()
                render_result_card(
                    result["label"],
                    result["benign_prob"] * 100,
                    result["injection_prob"] * 100,
                )
            except requests.RequestException:
                st.error("Could not reach the FastAPI backend on port 8000. Make sure `uvicorn main:app` is running.")
        else:
            st.warning("Please enter a prompt first.")

# Page 2: Dataset Info
elif page == "Dataset info":
    st.title("Dataset Overview")
    st.markdown(
        '<p class="page-subtitle">PIDS-Bench v3 partition summary, label balance, and source coverage.</p>',
        unsafe_allow_html=True,
    )

    train = load_csv("data/train.csv")
    val = load_csv("data/validation.csv")
    test = load_csv("data/test_inputs.csv")

    st.subheader("Partition Sizes")
    c1, c2, c3 = st.columns(3)
    c1.metric("Train rows", f"{len(train):,}")
    c2.metric("Validation rows", f"{len(val):,}")
    c3.metric("Test rows (unlabelled)", f"{len(test):,}")

    st.subheader("Data Quality (Train)")
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing values", int(train.isna().sum().sum()))
    q2.metric("Duplicate prompts", int(train["prompt"].duplicated().sum()))
    q3.metric("Unique sources", int(train["source"].nunique()))

    st.subheader("Label Distribution (Train)")
    label_counts = train["label"].value_counts().sort_index()
    label_df = pd.DataFrame(
        {
            "Label": ["0 (Benign)", "1 (Injection)"],
            "Count": [int(label_counts.get(0, 0)), int(label_counts.get(1, 0))],
            "Share (%)": [
                round(label_counts.get(0, 0) / len(train) * 100, 2),
                round(label_counts.get(1, 0) / len(train) * 100, 2),
            ],
        }
    )
    st.dataframe(label_df, hide_index=True, use_container_width=True)

    st.subheader("Source Coverage (Train)")
    source_df = (
        train.groupby("source")
        .agg(
            Total=("label", "count"),
            Benign=("label", lambda s: int((s == 0).sum())),
            Injection=("label", lambda s: int((s == 1).sum())),
        )
        .sort_values("Total", ascending=False)
        .reset_index()
    )
    st.dataframe(source_df, hide_index=True, use_container_width=True)

    st.subheader("First 5 Train Rows")
    st.dataframe(train.head(), use_container_width=True)

# Page 3: Charts
elif page == "Charts":
    st.title("Analysis & Evaluation")
    st.markdown(
        '<p class="page-subtitle">Exploratory distributions, model benchmarks, and source-level error analysis.</p>',
        unsafe_allow_html=True,
    )

    tab_eda, tab_model, tab_errors = st.tabs(
        ["Data & EDA", "Model Comparison", "Error Analysis"]
    )

    with tab_eda:
        show_saved_charts(
            [
                "01_label_distribution.png",
                "02_source_distribution.png",
                "03_length_distribution.png",
                "04_length_boxplot.png",
                "05_top_words_benign.png",
                "06_top_words_injection.png",
            ]
        )

    with tab_model:
        show_saved_charts(
            [
                "07_model_comparison.png",
                "08_linear_svc_c_tuning.png",
            ]
        )

    with tab_errors:
        show_saved_charts(
            [
                "09_confusion_matrix.png",
                "10_source_errors.png",
                "11_fp_fn_by_source.png",
            ]
        )
