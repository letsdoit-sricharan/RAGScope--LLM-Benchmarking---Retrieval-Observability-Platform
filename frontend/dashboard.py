"""
dashboard.py
-------------
ML-style benchmark dashboard for the Local LLM Benchmarking project.
Loads historical data from benchmark_results.csv and provides 5 analysis
sections with Plotly charts and interactive sidebar filters.

Usage (run from project root):
    streamlit run frontend/dashboard.py
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from backend.benchmark_engine import benchmark_model
from data.save_results import save_results, RESULTS_FILE

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Benchmark Dashboard",
    page_icon="🤖",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f1117; }
    [data-testid="stSidebar"] { background: #1a1d27; border-right: 1px solid #2d3248; }
    .metric-card {
        background: linear-gradient(135deg, #1e2235, #252840);
        border: 1px solid #3d4266;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }
    .metric-card h2 { color: #a78bfa; font-size: 2rem; margin: 0; }
    .metric-card p  { color: #8b95b3; font-size: 0.85rem; margin: 4px 0 0; }
    .section-header {
        font-size: 1.1rem; font-weight: 700; color: #a78bfa;
        text-transform: uppercase; letter-spacing: 2px;
        border-bottom: 1px solid #2d3248; padding-bottom: 8px; margin-bottom: 16px;
    }
    .rank-badge {
        display: inline-block; font-size: 1.5rem;
        padding: 2px 10px; border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🤖 Local LLM Benchmark Dashboard")
st.markdown("Analyse and compare locally running Ollama models across quality, speed, and resource efficiency.")
st.divider()

# ── Helpers ───────────────────────────────────────────────────────────────────
PLOTLY_TEMPLATE = "plotly_dark"
MODEL_COLORS = {"phi3": "#a78bfa", "mistral": "#38bdf8", "llama3": "#34d399"}

def chart_bar(df, x, y, title, color_col=None, color_map=None):
    fig = px.bar(
        df, x=x, y=y, title=title,
        color=color_col or x,
        color_discrete_map=color_map or MODEL_COLORS,
        template=PLOTLY_TEMPLATE,
        text_auto=".2f",
    )
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        title_font_color="#a78bfa",
        font_color="#c8cfe0",
        margin=dict(t=50, b=20, l=10, r=10),
    )
    fig.update_traces(marker_line_width=0, textposition="outside")
    return fig

MODELS_ALL = ["phi3", "mistral", "llama3"]
PROMPT = "Explain machine learning in simple terms."

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Filters + Run Benchmark
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Filters")

    # Load available options from CSV if it exists
    available_models     = MODELS_ALL
    available_categories = ["All"]

    if os.path.isfile(RESULTS_FILE):
        _df_sidebar = pd.read_csv(RESULTS_FILE)
        available_models = sorted(_df_sidebar["model"].unique().tolist())
        if "category" in _df_sidebar.columns:
            available_categories = ["All"] + sorted(_df_sidebar["category"].dropna().unique().tolist())

    selected_models = st.multiselect(
        "Filter by Model",
        options=available_models,
        default=available_models,
    )
    selected_category = st.selectbox("Filter by Prompt Category", options=available_categories)

    st.divider()
    st.markdown("### 🚀 Run New Benchmark")
    bench_prompt = st.text_area(
        "Prompt",
        value=PROMPT,
        height=80,
    )
    run_clicked = st.button("▶ Run Benchmark", type="primary", use_container_width=True)

# ── Run benchmark if requested ────────────────────────────────────────────────
if run_clicked:
    if not bench_prompt.strip():
        st.warning("Enter a prompt in the sidebar before running.")
    else:
        results = []
        prog = st.progress(0, text="Starting...")
        for i, model in enumerate(MODELS_ALL):
            prog.progress(int((i / len(MODELS_ALL)) * 100), text=f"Benchmarking **{model}**…")
            with st.spinner(f"Running `{model}`…"):
                results.append(benchmark_model(model, bench_prompt))
        prog.progress(100, text="✅ Done!")
        save_results(results)
        st.success(f"💾 Saved {len(results)} result(s) to `benchmark_results.csv`. Refresh to see updated charts.")

# ── Load & filter data ────────────────────────────────────────────────────────
if not os.path.isfile(RESULTS_FILE):
    st.info("📂 No benchmark data yet. Run a benchmark from the sidebar to get started.")
    st.stop()

df_raw = pd.read_csv(RESULTS_FILE)

# Ensure backward-compat with old CSVs missing newer columns
for col in ["category", "token_count", "tokens_per_second", "quality_score", "response_text"]:
    if col not in df_raw.columns:
        df_raw[col] = None

# Apply sidebar filters
df = df_raw[df_raw["model"].isin(selected_models)].copy()
if selected_category != "All":
    df = df[df["category"] == selected_category]

if df.empty:
    st.warning("No data matches the selected filters. Adjust the sidebar options.")
    st.stop()

# ── Aggregate per model ───────────────────────────────────────────────────────
agg = (
    df.groupby("model", as_index=False)
    .agg(
        Runs            =("response_time",    "count"),
        Avg_Response_Time=("response_time",   "mean"),
        Avg_CPU         =("cpu_usage",        "mean"),
        Avg_Memory      =("memory_usage",     "mean"),
        Avg_Tokens_ps   =("tokens_per_second","mean"),
        Avg_Quality     =("quality_score",    "mean"),
    )
    .round(3)
    .sort_values("Avg_Quality", ascending=False)
    .reset_index(drop=True)
)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — KPI Cards
# ═══════════════════════════════════════════════════════════════════════════════
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
fastest  = agg.loc[agg["Avg_Response_Time"].idxmin(), "model"]
smartest = agg.loc[agg["Avg_Quality"].idxmax(),       "model"]
fastest_tps = agg.loc[agg["Avg_Tokens_ps"].idxmax(),  "model"]
total_runs  = int(df["model"].count())

for col, title, value in [
    (kpi1, "Total Runs",      str(total_runs)),
    (kpi2, "Fastest Model",   fastest),
    (kpi3, "Best Quality",    smartest),
    (kpi4, "Highest Tok/s",   fastest_tps),
]:
    col.markdown(f"""
    <div class="metric-card">
        <h2>{value}</h2>
        <p>{title}</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — MODEL LEADERBOARD
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-header">🏆 Model Leaderboard</p>', unsafe_allow_html=True)
st.caption("Ranked by average quality score (higher = better). Filters applied.")

medals = ["🥇", "🥈", "🥉"] + [f"#{i}" for i in range(4, 20)]
leaderboard = agg.copy()
leaderboard.insert(0, "Rank", medals[:len(leaderboard)])
leaderboard.columns = ["Rank", "Model", "Runs", "Avg Response Time (s)",
                        "Avg CPU (%)", "Avg Memory (MB)",
                        "Avg Tokens/s", "Avg Quality Score"]
st.dataframe(leaderboard, use_container_width=True, hide_index=True)

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PERFORMANCE METRICS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-header">⚡ Performance Metrics</p>', unsafe_allow_html=True)

pc1, pc2 = st.columns(2)
with pc1:
    fig = chart_bar(agg, x="model", y="Avg_Response_Time",
                    title="Avg Response Time (s) — lower is faster")
    st.plotly_chart(fig, use_container_width=True)

with pc2:
    fig = chart_bar(agg, x="model", y="Avg_Tokens_ps",
                    title="Avg Tokens per Second — higher is faster")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — RESOURCE USAGE
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-header">🖥️ Resource Usage</p>', unsafe_allow_html=True)

rc1, rc2 = st.columns(2)
with rc1:
    fig = chart_bar(agg, x="model", y="Avg_CPU",
                    title="Avg CPU Usage (%) during Inference")
    st.plotly_chart(fig, use_container_width=True)

with rc2:
    fig = chart_bar(agg, x="model", y="Avg_Memory",
                    title="Avg Memory Usage (MB)")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — QUALITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-header">🎯 Quality Analysis</p>', unsafe_allow_html=True)

qc1, qc2 = st.columns(2)

with qc1:
    fig = chart_bar(agg, x="model", y="Avg_Quality",
                    title="Avg Quality Score (1–10)")
    fig.update_layout(yaxis_range=[0, 10])
    st.plotly_chart(fig, use_container_width=True)

with qc2:
    # Quality score distribution as a box plot if per-run data available
    if df["quality_score"].notna().any():
        fig2 = px.box(
            df[df["quality_score"] != -1],
            x="model", y="quality_score",
            color="model",
            color_discrete_map=MODEL_COLORS,
            template=PLOTLY_TEMPLATE,
            title="Quality Score Distribution per Model",
            points="all",
        )
        fig2.update_layout(
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            title_font_color="#a78bfa",
            font_color="#c8cfe0",
            margin=dict(t=50, b=20, l=10, r=10),
            yaxis_range=[0, 11],
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Not enough quality score data for distribution chart.")

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MODEL RESPONSES COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-header">💬 Model Responses Comparison</p>', unsafe_allow_html=True)
st.caption("Showing responses from the **most recent benchmark run**. Expand each model to read the full output.")

if "response_text" not in df.columns or df["response_text"].isna().all():
    st.info("💡 No response text available yet. Run a new benchmark to capture model responses.")
else:
    # Identify the latest run: the last group of rows sharing the same timestamp
    # (we sort by CSV row order and take the last N rows = 1 per model per filtered set)
    df_with_text = df[df["response_text"].notna() & (df["response_text"] != "")]

    # Get the most recent entry per model (last occurrence in CSV)
    latest = (
        df_with_text
        .groupby("model", as_index=False)
        .last()
        .sort_values("response_time")  # fastest first
    )

    for _, row in latest.iterrows():
        model   = row["model"]
        rt      = row.get("response_time", "N/A")
        tps     = row.get("tokens_per_second", "N/A")
        qs      = row.get("quality_score", "N/A")
        cat     = row.get("category", "")
        label   = f"🤖 {model.capitalize()} Response"
        if cat:
            label += f"  —  *{cat}*"

        accent = MODEL_COLORS.get(model, "#a78bfa")

        with st.expander(label, expanded=False):
            # Stats row
            m1, m2, m3 = st.columns(3)
            m1.metric("⏱ Response Time", f"{rt} s")
            m2.metric("⚡ Tokens / sec",  f"{round(float(tps), 2) if tps != 'N/A' else 'N/A'}")
            m3.metric("🎯 Quality Score",  f"{qs} / 10" if qs not in ("N/A", -1, None) else "N/A")

            st.markdown("---")

            # Full response text
            st.markdown(
                f"<div style='background:#1a1d27; border-left:3px solid {accent}; "
                f"padding:16px 20px; border-radius:8px; color:#dde3f5; "
                f"font-size:0.95rem; line-height:1.7;'>"
                f"{row['response_text']}"
                f"</div>",
                unsafe_allow_html=True,
            )

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Full Benchmark History
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-header">🗂️ Full Benchmark History</p>', unsafe_allow_html=True)
display_cols = ["model", "category", "response_time", "cpu_usage", "memory_usage",
                "response_length", "token_count", "tokens_per_second", "quality_score"]
st.dataframe(df[[c for c in display_cols if c in df.columns]],
             use_container_width=True, hide_index=True)
