import numpy as np
import pandas as pd
import streamlit as st
from chart_engine import build_chart
from llm_router import generate_executive_summary, get_analysis_plan, run_duckdb_query
from stats_engine import compare_two_groups, test_categorical_association, test_correlation

st.set_page_config(page_title="AI Stat-Copilot", page_icon="📊", layout="wide")
st.title("📊 AI Stat-Copilot: Automated Hypothesis Testing & Visual Gallery")
st.caption("Upload any CSV to automatically generate all 5 chart categories, statistical tests, and AI SQL insights.")


def show_chart(fig):
    """Safely renders a Plotly figure only if it is valid."""
    if fig is not None:
        st.plotly_chart(fig, width="stretch")


uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin1")


    with st.expander("Preview Uploaded Dataset", expanded=False):
        st.dataframe(df.head(10), width="stretch")

    # Auto-detect single column names safely without brackets
    cat_cols = [c for c in df.columns if 2 <= df[c].nunique() <= 15]
    cat_1 = next(iter(cat_cols), next(iter(df.columns)))
    cat_2_candidates = [c for c in df.columns if c != cat_1 and 2 <= df[c].nunique() <= 20]
    cat_2 = next(iter(cat_2_candidates), next((c for c in df.columns if c != cat_1), cat_1))

    # Pick numeric columns that are NOT the category column (works even on 4-row summary tables!)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != cat_1 and df[c].nunique() > 5]
    if not num_cols:
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != cat_1]
    if not num_cols:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
    num_it = iter(num_cols)
    num_1 = next(num_it, cat_1)
    num_2 = next(num_it, num_1)
    num_3 = next(num_it, num_1)
    time_col = next(iter(date_cols), cat_2)

    # ==========================================
    # PART 1: AUTOMATIC 5-CATEGORY VISUAL GALLERY
    # ==========================================
    st.header("🎨 Automatic All-Charts Gallery")
    t1, t2, t3, t4, t5 = st.tabs([
        "1. Comparing Categories",
        "2. Trends Over Time",
        "3. Parts of a Whole & Hierarchies",
        "4. Relationships & Correlations",
        "5. Distributions & Maps",
    ])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            show_chart(build_chart(df, "bar", cat_1, num_1))
            show_chart(build_chart(df, "waterfall", time_col, num_1))
        with c2:
            show_chart(build_chart(df, "grouped_bar", time_col, num_1, cat_1))
            show_chart(build_chart(df, "radar", time_col, num_1))

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            show_chart(build_chart(df, "line", time_col, num_1))
        with c2:
            show_chart(build_chart(df, "area", time_col, num_1))

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            show_chart(build_chart(df, "pie", cat_1, num_1))
            show_chart(build_chart(df, "funnel", cat_1, num_1))
            show_chart(build_chart(df, "treemap", cat_1, num_1, time_col))
        with c2:
            show_chart(build_chart(df, "stacked_bar", time_col, num_1, cat_1))
            show_chart(build_chart(df, "sunburst", cat_1, num_1, time_col))

    with t4:
        c1, c2 = st.columns(2)
        with c1:
            show_chart(build_chart(df, "scatter", num_1, num_2, cat_1))
            show_chart(build_chart(df, "heatmap", num_1, num_2))
        with c2:
            show_chart(build_chart(df, "bubble", num_1, num_2, num_3))
            show_chart(build_chart(df, "sankey", cat_1, time_col))

    with t5:
        c1, c2 = st.columns(2)
        geo_cols = [c for c in df.columns if any(k in c.lower() for k in ["country", "nation", "region", "state", "location"])]
        with c1:
            show_chart(build_chart(df, "violin", cat_1, num_1))
            show_chart(build_chart(df, "box", cat_1, num_1))
        with c2:
            show_chart(build_chart(df, "histogram", cat_1, num_1))
            if geo_cols:
                show_chart(build_chart(df, "map", next(iter(geo_cols)), num_1))
            else:
                show_chart(build_chart(df, "ecdf", cat_1, num_1))

    st.divider()

    # ==========================================
    # PART 2: CUSTOM AI QUESTION & SQL COPILOT
    # ==========================================
    st.header("💬 Ask a Custom Statistical Question")
    question = st.text_input(
        "Ask anything about your data in plain English:",
        placeholder="e.g., Is there a significant difference in duration_days between event 0 and event 1?",
    )

    if st.button("Run Statistical Analysis", type="primary") and question:
        with st.spinner("Generating SQL, validating assumptions, and building visualizations..."):
            try:
                plan = get_analysis_plan(df, question)
                sliced_df = run_duckdb_query(df, plan["sql_query"])

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("1. Generated DuckDB SQL & Data Slice")
                    st.code(plan["sql_query"], language="sql")
                    st.info(f"**AI Reasoning ({plan.get('chart_type', 'auto')} chart):** {plan['reasoning']}")
                    st.dataframe(sliced_df.head(15), width="stretch")

                with col2:
                    st.subheader("2. Statistical Test & Visualization")
                    results = {}

                    if plan["test_type"] == "two_group_numeric":
                        results = compare_two_groups(sliced_df, plan["col_x"], plan["col_y"])
                    elif plan["test_type"] == "categorical_association":
                        results = test_categorical_association(sliced_df, plan["col_x"], plan["col_y"])
                    elif plan["test_type"] == "correlation":
                        results = test_correlation(sliced_df, plan["col_x"], plan["col_y"])
                    else:
                        results = {"summary_stats": sliced_df.describe().to_dict()}

                    fig = build_chart(
                        sliced_df,
                        chart_type=plan.get("chart_type", "bar"),
                        col_x=plan["col_x"],
                        col_y=plan.get("col_y"),
                        col_z=plan.get("col_z"),
                    )
                    show_chart(fig)

                    if "error" in results:
                        st.error(results["error"])
                    else:
                        st.json(results)
                        st.subheader("3. Executive Summary")
                        summary = generate_executive_summary(question, results)
                        st.success(summary)

            except Exception as e:
                st.error(f"Analysis failed: {e}")
