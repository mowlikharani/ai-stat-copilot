# 📊 AI Stat-Copilot: Automated Hypothesis Testing & Visual Analytics Engine

An interactive statistical data science web app that converts plain-English business questions into read-only **DuckDB SQL** queries, runs assumption-checked **SciPy hypothesis tests**, and generates **19+ interactive Plotly visualizations** across 5 analytical categories.

## 🚀 Key Features
* **Neuro-Symbolic Statistical Guardrails (`stats_engine.py`):** Validates **Shapiro-Wilk normality** and **Levene's homogeneity of variance** before dynamically routing between Student's t-test, Welch's t-test, Mann-Whitney U, Chi-Square, and Pearson/Spearman correlations—complete with practical **effect sizes** (*Cohen's d*, *Rank-Biserial r*, *Cramér's V*).
* **In-Memory SQL Analytics (`llm_router.py`):** Uses **Groq (`openai/gpt-oss-120b`)** and **DuckDB** to query large CSV datasets (tested on 363,000+ session records) safely via read-only `SELECT` queries.
* **5-Category Visual Discovery Gallery (`chart_engine.py`):** Automatically profiles uploaded datasets into 19 Plotly chart types (Violin + Box, ECDF survival curves, Spearman heatmaps, Treemaps, Sunbursts, Waterfalls, Radar, Sankey flows, and Choropleth maps).

## 🛠️ Tech Stack
Python • DuckDB • SciPy • Statsmodels • Streamlit • Plotly • Groq LLM API
