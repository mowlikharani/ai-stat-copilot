# 📊 AI Stat-Copilot: Hallucination-Free Automated Hypothesis Testing & Visual Analytics Engine

An end-to-end statistical analytics web application that translates natural-language business questions into **read-only DuckDB SQL queries**, runs **deterministic SciPy hypothesis tests** with automated assumption checking on **363,000+ session records**, and pairs interactive **Plotly** visualizations with grounded **LLM executive summaries**.

---

## 🎯 Why This Architecture? (Preventing LLM Math Hallucinations)
Standard LLM data-analysis wrappers allow language models to compute statistics directly or blindly run Student's *t*-tests without verifying distributional assumptions. **AI Stat-Copilot separates language understanding from mathematical execution:**
1. **Natural Language → Read-Only SQL:** Groq LLM translates user intent into sanitized, read-only `DuckDB` SQL queries (preventing SQL injection or data mutation).
2. **Deterministic Assumption Engine (`SciPy`):** Automatically runs normality and variance diagnostics before selecting the statistically valid test and computing effect sizes.
3. **Grounded Executive Summaries:** The LLM receives *only* the verified `SciPy` test statistics, *p*-values, confidence intervals, and effect sizes to generate plain-English takeaways—eliminating arithmetic hallucinations.

---

## 🏗️ System Architecture

```text
User Question (Natural Language)
       │
       ▼
┌─────────────────────┐      Read-Only SQL      ┌──────────────────────────┐
│   Groq LLM Engine   │ ──────────────────────► │  DuckDB (363k+ Records)  │
└─────────────────────┘                         └────────────┬─────────────┘
                                                             │ Extracted Slices
                                                             ▼
┌─────────────────────┐   Verified Metrics      ┌──────────────────────────┐
│  LLM Executive      │ ◄────────────────────── │  SciPy Assumption &      │
│  Summary Generator  │                         │  Hypothesis Pipeline     │
└─────────────────────┘                         └────────────┬─────────────┘
                                                             │
                                                             ▼
                                                ┌──────────────────────────┐
                                                │  Streamlit + Plotly UI   │
                                                │  (19+ Interactive Charts)│
                                                └──────────────────────────┘
```

---

## 🔬 Automated Statistical Decision Pipeline
* **Continuous Group Comparisons:**
  * Checks normality (`Shapiro-Wilk`) and homoscedasticity (`Levene's Test`).
  * Dynamically routes to **Student's *t*-test**, **Welch's *t*-test**, or **Mann-Whitney *U* test**.
  * Outputs **Cohen's *d*** or **rank-biserial correlation** alongside *p*-values so practical significance is clear.
* **Categorical Independence:** Runs **Pearson's Chi-Square** / **Fisher's Exact Test** with **Cramér's *V***.
* **Bivariate Correlation:** Routes between **Pearson's *r*** and **Spearman's *ρ*** based on distributional checks.

---

## 📈 Key Features
* **High-Speed Analytical Backend:** Powered by in-process `DuckDB` over 363,000+ session rows for sub-second aggregations.
* **5-Category Visual Discovery Gallery:** 19+ interactive `Plotly` chart templates (distributions, comparisons, correlations, time trends, and cohort breakdowns).
* **Self-Service Interface:** Built in `Streamlit` for non-technical stakeholders to run valid A/B and exploratory analyses without writing SQL or Python.

---

## 🛠️ Tech Stack
* **Statistical Computing:** Python, `SciPy`, `NumPy`, `Pandas`, `Statsmodels`
* **Query Engine:** `DuckDB` (Read-Only Execution)
* **AI / NLP Layer:** `Groq LLM API`
* **Frontend & Visualization:** `Streamlit`, `Plotly`

---

## 🚀 Quickstart
```bash
git clone https://github.com
cd ai-stat-copilot
pip install -r requirements.txt
export GROQ_API_KEY="your_api_key_here"
streamlit run app.py
```

## 📌 Future Enhancements
* Incorporating Central Limit Theorem (CLT) and skewness/kurtosis heuristics alongside `Shapiro-Wilk` for ultra-large sample sizes ($N > 5,000$).
* Adding Benjamini-Hochberg FDR correction for multi-metric A/B testing experiments.
