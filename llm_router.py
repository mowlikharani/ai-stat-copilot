import json
import os
import duckdb
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


def get_analysis_plan(df: pd.DataFrame, question: str) -> dict:
    """Asks Groq LLM to generate DuckDB SQL, select the statistical test, and pick the ideal chart."""
    schema_info = {
        col: {
            "dtype": str(df[col].dtype),
            "sample_values": df[col].dropna().unique()[:5].tolist(),
        }
        for col in df.columns
    }

    prompt = f"""
    You are an expert Statistical Data Scientist. A user uploaded a table named `data` with this schema:
    {json.dumps(schema_info, default=str)}

    User Question: "{question}"

    Return ONLY a valid JSON object with these exact keys:
    1. "sql_query": A valid DuckDB SQL SELECT query on table `data` to pull the exact columns/rows needed (no markdown, just plain SQL).
    2. "test_type": Must be one of ["two_group_numeric", "categorical_association", "correlation", "descriptive_only"].
    3. "chart_type": Must be the single best chart from ["bar", "grouped_bar", "waterfall", "radar", "line", "area", "pie", "stacked_bar", "treemap", "sunburst", "funnel", "scatter", "bubble", "heatmap", "sankey", "histogram", "box", "violin", "map"].
    4. "col_x": Primary x-axis, category, or grouping column from the SQL output.
    5. "col_y": Primary y-axis, numeric metric, or second category column from the SQL output.
    6. "col_z": Optional 3rd column from SQL output (for bubble size, grouped/stacked color, or treemap sub-level), or null.
    7. "reasoning": One short sentence explaining why this statistical test and chart fit the question.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    first_choice = next(iter(response.choices))
    return json.loads(first_choice.message.content)


def run_duckdb_query(df: pd.DataFrame, sql_query: str) -> pd.DataFrame:
    """Safely executes a read-only SQL query against the uploaded DataFrame."""
    if not sql_query.strip().lower().startswith("select"):
        raise ValueError("Only SELECT queries are permitted.")
    con = duckdb.connect(database=":memory:")
    con.register("data", df)
    return con.execute(sql_query).df()


def generate_executive_summary(question: str, test_results: dict) -> str:
    """Translates statistical test outputs into clear business takeaways."""
    prompt = f"""
    User Question: "{question}"
    Statistical Test Results: {json.dumps(test_results)}

    STRICT RULE: Rely ONLY on the exact numbers provided in Statistical Test Results. NEVER invent p-values, ANOVA results, or effect sizes if they are not present in the JSON.

    If "summary_stats" is present (descriptive analysis only):
    - Bullet 1: Direct answer to the user's question based on the descriptive metrics.
    - Bullet 2: Highlight the top-performing segment/value and key spread (mean/median/range).
    - Bullet 3: Note that row-level data is needed to test statistical significance.

    If a hypothesis test ("p_value") is present:
    - Bullet 1: Direct answer (Yes/No) based on statistical significance (alpha = 0.05).
    - Bullet 2: Plain-English interpretation of the exact test used, p-value, and effect size from the JSON.
    - Bullet 3: One actionable business recommendation or caveat.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    first_choice = next(iter(response.choices))
    return first_choice.message.content
