import numpy as np
import pandas as pd
from scipy import stats


def compare_two_groups(df: pd.DataFrame, group_col: str, value_col: str, alpha: float = 0.05) -> dict:
    """
    Compares a numeric variable across 2 categories.
    Automatically checks normality & variance to pick Student's t-test, Welch's t-test, or Mann-Whitney U.
    """
    clean_df = df[[group_col, value_col]].dropna()
    groups = clean_df[group_col].unique()

    if len(groups) != 2:
        return {"error": f"Expected exactly 2 groups in '{group_col}', found {len(groups)}."}

    grp1, grp2 = tuple(groups)
    g1 = clean_df[clean_df[group_col] == grp1][value_col].values
    g2 = clean_df[clean_df[group_col] == grp2][value_col].values

    if len(g1) < 3 or len(g2) < 3:
        return {"error": "Each group needs at least 3 observations for statistical testing."}

    # 1. Check Normality (Shapiro-Wilk, capped at 5000 samples for SciPy stability)
    _, p_norm1 = stats.shapiro(g1[:5000])
    _, p_norm2 = stats.shapiro(g2[:5000])
    is_normal = (p_norm1 > alpha) and (p_norm2 > alpha)

    # 2. Check Homogeneity of Variance (Levene's test)
    _, p_var = stats.levene(g1, g2)
    equal_var = p_var > alpha

    # 3. Select & Execute Appropriate Test
    if is_normal:
        stat, p_val = stats.ttest_ind(g1, g2, equal_var=equal_var)
        test_name = "Student's Independent t-test" if equal_var else "Welch's t-test"

        pooled_sd = np.sqrt(
            ((len(g1) - 1) * np.var(g1, ddof=1) + (len(g2) - 1) * np.var(g2, ddof=1))
            / (len(g1) + len(g2) - 2)
        )
        effect_size = abs(np.mean(g1) - np.mean(g2)) / pooled_sd if pooled_sd > 0 else 0
        effect_label = "Cohen's d"
    else:
        stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        test_name = "Mann-Whitney U Test (Non-Parametric)"

        effect_size = abs(1 - (2 * stat) / (len(g1) * len(g2)))
        effect_label = "Rank-Biserial r"

    return {
        "test_used": test_name,
        "groups": {
            str(grp1): {
                "n": int(len(g1)),
                "mean": round(float(np.mean(g1)), 3),
                "median": round(float(np.median(g1)), 3),
            },
            str(grp2): {
                "n": int(len(g2)),
                "mean": round(float(np.mean(g2)), 3),
                "median": round(float(np.median(g2)), 3),
            },
        },
        "assumptions": {
            "normality_passed": bool(is_normal),
            "equal_variance_passed": bool(equal_var),
        },
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 5),
        "significant": bool(p_val < alpha),
        "effect_size": {effect_label: round(float(effect_size), 3)},
    }


def test_categorical_association(df: pd.DataFrame, col1: str, col2: str, alpha: float = 0.05) -> dict:
    """Runs Chi-Square Test of Independence + Cramér's V effect size."""
    contingency = pd.crosstab(df[col1], df[col2])
    chi2, p_val, dof, _ = stats.chi2_contingency(contingency)

    n = contingency.sum().sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if (n * min_dim) > 0 else 0

    return {
        "test_used": "Chi-Square Test of Independence",
        "degrees_of_freedom": int(dof),
        "statistic": round(float(chi2), 4),
        "p_value": round(float(p_val), 5),
        "significant": bool(p_val < alpha),
        "effect_size": {"Cramér's V": round(float(cramers_v), 3)},
    }


def test_correlation(df: pd.DataFrame, col_x: str, col_y: str, alpha: float = 0.05) -> dict:
    """Checks normality and runs Pearson or Spearman correlation between two numeric variables."""
    clean_df = df[[col_x, col_y]].dropna()
    x = clean_df[col_x].values
    y = clean_df[col_y].values

    if len(x) < 3:
        return {"error": "Need at least 3 paired observations for correlation analysis."}

    _, p_norm_x = stats.shapiro(x[:5000])
    _, p_norm_y = stats.shapiro(y[:5000])
    is_normal = (p_norm_x > alpha) and (p_norm_y > alpha)

    if is_normal:
        stat, p_val = stats.pearsonr(x, y)
        test_name = "Pearson Linear Correlation (r)"
    else:
        stat, p_val = stats.spearmanr(x, y)
        test_name = "Spearman Rank Correlation (rho)"

    return {
        "test_used": test_name,
        "sample_size_n": int(len(x)),
        "assumptions": {"bivariate_normality_passed": bool(is_normal)},
        "correlation_coefficient": round(float(stat), 4),
        "p_value": round(float(p_val), 5),
        "significant": bool(p_val < alpha),
    }
