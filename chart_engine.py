import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_chart(df: pd.DataFrame, chart_type: str, col_x: str, col_y: str = None, col_z: str = None, title: str = ""):
    """Dynamically builds 19 interactive Plotly charts safely across all visual categories."""
    try:
        if df.empty or not col_x or col_x not in df.columns:
            return None

        plot_df = df.sample(min(len(df), 5000), random_state=42) if len(df) > 5000 else df

        needs_y = chart_type not in ["histogram", "heatmap", "ecdf"]
        if needs_y and (not col_y or col_y not in plot_df.columns):
            return None

        # 1. COMPARING CATEGORIES
        if chart_type == "bar":
            agg = plot_df.groupby(col_x, as_index=False)[col_y].mean().head(20)
            return px.bar(agg, x=col_x, y=col_y, color=col_x, title=title or f"Average {col_y} by {col_x}")

        elif chart_type == "grouped_bar":
            if col_z and col_z in plot_df.columns and col_z != col_x:
                agg = plot_df.groupby([col_x, col_z], as_index=False)[col_y].mean().head(40)
                return px.bar(agg, x=col_x, y=col_y, color=col_z, barmode="group", title=title or f"{col_y} by {col_x} & {col_z}")
            agg = plot_df.groupby(col_x, as_index=False)[col_y].mean().head(20)
            return px.bar(agg, x=col_x, y=col_y, title=title or f"{col_y} by {col_x}")

        elif chart_type == "waterfall":
            sub = plot_df.groupby(col_x, as_index=False)[col_y].sum().head(12)
            return go.Figure(go.Waterfall(
                x=sub[col_x].astype(str),
                y=sub[col_y],
                connector={"line": {"color": "rgb(63, 63, 63)"}},
            )).update_layout(title=title or f"Waterfall Breakdown: {col_y} across {col_x}")

        elif chart_type == "radar":
            sub = plot_df.groupby(col_x, as_index=False)[col_y].mean().head(8)
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=sub[col_y], theta=sub[col_x].astype(str), fill="toself", name=col_y))
            return fig.update_layout(title=title or f"Radar Profile: {col_y} across {col_x}")

        # 2. TRENDS OVER TIME
        elif chart_type == "line":
            trend = plot_df.groupby(col_x, as_index=False)[col_y].mean().sort_values(col_x)
            return px.line(trend, x=col_x, y=col_y, markers=True, title=title or f"{col_y} Trend over {col_x}")

        elif chart_type == "area":
            trend = plot_df.groupby(col_x, as_index=False)[col_y].sum().sort_values(col_x)
            return px.area(trend, x=col_x, y=col_y, title=title or f"Cumulative Area: {col_y} over {col_x}")

        # 3. PARTS OF A WHOLE & HIERARCHIES
        elif chart_type == "pie":
            counts = plot_df[col_x].value_counts().head(10).reset_index()
            counts.columns = [col_x, "count"]
            fig = px.pie(counts, names=col_x, values="count", hole=0.4, title=title or f"Proportion Share: {col_x}")
            fig.update_traces(textposition="inside", textinfo="percent+label")
            return fig

        elif chart_type == "stacked_bar":
            if col_z and col_z in plot_df.columns and col_z != col_x:
                agg = plot_df.groupby([col_x, col_z], as_index=False)[col_y].sum().head(40)
                return px.bar(agg, x=col_x, y=col_y, color=col_z, barmode="stack", title=title or f"Stacked Breakdown: {col_y} by {col_x}")
            agg = plot_df.groupby(col_x, as_index=False)[col_y].sum().head(20)
            return px.bar(agg, x=col_x, y=col_y, title=title or f"Total {col_y} by {col_x}")

        elif chart_type in ["treemap", "sunburst"]:
            path_cols = list(dict.fromkeys([c for c in [col_x, col_z] if c and c in plot_df.columns and c != col_y]))
            if not path_cols:
                return None
            sub = plot_df.dropna(subset=path_cols + [col_y]).copy()
            sub[col_y] = pd.to_numeric(sub[col_y], errors="coerce")
            sub = sub[sub[col_y] > 0]
            if sub.empty:
                return None
            for p in path_cols:
                sub[p] = sub[p].astype(str)
            agg = sub.groupby(path_cols, as_index=False)[col_y].sum().head(60)
            if chart_type == "treemap":
                return px.treemap(agg, path=path_cols, values=col_y, title=title or f"Treemap Hierarchy: {col_y}")
            return px.sunburst(agg, path=path_cols, values=col_y, title=title or f"Sunburst Hierarchy: {col_y}")

        elif chart_type == "funnel":
            agg = plot_df[col_x].value_counts().head(10).reset_index()
            agg.columns = [col_x, "count"]
            return px.funnel(agg, x="count", y=col_x, title=title or f"Stage / Category Funnel: {col_x}")

        # 4. RELATIONSHIPS & CORRELATIONS
        elif chart_type == "scatter":
            both_numeric = pd.api.types.is_numeric_dtype(plot_df[col_x]) and pd.api.types.is_numeric_dtype(plot_df[col_y])
            return px.scatter(
                plot_df, x=col_x, y=col_y, color=col_z if (col_z and col_z in plot_df.columns) else None,
                trendline="ols" if both_numeric else None, opacity=0.6,
                title=title or f"Scatter & Trendline: {col_y} vs {col_x}",
            )

        elif chart_type == "bubble":
            size_col = col_z if (col_z and col_z in plot_df.columns and pd.api.types.is_numeric_dtype(plot_df[col_z])) else col_y
            sub = plot_df[plot_df[size_col] >= 0].head(1000)
            return px.scatter(sub, x=col_x, y=col_y, size=size_col, color=size_col, opacity=0.65, title=title or f"Bubble Chart: {col_x} vs {col_y}")

        elif chart_type == "heatmap":
            num_df = df.select_dtypes(include="number")
            if len(num_df.columns) >= 2:
                return px.imshow(num_df.corr(method="spearman").round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=title or "Spearman Correlation Heatmap")
            return px.density_heatmap(plot_df, x=col_x, y=col_y, title=title or f"Density Heatmap: {col_x} vs {col_y}")

        elif chart_type == "sankey":
            sub = plot_df.dropna(subset=[col_x, col_y]).head(50)
            labels = list(pd.unique(sub[[col_x, col_y]].values.ravel("K")))
            label_map = {val: idx for idx, val in enumerate(labels)}
            sources = sub[col_x].map(label_map).tolist()
            targets = sub[col_y].map(label_map).tolist()
            values = [1 for _ in range(len(sub))]
            fig = go.Figure(go.Sankey(
                node={"label": [str(l) for l in labels], "pad": 15, "thickness": 20},
                link={"source": sources, "target": targets, "value": values},
            ))
            return fig.update_layout(title=title or f"Sankey Flow: {col_x} → {col_y}")

        # 5. DISTRIBUTIONS, SURVIVAL ECDF & GEOGRAPHIC MAPS
        elif chart_type == "histogram":
            return px.histogram(df, x=col_y or col_x, color=col_x if col_y else None, barmode="overlay", opacity=0.65, marginal="box", title=title or f"Histogram Distribution: {col_y or col_x}")

        elif chart_type == "box":
            return px.box(df, x=col_x, y=col_y, color=col_x, points="outliers", title=title or f"Box Plot: {col_y} by {col_x}")

        elif chart_type == "violin":
            return px.violin(df, x=col_x, y=col_y, color=col_x, box=True, points="outliers", title=title or f"Violin & Box Plot: {col_y} by {col_x}")

        elif chart_type == "ecdf":
            return px.ecdf(df, x=col_y or col_x, color=col_x if col_y else None, title=title or f"Cumulative Distribution (ECDF): {col_y or col_x}")

        elif chart_type == "map":
            return px.choropleth(plot_df.head(200), locations=col_x, locationmode="country names", color=col_y, title=title or f"Geographic Choropleth Map: {col_y}")

    except Exception:
        return None

    return None
