"""Reusable Plotly chart builders for the SOC dashboard UI."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# SOC dark palette: one primary teal/blue accent; semantic colors strictly for severity/status
ACCENT_TEAL = "#00B8D9"
ACCENT_BLUE = "#38BDF8"
ACCENT_SLATE = "#64748B"

STATUS_GREEN = "#22C55E"
SEV_CRITICAL = "#EF4444"
SEV_HIGH = "#F97316"
SEV_MEDIUM = "#EAB308"
SEV_LOW = "#38BDF8"

SURFACE_BG = "#111A2E"
GRID_COLOR = "#22304A"
TEXT_COLOR = "#E6EDF7"
MUTED_TEXT = "#94A3B8"

SEVERITY_COLORS = {
    "CRITICAL": SEV_CRITICAL,
    "HIGH": SEV_HIGH,
    "MEDIUM": SEV_MEDIUM,
    "LOW": SEV_LOW,
}
SEVERITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]


def _apply_soc_layout(fig: go.Figure, title: str, height: int = 300) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT_COLOR), x=0.01, xanchor="left"),
        height=height,
        margin=dict(l=14, r=14, t=42, b=20),
        paper_bgcolor=SURFACE_BG,
        plot_bgcolor=SURFACE_BG,
        font=dict(color=TEXT_COLOR, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(color=MUTED_TEXT, size=11),
        ),
        hoverlabel=dict(bgcolor="#0B1220", bordercolor=GRID_COLOR, font=dict(color=TEXT_COLOR)),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT))
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT))
    return fig


def donut_normal_vs_attack(normals: int, threats: int) -> go.Figure:
    """Donut chart showing Normal vs Attack flow counts."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Normal", "Attack"],
                values=[normals, threats],
                hole=0.62,
                marker=dict(colors=[STATUS_GREEN, SEV_CRITICAL], line=dict(color=SURFACE_BG, width=2)),
                textinfo="percent",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate="<b>%{label}</b><br>Flows: %{value:,}<br>Share: %{percent}<extra></extra>",
                sort=False,
            )
        ]
    )
    total = normals + threats
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:10px;color:{MUTED_TEXT}'>flows</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color=TEXT_COLOR),
    )
    return _apply_soc_layout(fig, "Traffic split (normal vs. attack)", height=300)


def bar_attack_categories(alerts_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of flagged alerts by predicted attack category."""
    col = "predicted_category" if "predicted_category" in alerts_df.columns else "actual_category"
    counts = alerts_df[col].value_counts().sort_values(ascending=True)
    max_val = int(counts.max()) if len(counts) else 1

    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index.astype(str),
            orientation="h",
            marker=dict(color=ACCENT_TEAL, line=dict(width=0)),
            text=counts.values,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_COLOR, size=11),
            hovertemplate="<b>%{y}</b><br>Alerts: %{x:,}<extra></extra>",
        )
    )
    fig = _apply_soc_layout(fig, "Alerts by attack category", height=300)
    fig.update_layout(showlegend=False, margin=dict(l=14, r=42, t=42, b=34))
    fig.update_xaxes(range=[0, max_val * 1.24], title_text="Alert count", title_font=dict(size=11, color=MUTED_TEXT))
    return fig


def bar_severity_distribution(alerts_df: pd.DataFrame) -> go.Figure:
    """Bar chart of flagged alerts grouped by severity with semantic colors."""
    raw_counts = alerts_df["severity"].value_counts()
    labels = [s for s in SEVERITY_ORDER if raw_counts.get(s, 0) > 0]
    values = [int(raw_counts[s]) for s in labels]
    colors = [SEVERITY_COLORS[s] for s in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors, line=dict(width=0)),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=11),
            hovertemplate="<b>%{x}</b><br>Alerts: %{y:,}<extra></extra>",
        )
    )
    fig = _apply_soc_layout(fig, "Severity distribution", height=300)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Alert count", title_font=dict(size=11, color=MUTED_TEXT))
    return fig


def bar_top_services_protocols(alerts_df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Horizontal bar chart of the most frequently targeted service / protocol pairs."""
    pairs = alerts_df["service"].astype(str) + " (" + alerts_df["protocol_type"].astype(str).str.upper() + ")"
    counts = pairs.value_counts().head(top_n).sort_values(ascending=True)
    max_val = int(counts.max()) if len(counts) else 1

    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker=dict(color=ACCENT_BLUE, line=dict(width=0)),
            text=counts.values,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_COLOR, size=11),
            hovertemplate="<b>%{y}</b><br>Alerts: %{x:,}<extra></extra>",
        )
    )
    fig = _apply_soc_layout(fig, f"Top {len(counts)} targeted services & protocols", height=300)
    fig.update_layout(showlegend=False, margin=dict(l=14, r=42, t=42, b=34))
    fig.update_xaxes(range=[0, max_val * 1.24], title_text="Alert count", title_font=dict(size=11, color=MUTED_TEXT))
    return fig


def bar_model_comparison(res_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall and F1 across models."""
    metrics = [
        ("accuracy", "Accuracy", ACCENT_TEAL),
        ("precision", "Precision", STATUS_GREEN),
        ("recall", "Recall", SEV_HIGH),
        ("f1", "F1-score", ACCENT_SLATE),
    ]
    fig = go.Figure()
    for col, label, color in metrics:
        if col not in res_df.columns:
            continue
        vals = res_df[col] * 100.0
        fig.add_trace(
            go.Bar(
                name=label,
                x=res_df["model"],
                y=vals,
                marker=dict(color=color),
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_COLOR),
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.2f}}%<extra></extra>",
            )
        )
    fig = _apply_soc_layout(fig, "Model comparison (KDDTest+, 0.50)", height=380)
    fig.update_layout(
        barmode="group",
        margin=dict(l=14, r=14, t=44, b=78),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
    )
    fig.update_yaxes(range=[0, 114], title_text="Score (%)", title_font=dict(size=11, color=MUTED_TEXT))
    return fig


def heatmap_confusion_matrix(best_info: dict) -> go.Figure:
    """Annotated Plotly confusion matrix heatmap for the winning model."""
    m = best_info["test_metrics"]
    tn, fp, fn, tp = int(m["tn"]), int(m["fp"]), int(m["fn"]), int(m["tp"])
    z = np.array([[tn, fp], [fn, tp]])
    text = [[f"TN<br><b>{tn:,}</b>", f"FP<br><b>{fp:,}</b>"], [f"FN<br><b>{fn:,}</b>", f"TP<br><b>{tp:,}</b>"]]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted normal", "Predicted attack"],
            y=["Actual normal", "Actual attack"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#FFFFFF"),
            colorscale=[[0.0, "#152238"], [0.5, "#0B5D7A"], [1.0, ACCENT_TEAL]],
            showscale=True,
            hovertemplate="<b>%{y} → %{x}</b><br>Flows: %{z:,}<extra></extra>",
        )
    )
    fig = _apply_soc_layout(
        fig,
        f"Confusion matrix — {best_info['best_model_name']} (0.50)",
        height=380,
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(margin=dict(l=20, r=20, t=42, b=30))
    return fig
