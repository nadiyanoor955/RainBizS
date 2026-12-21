"""Plotly helpers with one consistent navy / rain-blue theme."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

NAVY = "#0b1f3a"
BLUE = "#1f6feb"
SKY = "#6cb4ee"
TEAL = "#1aa6a6"
GREEN = "#2e9e5b"
AMBER = "#e0a100"
RED = "#d64545"
GREY = "#8a99ad"
PALETTE = [BLUE, TEAL, AMBER, "#7b61ff", GREEN, "#e0679a", SKY, GREY]
RATING_COLOURS = {"Strong": GREEN, "Moderate": AMBER, "Weak": RED, "Favourable": GREEN, "Typical": AMBER, "Unfavourable": RED,
                  "Low": GREEN, "Medium": AMBER, "High": RED}
OUTCOME_COLOURS = {"Launch Recommended": GREEN, "Launch with Caution": AMBER, "Not Recommended Under Current Assumptions": RED, "Insufficient Evidence": GREY}


def style(fig: go.Figure, title: str | None = None, height: int = 380, legend_below: bool = True) -> go.Figure:
    """Apply the RainBiz look to any figure."""
    fig.update_layout(
        template="plotly_white", height=height, colorway=PALETTE, font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=NAVY),
        title=dict(text=title, font=dict(size=16, color=NAVY), x=0.0) if title else None, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", y=-0.2, x=0) if legend_below else dict())
    fig.update_xaxes(showgrid=False, linecolor="#c9d4e3")
    fig.update_yaxes(gridcolor="#e3eaf4", zeroline=False)
    return fig


def line(df: pd.DataFrame, x: str, ys: list[str], title: str | None = None, ytitle: str = "", height: int = 360, names: dict[str, str] | None = None) -> go.Figure:
    fig = go.Figure()
    for i, y in enumerate(ys):
        fig.add_scatter(x=df[x], y=df[y], mode="lines", name=(names or {}).get(y, y), line=dict(color=PALETTE[i % len(PALETTE)], width=2))
    fig.update_yaxes(title=ytitle)
    return style(fig, title, height)


def forecast_chart(history: pd.DataFrame, fc: pd.DataFrame, title: str = "Demand forecast", rain: bool = True, history_days: int = 60) -> go.Figure:
    """History + forecast with prediction interval (+ expected rainfall bars on a secondary axis)."""
    h = history.tail(history_days)
    fig = go.Figure()
    if rain and "expected_rain_mm" in fc:
        fig.add_bar(x=fc["date"], y=fc["expected_rain_mm"], name="Expected rain (mm)", marker_color="rgba(108,180,238,0.35)", yaxis="y2")
    fig.add_scatter(x=h["date"], y=h["units_sold"], mode="lines", name="Actual units sold", line=dict(color=GREY, width=2))
    fig.add_scatter(x=pd.concat([fc["date"], fc["date"][::-1]]), y=pd.concat([fc["upper"], fc["lower"][::-1]]), fill="toself", fillcolor="rgba(31,111,235,0.15)",
                    line=dict(width=0), name="Prediction interval", hoverinfo="skip")
    fig.add_scatter(x=fc["date"], y=fc["prediction"], mode="lines+markers", name="Forecast", line=dict(color=BLUE, width=3), marker=dict(size=6))
    fig.update_layout(yaxis=dict(title="Units per day"), yaxis2=dict(title="Rain (mm)", overlaying="y", side="right", showgrid=False, range=[0, max(5.0, float(fc["expected_rain_mm"].max()) * 1.3) if "expected_rain_mm" in fc else 5]))
    return style(fig, title, 400)


def bars(df: pd.DataFrame, x: str, y: str, title: str | None = None, color: str | None = None, colour_map: dict[str, str] | None = None, horizontal: bool = False,
         height: int = 340, text: bool = True, fmt: str = ",.0f") -> go.Figure:
    fig = go.Figure()
    if color:
        for i, (k, g) in enumerate(df.groupby(color, sort=False)):
            fig.add_bar(x=g[y] if horizontal else g[x], y=g[x] if horizontal else g[y], name=str(k), orientation="h" if horizontal else "v",
                        marker_color=(colour_map or {}).get(k, PALETTE[i % len(PALETTE)]))
    else:
        fig.add_bar(x=df[y] if horizontal else df[x], y=df[x] if horizontal else df[y], orientation="h" if horizontal else "v", marker_color=BLUE,
                    text=df[y] if text else None, texttemplate=f"%{{text:{fmt}}}" if text else None, textposition="outside")
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return style(fig, title, height)


def scenario_bars(scenarios: dict[str, dict[str, Any]], metric: str, title: str, fmt: str = ",.0f") -> go.Figure:
    names = list(scenarios)
    vals = [float(scenarios[n][metric] or 0) for n in names]
    cols = {"conservative": AMBER, "base": BLUE, "optimistic": GREEN}
    fig = go.Figure(go.Bar(x=[n.title() for n in names], y=vals, marker_color=[cols.get(n, BLUE) for n in names], text=vals, texttemplate=f"%{{text:{fmt}}}", textposition="outside"))
    return style(fig, title, 320, legend_below=False)


def cumulative_profit(monthly: dict[str, Any], title: str = "Cumulative net profit by scenario") -> go.Figure:
    cols = {"conservative": AMBER, "base": BLUE, "optimistic": GREEN}
    fig = go.Figure()
    for k, rows in monthly.items():
        df = pd.DataFrame(rows)
        fig.add_scatter(x=df["month"], y=df["cumulative_net_profit"], mode="lines+markers", name=k.title(), line=dict(color=cols.get(k, BLUE), width=3))
    fig.add_hline(y=0, line_dash="dot", line_color=GREY)
    fig.update_xaxes(title="Month after launch")
    fig.update_yaxes(title="Cumulative net profit")
    return style(fig, title, 360)


def gauge(value: float, title: str, lo: float, hi: float, height: int = 240) -> go.Figure:
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, title=dict(text=title, font=dict(size=14)),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=NAVY), steps=[dict(range=[0, lo], color="#f6d5d5"), dict(range=[lo, hi], color="#fbeec3"),
                                                                                                      dict(range=[hi, 100], color="#d3efdd")])))
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def heatmap(df: pd.DataFrame, title: str | None = None, height: int = 460, zmin: float | None = None, zmax: float | None = None, fmt: str = ".2f") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=df.to_numpy(), x=list(df.columns), y=list(df.index), colorscale=[[0, "#f5f8fc"], [0.5, SKY], [1, NAVY]], zmin=zmin, zmax=zmax,
                               texttemplate=f"%{{z:{fmt}}}", textfont=dict(size=9)))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height, legend_below=False)


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None, title: str | None = None, trend: bool = False, height: int = 360, hover: list[str] | None = None) -> go.Figure:
    fig = go.Figure()
    groups = df.groupby(color) if color else [(None, df)]
    for i, (k, g) in enumerate(groups):
        fig.add_scatter(x=g[x], y=g[y], mode="markers", name=str(k) if k is not None else y, marker=dict(size=8, color=PALETTE[i % len(PALETTE)], opacity=0.75),
                        text=g[hover[0]] if hover else None)
    if trend and len(df) > 2:
        m, b = np.polyfit(df[x].astype(float), df[y].astype(float), 1)
        xs = np.linspace(df[x].min(), df[x].max(), 20)
        fig.add_scatter(x=xs, y=m * xs + b, mode="lines", name="Linear trend", line=dict(color=NAVY, dash="dash"))
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    return style(fig, title, height)


def pie(df: pd.DataFrame, names: str, values: str, title: str | None = None, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Pie(labels=df[names], values=df[values], hole=0.5, marker=dict(colors=PALETTE)))
    return style(fig, title, height)
