"""Operation 1 - Supplier price analysis (descriptive; no price forecasting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.business import supplier_engine as se
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.helpers import fmt_money

ctx = ui.require_ctx()
ui.header("Supplier Price Analysis", "Is today's wholesale price favourable compared with history? Which supplier offers the best overall deal?")
ui.synthetic_notice(ctx)
cur = ctx.currency
sp = ctx.settings["supplier"]
shop = ctx.shop_products()
names = dict(zip(shop["product_id"], shop["product_name"]))
ui.note("This page compares current quotes with historical quotes. It does not forecast future wholesale prices.")

tabs = st.tabs(["Product analysis", "All products", "Method"])
with tabs[0]:
    pid = st.selectbox("Product", list(names), format_func=lambda p: f"{p} - {names[p]}")
    v = ctx.supplier_view(pid)
    pos, sc = v["position"], v["scorecard"]
    if not pos.get("available"):
        st.warning(pos.get("explanation", "No supplier data for this product."))
        st.stop()
    tone = {"Favourable": "good", "Typical": "warn", "Unfavourable": "bad"}.get(pos["label"], "")
    ui.kpi_row([("Price position", pos["label"], f"{pos['percentile']:.0f}th percentile of history", tone), ("Best current quote", fmt_money(pos["current_best_price"], cur, 2), pos["best_supplier"]),
                ("Historical average", fmt_money(pos["historical_avg"], cur, 2), f"{pos['vs_average_pct']:+.1f}% vs average"),
                ("Historical range", f"{pos['historical_min']:.2f} - {pos['historical_max']:.2f}", f"{pos['n_quotes']} quotes"),
                ("Recent trend", f"{pos['recent_trend_pct_per_30d']:+.1f}% / 30d", "descriptive only")])
    st.info(pos["explanation"])
    pr = ctx.supplier_prices[ctx.supplier_prices["product_id"] == pid].copy()
    pr["date"] = pd.to_datetime(pr["date"])
    allp = pr["wholesale_price"].to_numpy()
    fig = go.Figure()
    fig.add_hrect(y0=allp.min(), y1=np.percentile(allp, sp["favourable_percentile"]), fillcolor="rgba(46,158,91,0.10)", line_width=0, annotation_text="favourable zone", annotation_position="top left")
    fig.add_hrect(y0=np.percentile(allp, sp["unfavourable_percentile"]), y1=allp.max(), fillcolor="rgba(214,69,69,0.08)", line_width=0, annotation_text="unfavourable zone", annotation_position="bottom left")
    for i, (sid, g) in enumerate(pr.groupby("supplier_name")):
        fig.add_scatter(x=g["date"], y=g["wholesale_price"], mode="lines", name=sid, line=dict(width=2, color=charts.PALETTE[i % 8]))
    fig.add_hline(y=allp.mean(), line_dash="dot", line_color=charts.NAVY, annotation_text="average")
    fig.update_yaxes(title=f"Wholesale price ({cur})")
    st.plotly_chart(charts.style(fig, "Historical wholesale quotes by supplier", 400), width="stretch")
    a, b = st.columns([3, 2])
    with a:
        st.markdown("**Supplier scorecard** (price, reliability and lead time; higher score is better)")
        show = sc[["supplier_name", "current_price", "avg_price", "min_price", "max_price", "percentile_in_history", "vs_average_pct", "avg_reliability",
                   "latest_lead_time_days", "latest_moq", "score"]].round(2)
        ui.show_df(show)
    with b:
        st.plotly_chart(charts.bars(sc, "supplier_name", "score", "Overall supplier score", height=300, fmt=".0f"), width="stretch")
    st.caption(f"Score weights: price {sp['weight_price']:.0%}, reliability {sp['weight_reliability']:.0%}, lead time {sp['weight_lead_time']:.0%} (editable in Settings).")
    st.plotly_chart(charts.style(go.Figure(go.Histogram(x=allp, nbinsx=25, marker_color=charts.BLUE)).add_vline(x=pos["current_best_price"], line_color=charts.RED, line_width=3,
                                                                                                                annotation_text="best current quote"), "Distribution of historical quotes", 300), width="stretch")

with tabs[1]:
    ov = se.portfolio_overview(ctx.supplier_prices, ctx.products, sp["favourable_percentile"], sp["unfavourable_percentile"])
    counts = ov["assessment"].value_counts()
    ui.kpi_row([("Favourable now", str(counts.get("Favourable", 0)), "products", "good"), ("Typical", str(counts.get("Typical", 0)), "products", "warn"),
                ("Unfavourable now", str(counts.get("Unfavourable", 0)), "products", "bad")])
    ui.show_df(ov.round(2))
    ui.download_df(ov.round(3), "supplier_price_overview.csv", key="dl_ov")

with tabs[2]:
    st.markdown(f"""
**Method.** For each product all historical weekly quotes (all suppliers) are pooled. The *best current quote* is the cheapest of each supplier's latest quote. Its **percentile rank** in the
pooled history decides the label: **Favourable** if at or below the {sp['favourable_percentile']}th percentile, **Unfavourable** at or above the {sp['unfavourable_percentile']}th, otherwise **Typical**.
The supplier **score** blends normalised current price, historical reliability and lead time. Minimum order quantities are shown because they affect real buying decisions.

**Not included (by design).** No future price forecast is produced; a favourable price today does not mean prices will rise later. Currency, shipping and quality differences are not modelled.
""")
