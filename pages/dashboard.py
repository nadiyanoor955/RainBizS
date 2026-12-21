"""Home dashboard: KPIs, filters and the main weather/sales picture for the existing shop."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.helpers import RAIN_CATEGORY_ORDER, fmt_money, fmt_num, fmt_pct

ctx = ui.get_ctx()
ui.header("RainBiz Home Dashboard", "Weather-aware demand, stock and brand-launch intelligence for umbrella businesses")

if ctx is None:
    st.info("Welcome to RainBiz. There is no dataset yet - generate the multimodal synthetic dataset to explore every feature.")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.page_link("pages/dataset_studio.py", label="Open Dataset Studio and generate the dataset", icon=":material/database:")
    with c2:
        st.code("python scripts/build_all.py", language="bash")
    st.markdown("**Getting started:** 1) generate the dataset, 2) train the forecasting models (Research & Model Evaluation), 3) explore Operation 1 and Operation 2.")
    st.stop()

ui.synthetic_notice(ctx)
cur = ctx.currency
shop = ctx.shop_products()
sales = ctx.sales.merge(ctx.weather[["date", "rainfall_mm", "rainfall_category", "temperature_max"]], on="date", how="left")
sales["date"] = pd.to_datetime(sales["date"])

# ---------------------------------------------------------------- filters
with st.expander("Filters", expanded=True):
    f1, f2, f3 = st.columns([2, 3, 2])
    dmin, dmax = sales["date"].min().date(), sales["date"].max().date()
    rng = f1.date_input("Date range", (dmax - pd.Timedelta(days=89), dmax), min_value=dmin, max_value=dmax)
    names = dict(zip(shop["product_id"], shop["product_name"]))
    chosen = f2.multiselect("Products", list(names), default=list(names), format_func=lambda p: f"{p} - {names[p]}")
    cats = f3.multiselect("Rainfall category", RAIN_CATEGORY_ORDER, default=RAIN_CATEGORY_ORDER)
if not isinstance(rng, tuple) or len(rng) != 2:
    st.info("Select both a start and an end date.")
    st.stop()
mask = (sales["date"].dt.date >= rng[0]) & (sales["date"].dt.date <= rng[1]) & sales["product_id"].isin(chosen) & sales["rainfall_category"].isin(cats)
d = sales[mask]
if d.empty:
    st.warning("No data for the selected filters.")
    st.stop()

# ---------------------------------------------------------------- KPIs
n_days = d["date"].nunique()
rev, units = d["revenue"].sum(), d["units_sold"].sum()
stockout = 100 * d["stockout_indicator"].mean()
rainy = d[d["rainfall_mm"] >= 1]
dry = d[d["rainfall_mm"] < 1]
uplift = (rainy["units_sold"].mean() / dry["units_sold"].mean() - 1) * 100 if len(rainy) and len(dry) and dry["units_sold"].mean() else float("nan")
top = d.groupby("product_id")["units_sold"].sum().idxmax()
ui.kpi_row([("Revenue", fmt_money(rev, cur), f"{n_days} days"), ("Units sold", fmt_num(units), f"{fmt_num(units / n_days, 0)} per day (all selected products)"),
            ("Avg price", fmt_money(rev / units if units else float("nan"), cur, 2), "revenue / units"),
            ("Stock-out rate", fmt_pct(stockout), "product-days with lost sales", "bad" if stockout > 10 else "warn" if stockout > 4 else "good"),
            ("Rainy-day uplift", fmt_pct(uplift, 0) if uplift == uplift else "-", "units on rain >= 1mm vs dry days"), ("Best seller", names[top], f"{fmt_num(d[d.product_id == top]['units_sold'].sum())} units")])

# ---------------------------------------------------------------- charts
daily = d.groupby("date").agg(units=("units_sold", "sum"), revenue=("revenue", "sum"), rain=("rainfall_mm", "first")).reset_index()
fig = go.Figure()
fig.add_bar(x=daily["date"], y=daily["rain"], name="Rainfall (mm)", marker_color="rgba(108,180,238,0.45)", yaxis="y2")
fig.add_scatter(x=daily["date"], y=daily["units"], name="Units sold", mode="lines", line=dict(color=charts.BLUE, width=2.5))
fig.update_layout(yaxis=dict(title="Units"), yaxis2=dict(title="Rain (mm)", overlaying="y", side="right", showgrid=False, rangemode="tozero"))
st.plotly_chart(charts.style(fig, "Daily units sold vs rainfall", 380), width="stretch")

c1, c2 = st.columns(2)
bp = d.groupby("product_id").agg(units=("units_sold", "sum"), revenue=("revenue", "sum")).reset_index()
bp["product"] = bp["product_id"].map(names)
c1.plotly_chart(charts.bars(bp.sort_values("revenue"), "product", "revenue", f"Revenue by product ({cur})", horizontal=True, height=380), width="stretch")
bc = d.groupby("rainfall_category")["units_sold"].mean().reindex(RAIN_CATEGORY_ORDER).dropna().reset_index()
c2.plotly_chart(charts.bars(bc, "rainfall_category", "units_sold", "Average units per product-day by rainfall", height=380, fmt=",.1f"), width="stretch")

c3, c4 = st.columns(2)
m = d.assign(month=d["date"].dt.to_period("M").dt.to_timestamp()).groupby("month")["revenue"].sum().reset_index()
c3.plotly_chart(charts.bars(m, "month", "revenue", f"Monthly revenue ({cur})", height=320, text=False), width="stretch")
wk = d.assign(dow=d["date"].dt.day_name()).groupby("dow")["units_sold"].mean().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).reset_index()
c4.plotly_chart(charts.bars(wk, "dow", "units_sold", "Average units by weekday (per product-day)", height=320, fmt=",.1f"), width="stretch")

# ---------------------------------------------------------------- outlook
st.subheader("Next 7 days at a glance")
if not ctx.engine.ready:
    st.info("Train the forecasting models (Research & Model Evaluation) to see the 7-day outlook here.")
else:
    rows = []
    for pid in shop["product_id"]:
        f = ctx.forecast(pid, 7).frame
        rows.append({"Product": names[pid], "Expected units (7d)": round(f["prediction"].sum()), "Expected rain (mm, 7d)": round(f["expected_rain_mm"].sum(), 1)})
    out = pd.DataFrame(rows)
    a, b = st.columns([3, 2])
    with a:
        ui.show_df(out)
    with b:
        st.metric("All products, next 7 days", f"{out['Expected units (7d)'].sum():,.0f} units")
        st.caption("Weather assumption: seasonal climatology (see Demand Forecasting for live Open-Meteo forecasts).")

st.subheader("Where to next")
a, b, c = st.columns(3)
a.page_link("pages/demand_forecasting.py", label="Forecast demand (7/14/30 days)", icon=":material/query_stats:")
b.page_link("pages/inventory.py", label="Purchase recommendations", icon=":material/inventory_2:")
c.page_link("pages/brand_launch.py", label="Assess a new umbrella brand", icon=":material/rocket_launch:")
