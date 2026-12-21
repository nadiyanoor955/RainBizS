"""Operation 1 - Existing business: portfolio performance, product drill-down and weather relationship."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.config import resolve
from src.utils.helpers import RAIN_CATEGORY_ORDER, fmt_money, fmt_num

ctx = ui.require_ctx()
ui.header("Existing Business", "How the shop's umbrellas sell, and how rain, price and promotions drive demand")
ui.synthetic_notice(ctx)
cur = ctx.currency
shop = ctx.shop_products()
names = dict(zip(shop["product_id"], shop["product_name"]))
sales = ctx.sales[ctx.sales["product_id"].isin(names)].copy()
sales["date"] = pd.to_datetime(sales["date"])
w = ctx.weather.copy()
w["date"] = pd.to_datetime(w["date"])
sw = sales.merge(w, on="date", how="left")

tabs = st.tabs(["Portfolio", "Product drill-down", "Weather & demand", "Catalogue"])

with tabs[0]:
    agg = sw.groupby("product_id").agg(units=("units_sold", "sum"), revenue=("revenue", "sum"), avg_price=("selling_price", "mean"),
                                       stockout_pct=("stockout_indicator", lambda s: 100 * s.mean()), promo_days=("promotion_active", "sum"),
                                       unmet=("units_demanded", "sum")).reset_index()
    agg["unmet"] = agg["unmet"] - agg["units"]
    last90 = sw[sw["date"] > sw["date"].max() - pd.Timedelta(days=90)].groupby("product_id")["units_sold"].sum()
    prev90 = sw[(sw["date"] <= sw["date"].max() - pd.Timedelta(days=90)) & (sw["date"] > sw["date"].max() - pd.Timedelta(days=180))].groupby("product_id")["units_sold"].sum()
    agg["trend_90d_pct"] = agg["product_id"].map((last90 / prev90 - 1) * 100)
    agg.insert(1, "product", agg["product_id"].map(names))
    ui.kpi_row([("Total revenue", fmt_money(agg["revenue"].sum(), cur), "all history"), ("Total units", fmt_num(agg["units"].sum()), ""),
                ("Unmet demand", fmt_num(agg["unmet"].sum()), "units lost to stock-outs", "warn"), ("Active products", str(len(agg)), "")])
    st.plotly_chart(charts.bars(agg.sort_values("units"), "product", "units", "Total units sold by product", horizontal=True, height=400), width="stretch")
    ui.show_df(agg.rename(columns={"avg_price": f"avg price ({cur})", "revenue": f"revenue ({cur})", "stockout_pct": "stock-out %", "unmet": "unmet demand (units)",
                                   "trend_90d_pct": "last-90d vs previous-90d %"}).round(2))
    ui.download_df(agg.round(3), "portfolio_performance.csv", key="dl_port")

with tabs[1]:
    pid = st.selectbox("Product", list(names), format_func=lambda p: f"{p} - {names[p]}")
    d = sw[sw["product_id"] == pid].sort_values("date")
    prod = shop[shop["product_id"] == pid].iloc[0]
    left, right = st.columns([1, 3])
    with left:
        im = ctx.repo.images(product_id=pid)
        if not im.empty:
            p = resolve(im[im["image_view"] == "open"].iloc[0]["image_path"]) if (im["image_view"] == "open").any() else resolve(im.iloc[0]["image_path"])
            if p.exists():
                st.image(str(p), caption="Synthetic illustration" if int(im.iloc[0]["synthetic_flag"]) else "Product image", width="stretch")
        st.markdown(f"**{prod['product_name']}**  \n{prod['product_type']} · {prod['colour']} · {prod['design_style']}  \nList price {fmt_money(prod['list_price'], cur, 2)}")
    with right:
        ui.kpi_row([("Avg daily units", fmt_num(d["units_sold"].mean(), 1), ""), ("Revenue", fmt_money(d["revenue"].sum(), cur), ""),
                    ("Stock-out days", f"{100 * d['stockout_indicator'].mean():.1f}%", "", "warn" if d["stockout_indicator"].mean() > 0.05 else "good"),
                    ("Promo effect", f"{(d[d.promotion_active == 1]['units_sold'].mean() / max(d[d.promotion_active == 0]['units_sold'].mean(), 1e-9) - 1) * 100:+.0f}%" if (d.promotion_active == 1).any() else "-", "units on promo vs not")])
    win = st.slider("Days to show", 30, 730, 180, 30)
    t = d.tail(win)
    fig = go.Figure()
    fig.add_bar(x=t["date"], y=t["rainfall_mm"], name="Rain (mm)", marker_color="rgba(108,180,238,0.4)", yaxis="y2")
    fig.add_scatter(x=t["date"], y=t["units_sold"], name="Units sold", line=dict(color=charts.BLUE, width=2))
    fig.add_scatter(x=t["date"], y=t["units_demanded"], name="Demand (incl. lost)", line=dict(color=charts.AMBER, width=1, dash="dot"))
    fig.update_layout(yaxis=dict(title="Units"), yaxis2=dict(title="Rain (mm)", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(charts.style(fig, f"{names[pid]} - sales and rainfall", 380), width="stretch")
    a, b = st.columns(2)
    pe = d.assign(price=d["selling_price"].round(1)).groupby("price")["units_sold"].mean().reset_index()
    a.plotly_chart(charts.scatter(pe, "price", "units_sold", title="Average units by selling price", trend=True, height=320), width="stretch")
    mo = d.assign(month=d["date"].dt.month).groupby("month")["units_sold"].mean().reset_index()
    b.plotly_chart(charts.bars(mo, "month", "units_sold", "Seasonality: average units by calendar month", height=320, fmt=",.1f"), width="stretch")
    ib = ctx.inventory[ctx.inventory["product_id"] == pid].tail(win)
    st.plotly_chart(charts.line(ib, "date", ["closing_stock", "reorder_level"], "Closing stock vs reorder level", "units", 300), width="stretch")

with tabs[2]:
    we = ctx.weather_effect()
    ui.kpi_row([("Spearman correlation", f"{we['spearman_rho']:.2f}", "rainfall vs total daily units (p<0.001)" if we["spearman_p"] < 0.001 else f"p={we['spearman_p']:.3f}"),
                ("Dry-day mean", fmt_num(we["dry_day_mean_units"], 1), "units/day (all products)"), ("Heavy-rain mean", fmt_num(we["heavy_rain_day_mean_units"], 1), "units/day"),
                ("Uplift", f"{we['uplift_heavy_vs_dry_pct']:+.0f}%", "heavy rain vs dry"), ("Log-rain OLS R²", f"{we['r_squared']:.2f}", f"{we['n_days']} days")])
    cat = we["by_category"].set_index("rainfall_category").reindex(RAIN_CATEGORY_ORDER).dropna().reset_index()
    a, b = st.columns(2)
    a.plotly_chart(charts.bars(cat, "rainfall_category", "mean", "Mean total daily units by rainfall category", height=340, fmt=",.0f"), width="stretch")
    tot = sw.groupby("date").agg(units=("units_sold", "sum"), rain=("rainfall_mm", "first"), tmax=("temperature_max", "first")).reset_index()
    b.plotly_chart(charts.scatter(tot, "rain", "units", title="Daily total units vs rainfall (mm)", height=340), width="stretch")
    c, d2 = st.columns(2)
    c.plotly_chart(charts.scatter(tot, "tmax", "units", title="Daily total units vs maximum temperature", trend=True, height=320), width="stretch")
    lag = pd.DataFrame({"lag_days": range(0, 8), "correlation": [tot["units"].corr(tot["rain"].shift(k)) for k in range(0, 8)]})
    d2.plotly_chart(charts.bars(lag, "lag_days", "correlation", "Correlation of units with rainfall k days earlier", height=320, fmt=".2f"), width="stretch")
    ui.note("Correlation is not causation: in this synthetic dataset the rain effect was built into the generator, so the analysis demonstrates the method. "
            "With real data, check confounders such as season and promotions (the forecasting models control for them).")

with tabs[3]:
    ui.show_df(shop[["product_id", "product_name", "brand_name", "product_type", "colour", "material", "design_style", "canopy_size", "fold_count",
                     "opening_mechanism", "handle_type", "windproof", "waterproof_rating", "list_price"]])
