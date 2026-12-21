"""Operation 1 - Deterministic purchasing and inventory recommendations."""
from __future__ import annotations

import dataclasses

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.business import inventory_engine as ie
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.helpers import fmt_money, fmt_num

ctx = ui.require_ctx(need_models=True)
ui.header("Inventory & Purchasing", "How many umbrellas to order - deterministic rules applied to model forecasts, supplier terms and your constraints")
ui.synthetic_notice(ctx)
cur = ctx.currency
inv = ctx.settings["inventory"]
shop = ctx.shop_products()
names = dict(zip(shop["product_id"], shop["product_name"]))

with st.expander("Planning assumptions", expanded=True):
    a, b, c, d = st.columns(4)
    budget = a.number_input(f"Purchasing budget ({cur})", 0.0, 1e7, float(inv["purchasing_budget"]), 100.0)
    sl = b.slider("Service level", 0.80, 0.995, float(inv["service_level"]), 0.005, format="%.3f", help="Target probability of not stocking out during the lead time.")
    cover = c.slider("Coverage after delivery (days)", 3, 45, int(inv["coverage_days"]))
    wsrc = d.selectbox("Weather assumption", ["climatology", "scenario: wet", "scenario: dry"], format_func=lambda s: {"climatology": "Seasonal climatology", "scenario: wet": "Wet scenario", "scenario: dry": "Dry scenario"}[s])
source, scen = ("climatology", "normal") if wsrc == "climatology" else ("scenario", wsrc.split(": ")[1])


def build_inputs(pid: str, **kw) -> tuple[ie.InventoryInputs, dict]:
    inp, info = ctx.inventory_inputs(pid, budget=budget, weather_source=source, scenario=scen, **kw)
    return dataclasses.replace(inp, service_level=float(sl), coverage_days=int(cover)), info


tabs = st.tabs(["Purchase plan (all products)", "Single product", "Stock-out risk", "Stock history"])

with tabs[0]:
    with st.spinner("Forecasting all products and computing the plan (first run takes several seconds)..."):
        inputs = [build_inputs(p)[0] for p in shop["product_id"]]
        plan = ie.portfolio_plan(inputs, budget)
    plan.insert(1, "product_name", plan["product_id"].map(names))
    total = plan["order_cost"].sum()
    ui.kpi_row([("Recommended spend", fmt_money(total, cur), f"of {fmt_money(budget, cur)} budget", "warn" if total >= budget * 0.99 else "good"),
                ("Units to order", fmt_num(plan["order_qty"].sum()), f"{int(plan['order_needed'].sum())} products"),
                ("High shortage risk", str(int((plan["shortage_risk"] == "High").sum())), "products", "bad" if (plan["shortage_risk"] == "High").any() else "good"),
                ("Overstock risk", str(int((plan["overstock_risk"] == "High").sum())), "products")])
    show = plan[["product_id", "product_name", "on_hand", "avg_daily_forecast", "days_of_cover_now", "lead_time_days", "moq", "unit_price", "order_qty", "order_cost",
                 "shortage_risk", "overstock_risk", "notes"]].rename(columns={"avg_daily_forecast": "forecast/day", "days_of_cover_now": "days of cover", "lead_time_days": "lead time (d)",
                                                                              "unit_price": f"unit price ({cur})", "order_cost": f"order cost ({cur})"})
    ui.show_df(show.round(2), height=420)
    ui.download_df(show.round(2), "purchase_plan.csv", "Download purchase plan (CSV)", key="dl_plan")
    fig = go.Figure()
    fig.add_bar(x=plan["product_name"], y=plan["days_of_cover_now"], name="Days of cover now", marker_color=charts.BLUE)
    fig.add_scatter(x=plan["product_name"], y=plan["lead_time_days"], name="Supplier lead time", mode="markers", marker=dict(color=charts.RED, size=11, symbol="diamond"))
    st.plotly_chart(charts.style(fig, "Days of cover vs lead time (cover below lead time = likely stock-out before delivery)", 360), width="stretch")
    ui.note("Budget is allocated to the most urgent products first (lowest cover relative to lead time). Orders respect each supplier's minimum order quantity and storage capacity.")

with tabs[1]:
    pid = st.selectbox("Product", list(names), format_func=lambda p: f"{p} - {names[p]}", key="inv_pid")
    sc = ctx.supplier_view(pid)["scorecard"]
    sup = st.selectbox("Supplier", sc["supplier_id"].tolist(), format_func=lambda s: f"{sc.set_index('supplier_id').loc[s, 'supplier_name']} ({cur}{sc.set_index('supplier_id').loc[s, 'current_price']:.2f}, "
                                                                                       f"lead {sc.set_index('supplier_id').loc[s, 'latest_lead_time_days']:.0f}d, MOQ {sc.set_index('supplier_id').loc[s, 'latest_moq']:.0f})")
    onord = st.number_input("Units already on order", 0, 100000, int(inv["default_on_order"]))
    inp, info = build_inputs(pid, supplier_id=sup, on_order=float(onord))
    rec = ie.recommend(inp)
    ui.kpi_row([("Order quantity", f"{rec.order_qty:,}", "units" + (" (MOQ applied)" if any("MOQ" in x for x in rec.constraints) else ""), "good" if rec.order_needed else ""),
                ("Order cost", fmt_money(rec.order_cost, cur, 2), info["supplier_name"]), ("Days of cover now", f"{rec.days_of_cover_now:.1f}", f"lead time {inp.lead_time_days} days"),
                ("Shortage risk", rec.shortage_risk, f"P(stock-out before delivery) {rec.stockout_probability:.0%}", {"High": "bad", "Medium": "warn"}.get(rec.shortage_risk, "good")),
                ("Overstock risk", rec.overstock_risk, f"{rec.capacity_utilisation_after:.0%} of storage used", {"High": "bad", "Medium": "warn"}.get(rec.overstock_risk, "good"))])
    st.markdown("**Why this recommendation**")
    for line in rec.explanation:
        st.markdown(f"- {line}")
    if rec.constraints:
        st.warning("Constraints applied: " + "; ".join(rec.constraints))
    f = info["forecast"].frame
    cum = f["prediction"].cumsum()
    fig = go.Figure()
    fig.add_scatter(x=f["date"], y=(inp.on_hand + inp.on_order - cum).clip(lower=0), name="Projected stock without a new order", line=dict(color=charts.RED, width=3))
    fig.add_scatter(x=f["date"], y=(inp.on_hand + inp.on_order - cum + (rec.order_qty if rec.order_needed else 0) * (pd.to_datetime(f["date"]) >= pd.to_datetime(f["date"]).iloc[0] + pd.Timedelta(days=inp.lead_time_days))).clip(lower=0),
                    name="Projected stock with recommended order", line=dict(color=charts.GREEN, width=3))
    fig.add_hline(y=rec.safety_stock, line_dash="dot", line_color=charts.GREY, annotation_text="safety stock")
    st.plotly_chart(charts.style(fig, "Projected stock level (expected demand, order arrives after lead time)", 380), width="stretch")
    with st.expander("Calculation details"):
        st.json({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.as_dict().items() if k != "explanation"})
        st.caption("Target stock = demand over (lead time + coverage days) + safety stock (z x sigma x sqrt(lead time)); order = max(0, target - on hand - on order), rounded up to the MOQ, "
                   "then limited by storage capacity and budget. No machine learning is used in this step - only in the demand forecast.")

with tabs[2]:
    plan2 = plan.sort_values("days_of_cover_now")
    st.plotly_chart(charts.bars(plan2, "product_name", "stockout_probability", "Probability of running out before a new order could arrive", height=360, fmt=".0%"), width="stretch")
    ui.show_df(plan2[["product_id", "product_name", "on_hand", "days_of_cover_now", "lead_time_days", "stockout_probability", "shortage_risk"]].round(2))

with tabs[3]:
    pid2 = st.selectbox("Product", list(names), format_func=lambda p: f"{p} - {names[p]}", key="inv_pid2")
    ih = ctx.inventory[ctx.inventory["product_id"] == pid2].tail(180)
    st.plotly_chart(charts.line(ih, "date", ["closing_stock", "reorder_level", "storage_capacity"], "Closing stock (last 180 days)", "units", 360), width="stretch")
    pq = ih[ih["purchased_quantity"] > 0][["date", "purchased_quantity"]]
    st.caption(f"{len(pq)} purchase deliveries in this window.")
    ui.show_df(pq.tail(15))
