"""Operation 1 - Demand forecasting at 7 / 14 / 30 day horizons with uncertainty, metrics and weather effects."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.evaluation import horizon_group
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.helpers import fmt_num

ctx = ui.require_ctx(need_models=True)
ui.header("Demand Forecasting", "Daily umbrella demand for the next 7, 14 or 30 days - weather-aware, with uncertainty and honest accuracy figures")
ui.synthetic_notice(ctx)
shop = ctx.shop_products()
names = dict(zip(shop["product_id"], shop["product_name"]))
opts = ctx.engine.model_options()
default = ctx.engine.default_model()

c1, c2, c3, c4 = st.columns([3, 2.4, 3, 3])
pid = c1.selectbox("Product", list(names), format_func=lambda p: f"{p} - {names[p]}")
H = c2.radio("Horizon", [7, 14, 30], horizontal=True, format_func=lambda h: f"{h} days")
keys = list(opts)
mk = c3.selectbox("Model", keys, index=keys.index(default), format_func=lambda k: opts[k] + ("  (default)" if k == default else ""))
src_label = c4.selectbox("Weather assumption", ["Seasonal climatology (default)", "Scenario: dry", "Scenario: normal", "Scenario: wet", "Live Open-Meteo forecast"])
source, scen = {"Seasonal climatology (default)": ("climatology", "normal"), "Scenario: dry": ("scenario", "dry"), "Scenario: normal": ("scenario", "normal"),
                "Scenario: wet": ("scenario", "wet"), "Live Open-Meteo forecast": ("open_meteo", "normal")}[src_label]

try:
    with st.spinner("Forecasting..."):
        fc = ctx.forecast(pid, H, mk, source, scen)
except (ValueError, KeyError, RuntimeError) as exc:
    st.error(f"Could not forecast: {exc}")
    st.stop()
f = fc.frame
hist = ctx.sales[ctx.sales["product_id"] == pid].copy()
hist["date"] = pd.to_datetime(hist["date"])

st.caption(f"**Model:** {fc.model_label}  ·  **Weather:** {fc.weather_label}")
for n in fc.notes:
    ui.note(n)
if mk.startswith("A_"):
    ui.note("Model A uses only past sales and calendar features (no weather), so the weather assumption does not change its forecast.")
elif source in ("climatology", "scenario") and not mk.startswith(("SEASONAL", "ROLLING")):
    ui.note("Caution: the accuracy table below assumes the weather of the target day is known (a perfect weather forecast). With only seasonal climatology the benefit of the weather "
            "features shrinks - see Research & Model Evaluation -> Weather robustness. Use a live Open-Meteo forecast for the next ~7 days where possible.")

ui.kpi_row([("Expected total", f"{f['prediction'].sum():,.0f} units", f"next {H} days"), ("Average per day", fmt_num(f["prediction"].mean(), 1), "units"),
            ("Peak day", str(pd.to_datetime(f.loc[f["prediction"].idxmax(), "date"]).date()), f"{f['prediction'].max():.0f} units expected"),
            ("Expected rain", f"{f['expected_rain_mm'].sum():.0f} mm", f"over {H} days"),
            ("Daily interval", f"{int(100 * (ctx.engine.registry or {}).get('interval_coverage', 0.8))}%", "prediction interval per day")])
st.plotly_chart(charts.forecast_chart(hist, f, f"{names[pid]} - {H}-day forecast", history_days=max(30, 2 * H)), width="stretch")

a, b = st.columns([3, 2])
with a:
    out = f.assign(date=pd.to_datetime(f["date"]).dt.date)[["date", "prediction", "lower", "upper", "expected_rain_mm"]].round(1)
    out.columns = ["Date", "Forecast units", "Lower", "Upper", "Expected rain (mm)"]
    ui.show_df(out, height=320)
    d1, d2 = st.columns(2)
    with d1:
        ui.download_df(out, f"forecast_{pid}_{H}d.csv", "Download forecast (CSV)", key="dl_fc")
    with d2:
        if st.button("Save forecast to database"):
            n = ctx.repo.save_forecast(pid, mk, H, f[["date", "prediction", "lower", "upper"]].assign(date=lambda d: pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")), source)
            st.success(f"Saved {n} rows to forecast_results.")
with b:
    st.markdown("**How accurate is this model?**")
    mt = ctx.research_summary()["forecast_metrics"]
    if mt is not None:
        g = str(horizon_group(H))
        sel = mt[(mt["split"] == "test") & (mt["horizon_group"].isin([g, "All horizons"])) & (mt["model_key"].isin([mk, "SEASONAL_NAIVE"]))]
        sel = sel.assign(model=sel["model_key"].map(lambda k: opts.get(k, k)))[["model", "horizon_group", "MAE", "RMSE", "WAPE"]].round(2)
        ui.show_df(sel)
        st.caption("Held-out chronological test period, all products pooled (units per product-day). WAPE = weighted absolute percentage error. "
                   "The seasonal-naive row is the baseline every model must beat.")
    else:
        st.info("Run the experiments to see test-set metrics.")
    st.caption("Intervals are 80% prediction intervals from validation residuals, widened by weather uncertainty. Forecasts are estimates, not guarantees.")

st.subheader("Weather effect on this forecast")
if mk.startswith("A_") or mk in ("SEASONAL_NAIVE", "ROLLING_MEAN7"):
    st.info("The selected model does not use weather. Choose a weather-aware model (B or C) to compare dry / normal / wet outlooks.")
else:
    rows = []
    for s_ in ("dry", "normal", "wet"):
        r = ctx.forecast(pid, H, mk, "scenario", s_).frame
        rows.append({"Scenario": s_.title(), "Expected units": float(r["prediction"].sum()), "Expected rain (mm)": float(r["expected_rain_mm"].sum())})
    sc = pd.DataFrame(rows)
    x, y = st.columns(2)
    x.plotly_chart(charts.bars(sc, "Scenario", "Expected units", f"{H}-day demand under different weather", height=300), width="stretch")
    with y:
        ui.show_df(sc.round(1))
        spread = (sc["Expected units"].max() / max(sc["Expected units"].min(), 1e-9) - 1) * 100
        st.metric("Wet vs dry spread", f"{spread:.0f}%")
        st.caption("Scenarios resample historical dry / normal / wet weeks. Weather is the main uncertainty in the 14-30 day range.")

st.subheader("Compare models for this product")
cmp = st.multiselect("Models to overlay", [k for k in opts if k.endswith("_RF") or k in ("SEASONAL_NAIVE",)], default=[k for k in ("A_RF", "B_RF", "C_RF") if k in opts])
if cmp:
    fig = go.Figure()
    for i, k in enumerate(cmp):
        r = ctx.forecast(pid, H, k, source, scen).frame
        fig.add_scatter(x=r["date"], y=r["prediction"], mode="lines+markers", name=opts[k].split("|")[0].strip(), line=dict(width=2, color=charts.PALETTE[i % 8]))
    st.plotly_chart(charts.style(fig, "Forecast by model", 340), width="stretch")
    st.caption("A = numerical only · B = + weather · C = + metadata & image embeddings. For products with long sales history the models usually agree closely; "
               "differences show up mainly on rainy days.")
