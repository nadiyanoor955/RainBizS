"""Settings & Data Management: configuration, weather API, vision/AI status, backups, exports and resets."""
from __future__ import annotations

import copy
import datetime as dt
import io
import shutil
import zipfile

import pandas as pd
import streamlit as st

from src.data.weather_api import WeatherAPIError, WeatherLocation, check_connection, fetch_historical
from src.database import db
from src.database.repository import Repository
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.config import DEFAULT_SETTINGS, PATHS, load_settings, openai_api_key, openai_model, rel, save_settings
from src.vision.feature_extractor import available_encoders

ui.header("Settings & Data Management", "Configure thresholds, weather location and vision; back up, export or reset your data")
ctx = ui.get_ctx()
S = load_settings()
repo = Repository()
tabs = st.tabs(["Business & planning", "Feasibility rules", "Weather (Open-Meteo)", "Vision & AI", "Backup & export", "Danger zone", "About"])


def persist(new: dict, msg: str = "Settings saved.") -> None:
    save_settings(new)
    ui.reset_ctx()
    st.success(msg)


# ======================================================================= business
with tabs[0]:
    with st.form("f_business"):
        N = copy.deepcopy(S)
        a, b = st.columns(2)
        N["general"]["business_name"] = a.text_input("Business name", S["general"]["business_name"])
        N["general"]["currency_symbol"] = b.text_input("Currency symbol", S["general"]["currency_symbol"], max_chars=4)
        st.markdown("**Inventory**")
        a, b, c, d = st.columns(4)
        N["inventory"]["service_level"] = a.slider("Service level", 0.80, 0.995, float(S["inventory"]["service_level"]), 0.005)
        N["inventory"]["coverage_days"] = b.number_input("Coverage days after delivery", 1, 90, int(S["inventory"]["coverage_days"]))
        N["inventory"]["purchasing_budget"] = c.number_input("Default purchasing budget", 0.0, 1e8, float(S["inventory"]["purchasing_budget"]), 100.0)
        N["inventory"]["default_on_order"] = d.number_input("Default units on order", 0, 100000, int(S["inventory"]["default_on_order"]))
        a, b = st.columns(2)
        N["inventory"]["overstock_cover_days"] = a.number_input("Overstock threshold (days of cover)", 5, 365, int(S["inventory"]["overstock_cover_days"]))
        N["inventory"]["shortage_cover_days"] = b.number_input("Shortage threshold (days of cover)", 1, 30, int(S["inventory"]["shortage_cover_days"]))
        st.markdown("**Supplier price analysis**")
        a, b, c, d, e = st.columns(5)
        N["supplier"]["favourable_percentile"] = a.number_input("Favourable at percentile <=", 1, 49, int(S["supplier"]["favourable_percentile"]))
        N["supplier"]["unfavourable_percentile"] = b.number_input("Unfavourable at percentile >=", 51, 99, int(S["supplier"]["unfavourable_percentile"]))
        N["supplier"]["weight_price"] = c.number_input("Score weight: price", 0.0, 1.0, float(S["supplier"]["weight_price"]), 0.05)
        N["supplier"]["weight_reliability"] = d.number_input("reliability", 0.0, 1.0, float(S["supplier"]["weight_reliability"]), 0.05)
        N["supplier"]["weight_lead_time"] = e.number_input("lead time", 0.0, 1.0, float(S["supplier"]["weight_lead_time"]), 0.05)
        st.markdown("**Market assumptions**")
        a, b, c = st.columns(3)
        N["market"]["max_achievable_share"] = a.slider("Max achievable market share for a new brand", 0.01, 0.60, float(S["market"]["max_achievable_share"]), 0.01)
        N["market"]["stale_after_days"] = b.number_input("Competitor data is stale after (days)", 7, 1000, int(S["market"]["stale_after_days"]))
        N["forecasting"]["default_model"] = c.selectbox("Preferred forecast model", ["B_RF", "C_RF", "A_RF", "B_LR", "C_LR", "A_LR"],
                                                         index=["B_RF", "C_RF", "A_RF", "B_LR", "C_LR", "A_LR"].index(S["forecasting"]["default_model"]) if S["forecasting"]["default_model"] in ["B_RF", "C_RF", "A_RF", "B_LR", "C_LR", "A_LR"] else 0,
                                                         help="Used when the trained-model registry does not override it.")
        if st.form_submit_button("Save", type="primary"):
            if N["supplier"]["favourable_percentile"] >= N["supplier"]["unfavourable_percentile"]:
                st.error("The favourable percentile must be below the unfavourable percentile.")
            else:
                persist(N)

# ======================================================================= feasibility
with tabs[1]:
    st.write("These rules drive the **Launch Recommended / Launch with Caution / Not Recommended Under Current Assumptions** outcome. Weights are normalised automatically.")
    with st.form("f_feas"):
        N = copy.deepcopy(S)
        F = N["feasibility"]
        st.markdown("**Factor weights**")
        cols = st.columns(3)
        for i, (k, v) in enumerate(S["feasibility"]["weights"].items()):
            F["weights"][k] = cols[i % 3].number_input(k.replace("_", " ").title(), 0.0, 1.0, float(v), 0.01, key=f"w_{k}")
        st.markdown("**Thresholds**")
        th = S["feasibility"]["thresholds"]
        a, b, c, d = st.columns(4)
        F["thresholds"]["recommend_score"] = a.number_input("Recommend score >=", 0.0, 100.0, float(th["recommend_score"]))
        F["thresholds"]["caution_score"] = b.number_input("Caution score >=", 0.0, 100.0, float(th["caution_score"]))
        F["thresholds"]["min_gross_margin_pct"] = c.number_input("Min gross margin %", 0.0, 100.0, float(th["min_gross_margin_pct"]))
        F["thresholds"]["min_contribution_margin_pct"] = d.number_input("Min contribution margin %", 0.0, 100.0, float(th["min_contribution_margin_pct"]))
        a, b, c = st.columns(3)
        F["thresholds"]["max_break_even_share_of_base_sales"] = a.number_input("Max break-even / base sales", 0.05, 5.0, float(th["max_break_even_share_of_base_sales"]), 0.05)
        F["thresholds"]["max_investment_payback_months"] = b.number_input("Max payback (months)", 1, 60, int(th["max_investment_payback_months"]))
        F["thresholds"]["min_reliability_for_confident"] = c.number_input("Min data reliability for a confident call", 0.0, 100.0, float(th["min_reliability_for_confident"]))
        st.markdown("**Scenarios**")
        sc = S["feasibility"]["scenarios"]
        for name in ("conservative", "base", "optimistic"):
            a, b, c, d = st.columns(4)
            a.markdown(f"**{name.title()}**")
            F["scenarios"][name]["sales_multiplier"] = b.number_input("Sales x", 0.05, 5.0, float(sc[name]["sales_multiplier"]), 0.05, key=f"sm_{name}")
            F["scenarios"][name]["cost_multiplier"] = c.number_input("Cost x", 0.5, 2.0, float(sc[name]["cost_multiplier"]), 0.01, key=f"cm_{name}")
            F["scenarios"][name]["price_multiplier"] = d.number_input("Price x", 0.5, 1.5, float(sc[name]["price_multiplier"]), 0.01, key=f"pm_{name}")
        a, b = st.columns(2)
        F["horizon_months"] = a.number_input("Default sales horizon (months)", 3, 36, int(S["feasibility"]["horizon_months"]))
        F["other_fixed_opex_per_month"] = b.number_input("Default other fixed costs / month", 0.0, 1e7, float(S["feasibility"]["other_fixed_opex_per_month"]))
        c1, c2 = st.columns(2)
        sub = c1.form_submit_button("Save", type="primary")
        rst = c2.form_submit_button("Restore default rules")
    if sub:
        if F["thresholds"]["caution_score"] >= F["thresholds"]["recommend_score"]:
            st.error("Caution score must be below the recommend score.")
        elif sum(F["weights"].values()) <= 0:
            st.error("At least one weight must be positive.")
        else:
            persist(N)
    if rst:
        N = copy.deepcopy(S)
        N["feasibility"] = copy.deepcopy(DEFAULT_SETTINGS["feasibility"])
        persist(N, "Feasibility rules restored to defaults.")

# ======================================================================= weather
with tabs[2]:
    st.write("RainBiz can fetch **real observed weather** and **forecasts** from Open-Meteo (free, no key). If the service is unreachable the app keeps working with the stored "
             "dataset weather and climatology; real data are stored separately (`weather_real`) and never silently mixed with or replaced by synthetic data.")
    with st.form("f_weather"):
        N = copy.deepcopy(S)
        a, b, c = st.columns(3)
        N["weather"]["location_name"] = a.text_input("Location name", S["weather"]["location_name"])
        N["weather"]["latitude"] = b.number_input("Latitude", -90.0, 90.0, float(S["weather"]["latitude"]), 0.01, format="%.4f")
        N["weather"]["longitude"] = c.number_input("Longitude", -180.0, 180.0, float(S["weather"]["longitude"]), 0.01, format="%.4f")
        N["weather"]["forecast_cache_hours"] = st.number_input("Forecast cache (hours)", 0.0, 48.0, float(S["weather"]["forecast_cache_hours"]), 0.5)
        if st.form_submit_button("Save location", type="primary"):
            persist(N)
    loc = WeatherLocation.from_settings(S)
    a, b = st.columns(2)
    if a.button("Test Open-Meteo connection"):
        ok, msg = check_connection(loc)
        (st.success if ok else st.error)(msg)
    st.markdown("**Fetch observed weather for the location**")
    c1, c2, c3 = st.columns(3)
    end = c1.date_input("End date", dt.date.today() - dt.timedelta(days=3), max_value=dt.date.today())
    days = c2.number_input("Number of days", 1, 365, 30)
    if c3.button("Fetch and store"):
        try:
            with st.spinner("Contacting Open-Meteo..."):
                df = fetch_historical(loc, (end - dt.timedelta(days=int(days) - 1)).isoformat(), end.isoformat())
            n = repo.save_real_weather(df)
            st.success(f"Stored {n} observed days for {loc.name} (source: Open-Meteo Historical Weather API).")
        except WeatherAPIError as exc:
            st.error(f"{exc} The app continues to use the stored dataset weather.")
    rw = repo.real_weather()
    if rw.empty:
        st.caption("No real weather stored yet.")
    else:
        st.markdown(f"**Stored real weather:** {len(rw)} days ({rw['date'].min()} to {rw['date'].max()})")
        st.plotly_chart(charts.bars(rw.tail(60), "date", "rainfall_mm", "Observed rainfall (mm, last 60 stored days)", height=300, text=False), width="stretch")
        ui.show_df(rw.tail(15))
    st.info("To train on real weather, import your own `weather_daily` CSV (Dataset Studio -> Import CSV) that matches your sales dates.")

# ======================================================================= vision & AI
with tabs[3]:
    enc = available_encoders(bool(S["vision"]["allow_model_download"]))
    with st.form("f_vision"):
        N = copy.deepcopy(S)
        a, b = st.columns(2)
        opts = ["auto", "hog_color", "resnet18"]
        N["vision"]["encoder"] = a.selectbox("Image encoder", opts, index=opts.index(S["vision"]["encoder"]) if S["vision"]["encoder"] in opts else 0,
                                             help="auto = ResNet-18 if its weights are available, otherwise the classical HOG+colour encoder.")
        N["vision"]["allow_model_download"] = b.checkbox("Allow downloading ResNet-18 weights (about 45 MB, one-off)", value=bool(S["vision"]["allow_model_download"]))
        if st.form_submit_button("Save", type="primary"):
            persist(N, "Saved. Open the Multimodal Analysis Lab -> Embeddings and press 'Re-scan images' to apply a new encoder.")
    ui.show_df(pd.DataFrame([{"encoder": k, "available": v["available"], "note": v["reason"]} for k, v in enc.items()]))
    st.markdown("**OpenAI assistant**")
    st.write(f"API key configured: **{'yes' if openai_api_key() else 'no'}** · model: `{openai_model()}` · The key is read from the `OPENAI_API_KEY` environment variable / `.env` file only and is never displayed or stored by the app.")
    a, b = st.columns(2)
    N = copy.deepcopy(S)
    N["assistant"]["max_tool_rounds"] = a.number_input("Max tool-call rounds per question", 1, 12, int(S["assistant"]["max_tool_rounds"]))
    N["assistant"]["temperature"] = b.slider("Assistant temperature", 0.0, 1.0, float(S["assistant"]["temperature"]), 0.05)
    if st.button("Save assistant settings"):
        persist(N)

# ======================================================================= backup
with tabs[4]:
    st.markdown("**Database backup**")
    a, b = st.columns(2)
    if a.button("Back up database now"):
        try:
            p = db.backup_database()
            st.success(f"Backup written to `{rel(p)}`")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Backup failed: {exc}")
    bk = sorted(PATHS.backups.glob("*.db"), reverse=True) + sorted(PATHS.backups.glob("*/*.db"), reverse=True)
    if bk:
        sel = st.selectbox("Available backups", bk, format_func=lambda p: rel(p))
        st.warning("Restoring replaces the current database (a safety backup is taken first). Models and images are not changed.")
        if st.text_input("Type RESTORE to confirm", key="restore_confirm").strip() == "RESTORE" and st.button("Restore selected backup"):
            try:
                db.restore_database(sel)
                ui.reset_ctx()
                st.success("Database restored. Reload the page.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Restore failed: {exc}")
    else:
        st.caption("No backups yet.")
    st.markdown("**Export all tables as CSV**")
    if ctx is None:
        st.info("No dataset loaded.")
    elif st.button("Prepare ZIP of all tables"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, df in {t: repo.table(t) for t in repo.row_counts() if t != "meta"}.items():
                z.writestr(f"{name}.csv", df.to_csv(index=False))
        st.download_button("Download rainbiz_export.zip", buf.getvalue(), file_name="rainbiz_export.zip", mime="application/zip")
    st.markdown("**Row counts**")
    ui.show_df(pd.DataFrame({"table": list(repo.row_counts()), "rows": list(repo.row_counts().values())}))

# ======================================================================= danger
with tabs[5]:
    st.warning("Actions here delete data. A backup is taken first where possible.")
    st.markdown("**Delete my brands, candidate products, saved assessments and uploaded images**")
    if st.text_input("Type DELETE MY DATA to confirm", key="del_user").strip() == "DELETE MY DATA" and st.button("Delete user data"):
        db.backup_database()
        with db.transaction() as c:
            for t in ("feasibility_assessments", "brand_candidate_products", "brand_launches", "forecast_results"):
                c.execute(f"DELETE FROM {t}")
            c.execute("DELETE FROM images WHERE candidate_product_id IS NOT NULL")
        shutil.rmtree(PATHS.uploads, ignore_errors=True)
        PATHS.uploads.mkdir(exist_ok=True)
        ui.reset_ctx()
        st.success("User data deleted.")
    st.markdown("**Clear caches** (weather API cache)")
    if st.button("Clear weather cache"):
        shutil.rmtree(PATHS.processed / "weather_cache", ignore_errors=True)
        st.success("Weather cache cleared.")
    st.caption("To regenerate the whole synthetic dataset use Dataset Studio -> Generate / regenerate (asks for confirmation and backs up first).")

# ======================================================================= about
with tabs[5 + 1]:
    from src.utils.config import APP_NAME, APP_VERSION
    st.markdown(f"**{APP_NAME} {APP_VERSION}**")
    ui.show_df(pd.DataFrame([{"item": k, "path": rel(v)} for k, v in {"database": PATHS.db_path, "dataset": PATHS.dataset, "images": PATHS.images, "uploads": PATHS.uploads, "models": PATHS.models,
                                                                        "research results": PATHS.research_results, "settings file": PATHS.settings_file, "backups": PATHS.backups}.items()]))
    import platform
    import sys
    st.caption(f"Python {sys.version.split()[0]} on {platform.system()}")
