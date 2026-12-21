"""Dataset Studio: inspect, validate, regenerate, import and export the multimodal dataset."""
from __future__ import annotations

import copy
import datetime as dt

import pandas as pd
import streamlit as st

from src import pipeline
from src.data.validation import quality_summary, run_quality_checks
from src.database.models import ALL_TABLES, REQUIRED_COLUMNS
from src.database.repository import Repository
from src.models.forecasting import load_registry
from src.utils import ui

ui.ensure_app(__file__)
from src.utils.config import PATHS, load_settings, save_settings

ui.header("Dataset Studio", "Generate, inspect, validate, import and export the multimodal dataset (numerical tables + product images)")
ctx = ui.get_ctx()
settings = load_settings()
repo = Repository()

tabs = st.tabs(["Overview", "Browse tables", "Data quality", "Generate / regenerate", "Import CSV"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    if ctx is None:
        st.info("No dataset exists yet. Use the **Generate / regenerate** tab to create the 730-day synthetic multimodal dataset.")
    else:
        ui.synthetic_notice(ctx)
        m = ctx.manifest or {}
        counts = repo.row_counts()
        imgs = ctx.repo.images()
        ui.kpi_row([("Dataset version", (m.get("dataset_version") or "-")[:10], f"schema {m.get('schema_version', '-')}"),
                    ("Products", str(len(ctx.products)), "existing + competitor + candidate"), ("Days of history", str(ctx.sales["date"].nunique()),
                                                                                                f"{ctx.sales['date'].min()} to {ctx.sales['date'].max()}"),
                    ("Sales rows", f"{counts.get('daily_sales', 0):,}", "product-days"), ("Product images", str(len(imgs)), f"{int(imgs['synthetic_flag'].sum())} synthetic illustrations")])
        a, b = st.columns(2)
        with a:
            st.markdown("**Products by group**")
            g = ctx.products.groupby("product_group").size().rename("products").reset_index()
            ui.show_df(g)
        with b:
            st.markdown("**Rows per table**")
            ui.show_df(pd.DataFrame({"table": list(counts), "rows": list(counts.values())}))
        reg = load_registry()
        if reg and reg.get("dataset_version") != repo.dataset_version():
            st.warning("Forecasting models were trained on a different dataset version. Retrain them in **Research & Model Evaluation**.")
        st.markdown(f"_Generated at {m.get('generated_at', '-')}. {m.get('notice', '')}_")
        with st.expander("How the multimodal dataset is organised"):
            st.markdown("""
- **Numerical tables** (`dataset/numerical/*.csv`): products, daily sales, daily weather, supplier prices, inventory, competitor market data, customer preferences, financial costs and brand-launch scenarios. Loaded into SQLite (`rainbiz.db`).
- **Images** (`dataset/images/<group>/<product_id>/<product_id>_<view>.png`): three views per product (open, folded, detail). The shipped images are *synthetic illustrations* drawn with Pillow and are watermarked as such.
- **Annotations** (`dataset/annotations/`): image metadata, hashes and the *hidden synthetic ground truth* used only for evaluation.
- **Replacing images:** drop real photos with the same file name pattern (e.g. `SHP-01_open.png`) into the product folder, then press *Re-scan images and update embeddings* in the Multimodal Analysis Lab. IDs never change.
""")

# ------------------------------------------------------------------ browse
with tabs[1]:
    if ctx is None:
        st.info("Generate the dataset first.")
    else:
        t = st.selectbox("Table", [x for x in ALL_TABLES if x != "meta"], index=3)
        df = repo.table(t)
        st.caption(f"{len(df):,} rows x {len(df.columns)} columns")
        q = st.text_input("Filter rows containing text (case-insensitive)", "")
        view = df[df.astype(str).apply(lambda r: r.str.contains(q, case=False, regex=False).any(), axis=1)] if q else df
        ui.show_df(view.head(2000), height=420)
        if len(view) > 2000:
            st.caption(f"Showing the first 2,000 of {len(view):,} matching rows. Download for the full table.")
        ui.download_df(view, f"{t}.csv", "Download this table (CSV)", key=f"dl_{t}")

# ------------------------------------------------------------------ quality
with tabs[2]:
    if ctx is None:
        st.info("Generate the dataset first.")
    else:
        st.write("Runs schema, missing-value, duplicate, range, date-continuity, referential-integrity, inventory-balance, image and leakage-risk checks.")
        if st.button("Run data quality checks", type="primary"):
            st.session_state["quality"] = run_quality_checks(repo.all_tables(), repo.images())
        rep = st.session_state.get("quality")
        if rep is not None:
            s = quality_summary(rep)
            ui.kpi_row([("Quality score", f"{s['score']:.0f}/100", f"{len(rep)} checks", "good" if s["n_fail"] == 0 else "bad"),
                        ("Failed checks", str(s["n_fail"]), "", "bad" if s["n_fail"] else "good"), ("Warnings", str(s["n_warn"]), "", "warn" if s["n_warn"] else "good")])
            show = st.radio("Show", ["All", "Failures and warnings"], horizontal=True)
            ui.show_df(rep if show == "All" else rep[rep["status"] != "PASS"], height=420)
            ui.download_df(rep, "data_quality_report.csv", "Download report")

# ------------------------------------------------------------------ generate
with tabs[3]:
    st.write("Create the complete dataset: 730 days of sales/weather/inventory/supplier data for 10 shop products, 10 competitor products and 5 new-brand candidate "
             "concepts (25 products, 75 illustrated images), loaded into SQLite and embedded for the vision models. Everything is **synthetic** and labelled as such.")
    g = settings["generator"]
    c1, c2, c3 = st.columns(3)
    seed = c1.number_input("Random seed", 0, 10_000_000, int(g["seed"]), help="Same seed + same settings = identical dataset.")
    start = c2.date_input("First day", dt.date.fromisoformat(g["start_date"]), help="The dataset spans 730 days from this date.")
    clim = c3.selectbox("Climate profile", ["tropical_monsoon", "temperate_oceanic"], index=["tropical_monsoon", "temperate_oceanic"].index(g.get("climate_profile", "tropical_monsoon")))
    growth = st.slider("Annual underlying demand growth", 0.0, 0.30, float(g["annual_growth"]), 0.01)
    keep_user = st.checkbox("Keep my brands, candidate products, saved assessments and uploads", value=True)
    retrain = st.checkbox("Train forecasting models afterwards (about 1-2 minutes)", value=True)
    exists = ctx is not None
    if exists:
        st.warning("A dataset already exists. Regenerating replaces all generated tables and images. A timestamped backup is written to `backups/` first.")
        confirm = st.text_input("Type REGENERATE to confirm", "")
        ok = confirm.strip() == "REGENERATE"
    else:
        ok = True
    if st.button("Generate dataset" if not exists else "Regenerate dataset", type="primary", disabled=not ok):
        new = copy.deepcopy(settings)
        new["generator"].update({"seed": int(seed), "start_date": start.isoformat(), "climate_profile": clim, "annual_growth": float(growth)})
        save_settings(new)
        try:
            if retrain:
                res = ui.progress_runner("Building dataset and models", lambda progress, **k: pipeline.build_all(new, progress=progress))
                st.success(f"Dataset and models ready in {res['dataset']['seconds'] + res['models']['seconds']:.0f}s.")
            else:
                res = ui.progress_runner("Building dataset", lambda progress, **k: pipeline.build_dataset(new, progress=progress, clear_user_data=not keep_user))
                st.success(f"Dataset ready in {res['seconds']}s." + (f" Backup: `{res['backup_dir']}`" if res.get("backup_dir") else ""))
                st.info("Forecasting models now belong to the previous dataset. Retrain them in Research & Model Evaluation.")
            ui.reset_ctx()
            st.session_state.pop("quality", None)
        except Exception as exc:  # noqa: BLE001 - show any failure in the UI
            st.error(f"Generation failed: {exc}")

# ------------------------------------------------------------------ import
with tabs[4]:
    if ctx is None:
        st.info("Generate the dataset first (imports are validated against existing products and suppliers).")
    else:
        st.write("Import your own CSV into any dataset table. Files are **validated first** (required columns, types, ranges, duplicates, unknown IDs); "
                 "nothing is written if there are errors.")
        table = st.selectbox("Target table", [t for t in REQUIRED_COLUMNS if t != "image_metadata"], key="imp_table")
        tmpl = pd.DataFrame(columns=REQUIRED_COLUMNS[table])
        ui.download_df(tmpl, f"{table}_template.csv", "Download empty template", key="tmpl")
        up = st.file_uploader("CSV file", type=["csv"], key="imp_file")
        if up is not None:
            try:
                df = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the CSV: {exc}")
                st.stop()
            st.caption(f"{len(df):,} rows, {len(df.columns)} columns")
            ui.show_df(df.head(20))
            res, _ = repo.import_csv(table, df, validate_only=True)
            issues = res.to_frame()
            if not issues.empty:
                ui.show_df(issues)
            if res.ok:
                st.success("Validation passed." + (" (warnings above)" if not issues.empty else ""))
                if st.button("Import into database", type="primary"):
                    _, n = repo.import_csv(table, df)
                    ui.reset_ctx()
                    st.success(f"Imported {n:,} rows into `{table}`. Retrain models if you changed sales or weather data.")
            else:
                st.error("Validation failed - nothing was imported. Fix the errors above and upload again.")
