"""Research & Model Evaluation: experimental design, metrics, significance, robustness, cold-start, reports and (re)running experiments."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import pipeline
from src.models.forecasting import load_registry
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.config import PATHS

ctx = ui.require_ctx()
ui.header("Research & Model Evaluation", "Chronological evaluation of numerical, weather-aware and multimodal models - with baselines, uncertainty and honest limitations")
ui.synthetic_notice(ctx)
reg = load_registry()
rs = ctx.research_summary()

tabs = st.tabs(["Summary", "Forecast accuracy", "Weather robustness", "Cold-start (new products)", "Reports", "Run experiments"])

with tabs[0]:
    st.markdown("""
**Research questions**
1. Does adding weather to numerical sales features improve demand forecasts? *(Model A vs B)*
2. Do product metadata and image embeddings add anything for products that already have sales history? *(B vs BM vs C)*
3. Can image + market features estimate demand for a **brand-new** product with no history? *(leave-one-product-out)*

**Models:** A numerical only, B + weather, BM + metadata (ablation), C + metadata + visual (PCA of image embeddings); each with Linear Regression and Random Forest; seasonal-naive and rolling-mean baselines.
**Protocol:** chronological train / validation / test split, direct multi-horizon rows (h = 1..30), features only from data available at the forecast origin, hyper-parameters tuned on validation, final test metrics reported once.
""")
    if reg is None:
        st.warning("Experiments have not been run yet - see the *Run experiments* tab.")
    else:
        sp = reg["split"]
        ui.kpi_row([("Trained through", reg["trained_through"], f"seed {reg['seed']}"), ("Default model", reg["default_model"], f"best on validation: {reg['best_model_by_validation']}"),
                    ("Train / val / test rows", f"{sp['rows']['train']:,} / {sp['rows']['val']:,} / {sp['rows']['test']:,}", f"test from {sp['test_start']}"),
                    ("Interval coverage target", f"{reg['interval_coverage']:.0%}", "validation-calibrated"), ("Encoder", reg["encoder"], f"dataset {reg['dataset_version'][:8]}")])
        if reg.get("dataset_version") != ctx.repo.dataset_version():
            st.warning("The trained models belong to a different dataset version than the loaded data. Re-run the experiments.")

with tabs[1]:
    fm = rs["forecast_metrics"]
    if fm is None:
        st.info("No results yet.")
    else:
        split = st.radio("Split", ["test", "validation"], horizontal=True)
        hg = st.selectbox("Horizon group", fm["horizon_group"].unique().tolist())
        t = fm[(fm["split"] == split) & (fm["horizon_group"] == hg)].sort_values("WAPE")
        st.plotly_chart(charts.bars(t, "model_key", "WAPE", f"WAPE by model - {split}, {hg} (lower is better)", height=340, fmt=".1f"), width="stretch")
        ui.show_df(t[["model_key", "family", "algorithm", "MAE", "RMSE", "WAPE", "n"]].round(2))
        ui.download_df(fm, "forecast_metrics.csv", key="dl_fm")
        piv = fm[(fm["split"] == "test") & fm["model_key"].isin(["SEASONAL_NAIVE", "A_RF", "B_RF", "C_RF"])].pivot(index="horizon_group", columns="model_key", values="WAPE")
        st.markdown("**WAPE by forecast horizon (test)**")
        ui.show_df(piv.reset_index().round(1))
        sg = rs["forecast_significance"]
        if sg is not None:
            st.markdown("**Is the difference statistically meaningful?** (paired block bootstrap over test days; positive = challenger better)")
            ui.show_df(sg.round(3))
        bp = PATHS.research_results / "forecast_by_product.csv"
        if bp.exists():
            with st.expander("Per-product test accuracy"):
                ui.show_df(pd.read_csv(bp).round(2))

with tabs[2]:
    wr = rs["forecast_weather_robustness"]
    if wr is None:
        st.info("No results yet.")
    else:
        st.write("Weather-aware models are scored three ways: with the **observed** weather (an idealised 'perfect forecast'), with **noisy** weather (realistic forecast error), and with **climatology** only (what is known weeks ahead).")
        ui.show_df(wr.round(2))
        st.plotly_chart(charts.bars(wr, "weather_input", "WAPE", "Test WAPE by weather input", color="model_key", height=340), width="stretch")
        ui.note("Accuracy with observed weather overstates real-world accuracy. The Demand Forecasting page therefore defaults to climatology or an Open-Meteo forecast.")

with tabs[3]:
    cs = rs["coldstart_metrics"]
    if cs is None:
        st.info("No results yet.")
    else:
        sch = st.radio("Holdout scheme", ["leave_one_product_out", "leave_one_type_out"], horizontal=True, format_func=lambda s: s.replace("_", " "))
        t = cs[cs["scheme"] == sch].sort_values("WAPE")
        ui.show_df(t.round(2))
        st.plotly_chart(charts.bars(t.assign(label=t["feature_set"] + " / " + t["model"]), "label", "WAPE", f"Cold-start WAPE ({sch.replace('_', ' ')})", horizontal=True, height=380, fmt=".1f"), width="stretch")
        cc = rs["coldstart_candidates"]
        if cc is not None:
            st.markdown("**Candidate concepts: model estimate vs hidden synthetic ground truth** (only possible because the data are synthetic)")
            ui.show_df(cc.round(1))
        st.caption("The pool is small (about 20 labelled products), so confidence intervals are wide. Treat cold-start results as indicative of the method, not proof of image value.")

with tabs[4]:
    docs = {"Results (auto-generated)": PATHS.research / "research_results.md", "Dataset methodology": PATHS.research / "dataset_methodology.md",
            "Model methodology": PATHS.research / "model_methodology.md", "Experimental design": PATHS.research / "experimental_design.md", "Limitations": PATHS.research / "limitations.md"}
    avail = {k: v for k, v in docs.items() if v.exists()}
    if not avail:
        st.info("No reports found.")
    else:
        pick = st.selectbox("Document", list(avail))
        text = avail[pick].read_text(encoding="utf-8")
        st.download_button("Download this document (Markdown)", text.encode("utf-8"), file_name=avail[pick].name, mime="text/markdown")
        st.markdown(text)

with tabs[5]:
    st.write("Re-train every model and re-run the evaluation on the current dataset (about 1-2 minutes). Results, trained models and `research/research_results.md` are overwritten.")
    ok = st.checkbox("I understand this overwrites previous results and models")
    if st.button("Run experiments", type="primary", disabled=not ok):
        try:
            out = ui.progress_runner("Running experiments", lambda progress, **k: pipeline.train_models(ctx.settings, progress=progress))
            ui.reset_ctx()
            st.success(f"Experiments finished in {out['seconds']:.0f}s. Models and results updated.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Experiment run failed: {exc}")
