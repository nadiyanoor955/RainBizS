"""Generates ``research/research_results.md`` from the *actual* experiment outputs (no hand-written numbers)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.models.forecasting import ALGOS, BASELINES, FAMILY_LABELS


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    if df is None or df.empty:
        return "_(no data)_"
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("—" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _w(m: pd.DataFrame, key: str, split: str = "test", group: str = "All horizons") -> float:
    r = m[(m["model_key"] == key) & (m["split"] == split) & (m["horizon_group"] == group)]
    return float(r["WAPE"].iloc[0]) if len(r) else float("nan")


def build_report(fc: dict[str, Any], cs: dict[str, Any], meta: dict[str, Any]) -> str:
    m: pd.DataFrame = fc["metrics"]
    split = fc["split"]
    lines: list[str] = []
    A = lines.append
    A("# RainBiz — Experimental Results")
    A("")
    A("> **Generated automatically** by `scripts/run_experiments.py` (or the *Research and Model Evaluation* page) from the actual experiment run described below. "
      "Nothing in this file is hand-written or estimated. **All data are synthetic** — see `limitations.md` before drawing conclusions.")
    A("")
    A("## 1. Run metadata")
    A("")
    A(md_table(pd.DataFrame([
        {"item": "Generated at (UTC)", "value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")},
        {"item": "Dataset version (hash)", "value": meta.get("dataset_version")},
        {"item": "Random seed", "value": meta.get("seed")},
        {"item": "Image encoder", "value": meta.get("encoder")},
        {"item": "Forecast target", "value": fc["config"]["target"]},
        {"item": "Max horizon (days)", "value": fc["config"]["max_horizon"]},
        {"item": "Chronological split (target dates)", "value": f"train ≤ {split['train_end']} | validation ≤ {split['val_end']} | test {split['test_start']} → {split['last_date']}"},
        {"item": "Rows (train / val / test)", "value": " / ".join(str(split['rows'][k]) for k in ('train', 'val', 'test'))},
        {"item": "Feature counts", "value": ", ".join(f"{k}: {v}" for k, v in fc['config']['families'].items())},
    ])))
    A("")
    A("## 2. Demand forecasting (Objective 2 and 3)")
    A("")
    A("### 2.1 Test-set accuracy, all horizons (1–30 days)")
    A("")
    t = m[(m["split"] == "test") & (m["horizon_group"] == "All horizons")].copy()
    t["Model"] = t["model_key"].map(lambda k: BASELINES.get(k) or f"{FAMILY_LABELS.get(k.split('_')[0], k.split('_')[0])} / {ALGOS.get(k.split('_')[-1], '')}")
    A(md_table(t[["model_key", "Model", "MAE", "RMSE", "WAPE", "n"]].sort_values("WAPE").rename(columns={"WAPE": "WAPE %"}), "{:.2f}"))
    A("")
    A("MAE/RMSE are in units per product-day. WAPE = Σ|error| / Σ actual × 100. Lower is better.")
    A("")
    A("### 2.2 Accuracy by forecast horizon (test, WAPE %)")
    A("")
    h = m[(m["split"] == "test") & (m["model_key"].isin(["SEASONAL_NAIVE", "A_RF", "B_RF", "BM_RF", "C_RF", "A_LR", "B_LR", "C_LR"]))]
    A(md_table(h.pivot(index="model_key", columns="horizon_group", values="WAPE").reset_index()[["model_key", "All horizons", "1-7 days", "8-14 days", "15-30 days"]]))
    A("")
    A("### 2.3 Paired block-bootstrap comparisons (test, WAPE improvement in percentage points; positive = challenger better)")
    A("")
    A(md_table(fc["significance"][["comparison", "WAPE_improvement_pts", "ci_low", "ci_high", "significant_95"]]))
    A("")
    a_rf, b_rf, bm_rf, c_rf = (_w(m, k) for k in ("A_RF", "B_RF", "BM_RF", "C_RF"))
    a_lr, b_lr, c_lr = (_w(m, k) for k in ("A_LR", "B_LR", "C_LR"))
    sig = fc["significance"].set_index("comparison")
    def sg(c: str) -> str:
        if c not in sig.index:
            return "n/a"
        r = sig.loc[c]
        return f"{r['WAPE_improvement_pts']:+.2f} pts, 95% CI [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] — " + ("statistically distinguishable from zero" if r["significant_95"] else "not distinguishable from zero")
    A("### 2.4 What the numbers say")
    A("")
    A(f"* **Weather (Objective 2).** Random Forest WAPE moves from {a_rf:.1f}% (A, no weather) to {b_rf:.1f}% (B, weather-aware): {sg('A_RF -> B_RF')}. "
      f"Linear Regression: {a_lr:.1f}% → {b_lr:.1f}%: {sg('A_LR -> B_LR')}.")
    A(f"* **Visual features (Objective 3).** Adding product metadata to B gives {bm_rf:.1f}% (RF) and adding image components on top gives {c_rf:.1f}%. "
      f"B→B+meta: {sg('B_RF -> BM_RF')}. Meta→C (image increment): {sg('BM_RF -> C_RF')}. Linear: B {b_lr:.1f}% → C {c_lr:.1f}%.")
    A("* **Why static product features barely help for products that already have history.** Product metadata and image embeddings are constant per product. "
      "With only 10 products they are collinear with product identity, which the lag/rolling-mean features already encode. Their value should therefore appear in the **cold-start** experiment (Section 3), not here.")
    A("* **Weather availability matters.** Section 2.5 shows what happens when the weather input is a noisy forecast or climatology only.")
    A("")
    A("### 2.5 Weather-input robustness (test WAPE %)")
    A("")
    wr = fc["weather_robustness"]
    A(md_table(wr.pivot(index="model_key", columns="weather_input", values="WAPE").reset_index()))
    A("")
    A("`observed` = actual weather of the target day (upper bound; a perfect forecast). `noisy:σ` = multiplicative log-normal error on rainfall and ±1.5 °C on temperature. "
      "`climatology` = monthly mean weather only (no knowledge of the actual weather).")
    A("")
    A("### 2.6 Diagnostic against latent demand (synthetic data only)")
    A("")
    od = pd.DataFrame([{"model_key": k, **v} for k, v in fc["oracle_diagnostic"].items()])
    A(md_table(od[["model_key", "MAE", "RMSE", "WAPE"]].sort_values("WAPE")))
    A("")
    A("Scored against `units_demanded` (uncensored demand) rather than `units_sold`. This is only possible because the data are simulated; real shops never observe lost sales directly.")
    A("")
    we = fc["weather_effect"]
    A("### 2.7 Descriptive weather–demand relationship")
    A("")
    A(f"* Spearman correlation between daily rainfall and total units sold: ρ = {we['spearman_rho']:.2f} (p = {we['spearman_p']:.2g}, n = {we['n_days']} days).")
    A(f"* Mean daily units on dry days: {we['dry_day_mean_units']:.1f}; on heavy-rain days (≥ 10 mm): {we['heavy_rain_day_mean_units']:.1f} ({we['uplift_heavy_vs_dry_pct']:+.0f}%).")
    A(f"* OLS (HC3 robust SE) of log(units) on log(1+rain), previous-day rain, max temperature, weekend and trend: R² = {we['r_squared']:.2f}; "
      f"coefficient on log(1+rain) = {we['ols']['log_rain']['coef']:.3f} (p = {we['ols']['log_rain']['p_value']:.2g}).")
    A("")
    A("## 3. New-product cold-start (Objective 3 and 6)")
    A("")
    A(f"Labelled pool: {cs['n_labelled']} products (shop + competitor). Entire products (LOPO) or entire product types (LOTO) are held out. "
      f"Image PCA components: {cs['config']['n_visual_components']}; encoder: {cs['config']['encoder']}.")
    A("")
    r = cs["results"].copy()
    for scheme, title in (("leave_one_product_out", "3.1 Leave-one-product-out"), ("leave_one_type_out", "3.2 Leave-one-type-out (new design family)")):
        A(f"### {title}")
        A("")
        s = r[r["scheme"] == scheme][["feature_set", "model", "MAE", "RMSE", "WAPE", "WAPE_ci_low", "WAPE_ci_high", "spearman", "R2_log"]]
        s = s.copy()
        s.loc[s["feature_set"] == "baseline", ["spearman"]] = np.nan  # leave-one-out mean baselines are anti-correlated by construction
        A(md_table(s.rename(columns={"WAPE": "WAPE %", "WAPE_ci_low": "CI low", "WAPE_ci_high": "CI high"})))
        A("")
    lopo = r[r["scheme"] == "leave_one_product_out"].set_index(["feature_set", "model"])
    def lw(fs: str) -> float:
        sub = r[(r["scheme"] == "leave_one_product_out") & (r["feature_set"] == fs)]
        return float(sub["WAPE"].min()) if len(sub) else float("nan")
    A("### 3.3 Interpretation")
    A("")
    base_w = lw("baseline")
    A(f"* Best LOPO WAPE: metadata-only {lw('metadata'):.1f}%, + numerical market information {lw('market'):.1f}%, + image embeddings {lw('image'):.1f}% (training-mean baseline {base_w:.1f}%).")
    A("* The 95% bootstrap intervals over products are wide and overlap; with 20 products no difference should be called conclusive.")
    A("* Spearman values near 0 or negative for the baselines are an artefact of leave-one-out means and are not reported as skill.")
    A("")
    A("### 3.4 Candidate designs vs. the generator's hidden ground truth (synthetic data only)")
    A("")
    cd = cs["candidates"]
    if cd is not None and not cd.empty and "abs_error" in cd:
        agg = cd.groupby(["feature_set", "model"]).apply(lambda g: pd.Series({"WAPE %": 100 * g["abs_error"].sum() / g["synthetic_truth"].sum(), "MAE": g["abs_error"].mean()}), include_groups=False).reset_index()
        A(md_table(agg))
    A("")
    A("Production cold-start models (fitted on all labelled products; chosen by LOPO WAPE per feature set):")
    A("")
    A(md_table(pd.DataFrame([{"feature_set": k, **v} for k, v in cs["production"].items()])))
    A("")
    A("## 4. Reproducing these results")
    A("")
    A("```bash\npython scripts/build_all.py        # dataset, images, DB, embeddings\npython scripts/run_experiments.py  # re-run every experiment and regenerate this file\n```")
    A("")
    A("With the same `seed`, `start_date`, generator settings and encoder the dataset is identical (compare the dataset version hash). "
      "Random Forest results can differ in the last digits across scikit-learn versions or CPU architectures.")
    return "\n".join(lines) + "\n"
