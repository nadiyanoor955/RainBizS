"""Controlled tool registry for the AI assistant.

Each tool is a thin wrapper around :class:`src.services.AppContext` (the same code the pages use). The LLM
only chooses which tool to call and explains the results - it never computes business numbers itself.
Every result carries a ``data_provenance`` note.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.business import feasibility_engine as fe
from src.models.forecasting import BASELINES
from src.services import AppContext
from src.utils.helpers import to_jsonable
from src.vision import similarity as sim

SYN = "Synthetic demonstration data"


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[[AppContext, dict[str, Any]], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def _prov(ctx: AppContext, extra: str = "") -> str:
    base = "Data: synthetic demonstration dataset (not real market research)." if ctx.synthetic else "Data: user-supplied dataset."
    return (base + " " + extra).strip()


def _prod_prop(desc: str = "Product ID such as SHP-01 (use list_products to look up IDs)") -> dict[str, Any]:
    return {"type": "string", "description": desc}


def _resolve_product(ctx: AppContext, value: str) -> str:
    """Accept a product ID or (partial) product name."""
    v = (value or "").strip()
    ids = set(ctx.products["product_id"])
    if v in ids:
        return v
    if v.upper() in ids:
        return v.upper()
    m = ctx.products[ctx.products["product_name"].str.contains(v, case=False, regex=False)]
    if len(m) == 1:
        return str(m.iloc[0]["product_id"])
    raise ValueError(f"Could not identify product '{value}'. Call list_products to see valid IDs.")


def _frame(df: pd.DataFrame, n: int = 12, cols: list[str] | None = None) -> list[dict[str, Any]]:
    d = df[cols] if cols else df
    return to_jsonable(d.head(n).round(3).to_dict(orient="records"))


# --------------------------------------------------------------------------------------
def t_list_products(ctx: AppContext, a: dict) -> dict:
    df = ctx.products
    g = a.get("group")
    if g:
        df = df[df["product_group"].str.lower().str.startswith(g.lower()[:4])]
    return {"products": _frame(df, 60, ["product_id", "product_name", "brand_name", "product_group", "product_type", "colour", "design_style", "list_price"]),
            "data_provenance": _prov(ctx)}


def t_list_candidates(ctx: AppContext, a: dict) -> dict:
    return {"candidates": [{"ref": k, "label": v} for k, v in ctx.candidate_refs().items()], "data_provenance": _prov(ctx)}


def t_forecast_demand(ctx: AppContext, a: dict) -> dict:
    pid = _resolve_product(ctx, a["product_id"])
    h = int(a.get("horizon_days", 7))
    fc = ctx.forecast(pid, h, a.get("model_key"), a.get("weather_source", "climatology"), a.get("scenario", "normal"))
    f = fc.frame
    return {"product_id": pid, "product_name": ctx.product_name(pid), "horizon_days": int(len(f)), "model": fc.model_label, "model_key": fc.model_key,
            "weather_assumption": fc.weather_label, "total_expected_units": float(f["prediction"].sum()), "total_interval_low_sum": float(f["lower"].sum()),
            "total_interval_high_sum": float(f["upper"].sum()), "average_per_day": float(f["prediction"].mean()),
            "peak_day": str(f.loc[f["prediction"].idxmax(), "date"].date()), "daily": [{"date": str(r.date.date()), "units": round(float(r.prediction), 1),
                                                                                     "low": round(float(r.lower), 1), "high": round(float(r.upper), 1)} for r in f.head(14).itertuples()],
            "notes": fc.notes, "data_provenance": _prov(ctx, "Model-generated forecast; interval = validation-based prediction interval (sum of daily bounds is wider than a true interval for the total).")}


def t_inventory_recommendation(ctx: AppContext, a: dict) -> dict:
    pid = _resolve_product(ctx, a["product_id"])
    r = ctx.inventory_recommendation(pid, budget=a.get("budget"), supplier_id=a.get("supplier_id"), on_order=a.get("on_order"))
    rec = r["recommendation"].as_dict()
    return {"product_id": pid, "product_name": ctx.product_name(pid), "supplier": r["supplier_name"], "recommendation": to_jsonable(rec),
            "inventory_as_of": r["inventory_state"]["as_of"], "data_provenance": _prov(ctx, "Deterministic inventory formulas over model forecasts.")}


def t_purchase_plan(ctx: AppContext, a: dict) -> dict:
    plan = ctx.inventory_plan(budget=a.get("budget"))
    cols = ["product_id", "product_name", "order_needed", "order_qty", "order_cost", "on_hand", "days_of_cover_now", "lead_time_days", "shortage_risk", "overstock_risk", "notes"]
    return {"total_order_cost": float(plan["order_cost"].sum()), "total_units": int(plan["order_qty"].sum()), "plan": _frame(plan, 20, cols),
            "currency": ctx.currency, "data_provenance": _prov(ctx, "Budget is allocated to the most urgent products first.")}


def t_stockout_risk(ctx: AppContext, a: dict) -> dict:
    plan = ctx.inventory_plan(budget=1e12)
    risk = plan[["product_id", "product_name", "on_hand", "avg_daily_forecast", "days_of_cover_now", "lead_time_days", "shortage_risk", "stockout_probability"]]
    risk = risk.sort_values("days_of_cover_now")
    return {"at_risk": _frame(risk[risk["shortage_risk"].isin(["High", "Medium"])], 20), "all_products": _frame(risk, 20), "data_provenance": _prov(ctx)}


def t_supplier_price_analysis(ctx: AppContext, a: dict) -> dict:
    pid = _resolve_product(ctx, a["product_id"])
    v = ctx.supplier_view(pid)
    return {"product_id": pid, "product_name": ctx.product_name(pid), "price_position": to_jsonable(v["position"]),
            "suppliers": _frame(v["scorecard"], 10, ["supplier_name", "current_price", "avg_price", "min_price", "max_price", "percentile_in_history", "avg_reliability",
                                                      "avg_lead_time_days", "latest_moq", "score"]),
            "data_provenance": _prov(ctx, "Descriptive comparison with historical quotes only; no price forecast is made.")}


def t_wholesale_overview(ctx: AppContext, a: dict) -> dict:
    from src.business.supplier_engine import portfolio_overview
    s = ctx.settings["supplier"]
    ov = portfolio_overview(ctx.supplier_prices, ctx.products, s["favourable_percentile"], s["unfavourable_percentile"])
    return {"overview": _frame(ov, 20), "favourable": ov[ov["assessment"] == "Favourable"]["product_id"].tolist(), "unfavourable": ov[ov["assessment"] == "Unfavourable"]["product_id"].tolist(),
            "data_provenance": _prov(ctx)}


def t_weather_demand_relationship(ctx: AppContext, a: dict) -> dict:
    w = ctx.weather_effect()
    return {"spearman_rho": w["spearman_rho"], "spearman_p": w["spearman_p"], "dry_day_mean_units": w["dry_day_mean_units"], "heavy_rain_day_mean_units": w["heavy_rain_day_mean_units"],
            "uplift_heavy_vs_dry_pct": w["uplift_heavy_vs_dry_pct"], "mean_units_by_rain_category": _frame(w["by_category"], 10), "ols_log_rain_coef": w["ols"]["log_rain"],
            "r_squared": w["r_squared"], "n_days": w["n_days"], "data_provenance": _prov(ctx, "Relationship in synthetic data was built into the generator, so this demonstrates the method, not a real-world effect.")}


def t_model_comparison(ctx: AppContext, a: dict) -> dict:
    res = ctx.research_summary()
    m = res["forecast_metrics"]
    if m is None:
        return {"error": "Experiments have not been run. Use Research and Model Evaluation -> Run experiments."}
    t = m[(m["split"] == "test") & (m["horizon_group"] == "All horizons")][["model_key", "MAE", "RMSE", "WAPE"]].sort_values("WAPE")
    out: dict[str, Any] = {"test_metrics_all_horizons": _frame(t, 20), "best_model": t.iloc[0]["model_key"],
                           "key": "A=numerical only, B=+weather, BM=+metadata, C=+metadata+image embeddings; LR=Linear Regression, RF=Random Forest"}
    sig = res["forecast_significance"]
    if sig is not None:
        out["paired_significance"] = _frame(sig, 10)
    cs = res["coldstart_metrics"]
    if cs is not None:
        out["cold_start_leave_one_product_out"] = _frame(cs[cs["scheme"] == "leave_one_product_out"].sort_values("WAPE"), 8, ["feature_set", "model", "MAE", "WAPE", "spearman"])
    out["data_provenance"] = _prov(ctx, "Results come from the experiment run stored in research/results.")
    return out


def t_compare_products(ctx: AppContext, a: dict) -> dict:
    p1, p2 = _resolve_product(ctx, a["product_id_a"]), _resolve_product(ctx, a["product_id_b"])
    pr = ctx.products.set_index("product_id")
    cols = ["product_name", "brand_name", "product_group", "product_type", "colour", "material", "design_style", "canopy_size", "fold_count", "opening_mechanism", "handle_type", "windproof", "waterproof_rating", "list_price"]
    out: dict[str, Any] = {"a": {"product_id": p1, **to_jsonable(pr.loc[p1, cols].to_dict())}, "b": {"product_id": p2, **to_jsonable(pr.loc[p2, cols].to_dict())}}
    stats = {}
    for pid in (p1, p2):
        s = ctx.sales[ctx.sales["product_id"] == pid]
        if len(s):
            stats[pid] = {"avg_daily_units_sold": float(s["units_sold"].mean()), "total_revenue": float(s["revenue"].sum()), "stockout_days_pct": float(100 * s["stockout_indicator"].mean())}
    cm = ctx.competitors.set_index("product_id") if len(ctx.competitors) else None
    for pid in (p1, p2):
        if pid not in stats and cm is not None and pid in cm.index:
            stats[pid] = {"competitor_estimated_monthly_sales": float(cm.loc[pid, "estimated_monthly_sales"]), "retail_price": float(cm.loc[pid, "retail_price"])}
    out["performance"] = stats
    if ctx.embeddings is not None:
        e = ctx.embeddings.by_product()
        if p1 in e and p2 in e:
            out["visual_cosine_similarity"] = sim.cosine(e[p1], e[p2])
            out["visual_note"] = sim.DISCLAIMER
    out["data_provenance"] = _prov(ctx)
    return out


def _candidate(ctx: AppContext, ref: str | None) -> tuple[str, dict, Any]:
    refs = ctx.candidate_refs()
    if not ref:
        user = [k for k in refs if k.startswith("UC-")]
        ref = user[-1] if user else next(iter(refs))
    spec, emb = ctx.resolve_candidate(ref)
    return ref, spec, emb


def t_competitor_comparison(ctx: AppContext, a: dict) -> dict:
    ref, spec, emb = _candidate(ctx, a.get("candidate_ref"))
    ct = ctx.comp_table()
    from src.business import market_engine as me
    closest = me.closest_competitors(spec, ct, ctx.embeddings, emb, ctx.products, top=int(a.get("top", 5)))
    return {"candidate": ref, "candidate_name": spec["product_name"], "price": spec["price"], "closest_competitors": _frame(closest, 10),
            "price_positioning": to_jsonable(me.price_positioning(float(spec["price"]), ct, spec["product_type"])),
            "competitor_intensity": to_jsonable(me.competitor_intensity(spec, ct)), "data_provenance": _prov(ctx, "Competitor records labelled with provenance in the table.")}


def t_image_similarity(ctx: AppContext, a: dict) -> dict:
    ref, spec, emb = _candidate(ctx, a.get("candidate_ref"))
    if emb is None or ctx.embeddings is None:
        return {"error": f"No image embedding available for {ref}. Upload images for the candidate first."}
    df = sim.compare_to_catalogue(emb, ctx.embeddings, ctx.products, group="Competitor", exclude={ref})
    return {"candidate": ref, "encoder": ctx.encoder, "most_similar_competitors": _frame(df, int(a.get("top", 5))), "disclaimer": sim.DISCLAIMER, "data_provenance": _prov(ctx)}


def t_market_demand_estimate(ctx: AppContext, a: dict) -> dict:
    ref, spec, emb = _candidate(ctx, a.get("candidate_ref"))
    r = ctx.assess(spec, emb, a.get("basis", "model"))
    d = r["demand"]
    return {"candidate": ref, "candidate_name": spec["product_name"], "monthly_units": {k: d.get(k) for k in ("low", "base", "high")}, "basis": d.get("basis"),
            "market_share_cap_units": d.get("cap_units"), "cap_applied": d.get("cap_applied"), "user_estimate": d.get("user_estimate"), "provenance": r["provenance"],
            "warnings": d.get("warnings"), "data_provenance": _prov(ctx, "Demand is a model-generated estimate or a user assumption (see provenance).")}


def _fin_override(spec: dict, a: dict) -> dict:
    spec = {**spec}
    for k in ("price", "production_cost", "packaging_cost", "transportation_cost", "marketing_cost_per_unit", "storage_cost_per_unit", "other_variable_cost",
              "fixed_launch_cost", "marketing_budget", "initial_investment"):
        if a.get(k) is not None:
            spec[k] = float(a[k])
    return spec


def t_financial_feasibility(ctx: AppContext, a: dict) -> dict:
    ref, spec, emb = _candidate(ctx, a.get("candidate_ref"))
    spec = _fin_override(spec, a)
    fin = fe.FinancialInputs.from_spec(spec, ctx.settings["feasibility"]["horizon_months"])
    ue = fe.unit_economics(fin)
    r = ctx.assess(spec, emb, a.get("basis", "model"))
    base = r.get("scenarios", {}).get("base", {})
    return {"candidate": ref, "candidate_name": spec["product_name"], "unit_economics": to_jsonable(ue), "fixed_costs_breakdown": {
        "fixed_launch_cost": fin.fixed_launch_cost, "marketing_budget": fin.marketing_budget, "other_fixed_opex": fin.other_fixed_opex_per_month * fin.horizon_months},
        "base_scenario": to_jsonable({k: base.get(k) for k in ("units", "revenue", "gross_profit", "net_profit", "roi_pct", "payback_months", "break_even_units")}),
        "formulae": "break-even = total fixed costs / contribution per unit; ROI = net operating profit / initial investment x 100", "currency": ctx.currency,
        "data_provenance": _prov(ctx, "Costs are user/scenario assumptions; demand is a model estimate or assumption.")}


def t_scenario_analysis(ctx: AppContext, a: dict) -> dict:
    ref, spec, emb = _candidate(ctx, a.get("candidate_ref"))
    r = ctx.assess(_fin_override(spec, a), emb, a.get("basis", "model"))
    keys = ("units", "revenue", "variable_costs_total", "gross_profit", "operating_expenses", "net_profit", "break_even_units", "roi_pct", "payback_months")
    return {"candidate": ref, "candidate_name": spec["product_name"], "scenarios": {k: to_jsonable({kk: v.get(kk) for kk in keys} | {"assumptions": v["assumptions"]}) for k, v in r["scenarios"].items()},
            "currency": ctx.currency, "data_provenance": _prov(ctx)}


def t_feasibility_assessment(ctx: AppContext, a: dict) -> dict:
    ref, spec, emb = _candidate(ctx, a.get("candidate_ref"))
    r = ctx.assess(_fin_override(spec, a), emb, a.get("basis", "model"))
    return {"candidate": ref, "candidate_name": spec["product_name"], "recommendation": r["recommendation"], "provisional_recommendation": r.get("provisional_recommendation"),
            "overall_score": r.get("overall_score"), "evidence_status": r["evidence_status"], "reasons": r["reasons"], "missing_inputs": r["missing_inputs"],
            "factors": [{k: f[k] for k in ("label", "value", "score", "weight", "rating")} for f in r.get("factors", [])],
            "thresholds": r["thresholds"], "data_provenance": _prov(ctx, "Rule-based scoring with configurable thresholds; see factor table.")}


_CAND = {"candidate_ref": {"type": "string", "description": "Candidate reference such as NEW-01 (sample Rainora concept) or UC-0001 (saved user product). Omit to use the most recently saved user candidate."}}
_BASIS = {"basis": {"type": "string", "enum": ["model", "user"], "description": "Demand basis: model-generated estimate (default) or the user's own estimate"}}
_FIN = {k: {"type": "number", "description": f"Optional override for {k.replace('_', ' ')}"} for k in
        ("price", "production_cost", "packaging_cost", "transportation_cost", "marketing_cost_per_unit", "storage_cost_per_unit", "other_variable_cost",
         "fixed_launch_cost", "marketing_budget", "initial_investment")}


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


TOOLS: list[Tool] = [
    Tool("list_products", "List catalogue products (existing shop, competitor, new-brand candidate) with IDs.", _obj({"group": {"type": "string", "description": "existing | competitor | candidate (optional)"}}), t_list_products),
    Tool("list_candidates", "List new-brand candidate products available for feasibility analysis (sample concepts and user-saved products).", _obj({}), t_list_candidates),
    Tool("forecast_demand", "Forecast daily umbrella demand for an existing product over the next 1-30 days using the trained forecasting engine.",
         _obj({"product_id": _prod_prop(), "horizon_days": {"type": "integer", "minimum": 1, "maximum": 30}, "model_key": {"type": "string", "description": "Optional model key e.g. B_RF"},
               "weather_source": {"type": "string", "enum": ["climatology", "scenario", "open_meteo"]}, "scenario": {"type": "string", "enum": ["dry", "normal", "wet"]}}, ["product_id"]), t_forecast_demand),
    Tool("inventory_recommendation", "Deterministic purchase recommendation (quantity, cost, risks, explanation) for one existing product.",
         _obj({"product_id": _prod_prop(), "budget": {"type": "number"}, "supplier_id": {"type": "string"}, "on_order": {"type": "number"}}, ["product_id"]), t_inventory_recommendation),
    Tool("purchase_plan", "Purchase plan across ALL existing products under a shared budget (answers 'how many umbrellas should I order').", _obj({"budget": {"type": "number"}}), t_purchase_plan),
    Tool("stockout_risk", "Which existing products are at risk of stock-out (days of cover vs supplier lead time).", _obj({}), t_stockout_risk),
    Tool("supplier_price_analysis", "Current vs historical wholesale prices, supplier comparison and favourable/typical/unfavourable position for one product.", _obj({"product_id": _prod_prop()}, ["product_id"]), t_supplier_price_analysis),
    Tool("wholesale_price_overview", "Wholesale price situation across all products (which are currently favourable/unfavourable).", _obj({}), t_wholesale_overview),
    Tool("weather_demand_relationship", "Statistics on how rainfall relates to umbrella sales (correlation, dry vs heavy rain, regression).", _obj({}), t_weather_demand_relationship),
    Tool("model_comparison", "Forecast model comparison (numerical vs weather-aware vs multimodal; Linear Regression vs Random Forest) and cold-start results from the stored experiments.", _obj({}), t_model_comparison),
    Tool("compare_products", "Compare two products: attributes, sales/market performance and visual similarity.", _obj({"product_id_a": _prod_prop(), "product_id_b": _prod_prop()}, ["product_id_a", "product_id_b"]), t_compare_products),
    Tool("competitor_comparison", "Closest competitor products to a candidate design (attributes + visual), price positioning and competitor intensity.", _obj({**_CAND, "top": {"type": "integer"}}), t_competitor_comparison),
    Tool("image_similarity", "Embedding-based visual similarity between a candidate's images and competitor product images.", _obj({**_CAND, "top": {"type": "integer"}}), t_image_similarity),
    Tool("market_demand_estimate", "Low/base/high monthly demand estimate for a candidate (cold-start model or user estimate) with provenance.", _obj({**_CAND, **_BASIS}), t_market_demand_estimate),
    Tool("financial_feasibility", "Unit economics, break-even quantity, margins, ROI for a candidate. Optional numeric overrides.", _obj({**_CAND, **_BASIS, **_FIN}), t_financial_feasibility),
    Tool("scenario_analysis", "Conservative / base / optimistic financial scenarios for a candidate.", _obj({**_CAND, **_BASIS, **_FIN}), t_scenario_analysis),
    Tool("feasibility_assessment", "Full rule-based launch feasibility recommendation with scored factors and reasons for a candidate.", _obj({**_CAND, **_BASIS, **_FIN}), t_feasibility_assessment),
]
TOOL_MAP = {t.name: t for t in TOOLS}


def run_tool(ctx: AppContext, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a tool and always return a JSON-serialisable dict (errors become ``{"error": ...}``)."""
    tool = TOOL_MAP.get(name)
    if tool is None:
        return {"error": f"Unknown tool '{name}'"}
    try:
        return to_jsonable(tool.func(ctx, args or {}))
    except (ValueError, KeyError, RuntimeError, IndexError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
