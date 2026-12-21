"""Competitor / market analysis and new-product demand assessment.

All market records carry a *source* and a *freshness* (``data_date``). Synthetic records are labelled as such
and never presented as real market research. Demand figures are either **model-generated estimates**
(cold-start model trained on the synthetic pool) or **user-entered assumptions** - the output keeps
provenance for every figure.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import colour_match, preference_alignment, style_match
from src.models.cold_start import DAYS_PER_MONTH, ColdStartPredictor
from src.vision.feature_extractor import EmbeddingSet
from src.vision.similarity import compare_to_catalogue, differentiation_score

SPEC_FIELDS = ["product_name", "product_type", "colour", "secondary_colour", "material", "design_style", "canopy_size", "fold_count",
               "opening_mechanism", "handle_type", "windproof", "waterproof_rating"]


# --------------------------------------------------------------------------------------
# Candidate specs
# --------------------------------------------------------------------------------------
def spec_from_catalogue(product_id: str, products: pd.DataFrame, costs: pd.DataFrame, scenarios: pd.DataFrame | None = None) -> dict[str, Any]:
    """Build a candidate spec from a catalogue product (e.g. one of the synthetic Rainora concepts)."""
    p = products.set_index("product_id").loc[product_id]
    c = costs.set_index("product_id").loc[product_id] if product_id in set(costs["product_id"]) else None
    spec: dict[str, Any] = {k: p[k] for k in SPEC_FIELDS}
    spec.update(product_id=product_id, price=float(p["list_price"]), windproof=int(p["windproof"]), source_product_id=product_id)
    if c is not None:
        spec.update(production_cost=float(c["procurement_or_production_cost"]), packaging_cost=float(c["packaging_cost"]),
                    transportation_cost=float(c["transportation_cost"]), marketing_cost_per_unit=float(c["marketing_cost_per_unit"]),
                    storage_cost_per_unit=float(c["storage_cost_per_unit"]), other_variable_cost=float(c["other_variable_cost"]),
                    fixed_launch_cost=float(c["fixed_launch_cost"]))
    if scenarios is not None and product_id in set(scenarios["product_id"]):
        s = scenarios.set_index("product_id").loc[product_id]
        spec.update(price=float(s["proposed_selling_price"]), marketing_budget=float(s["expected_marketing_budget"]),
                    initial_investment=float(s["initial_investment"]), launch_month=str(s["expected_launch_month"]),
                    target_segment=str(s["target_customer_segment"]), user_estimated_monthly_sales=float(s["estimated_monthly_sales"]),
                    brand_name=str(s["proposed_brand"]), description=str(s["scenario_description"]))
    return spec


def spec_from_db_candidate(row: pd.Series, brand: pd.Series | None = None) -> dict[str, Any]:
    spec: dict[str, Any] = {k: row[k] for k in SPEC_FIELDS}
    spec.update(product_id=row["candidate_product_id"], price=float(row["selling_price"]), windproof=int(row["windproof"] or 0),
                production_cost=float(row["production_cost"] or 0), packaging_cost=float(row["packaging_cost"] or 0),
                transportation_cost=float(row["transportation_cost"] or 0), marketing_cost_per_unit=float(row["marketing_cost_per_unit"] or 0),
                storage_cost_per_unit=float(row["storage_cost_per_unit"] or 0), other_variable_cost=float(row["other_variable_cost"] or 0),
                fixed_launch_cost=float(row["fixed_launch_cost"] or 0), user_estimated_monthly_sales=row.get("user_estimated_monthly_sales"),
                source_product_id=row.get("source_product_id"))
    if brand is not None:
        spec.update(brand_name=brand["brand_name"], marketing_budget=float(brand["marketing_budget"] or 0), initial_investment=float(brand["initial_investment"] or 0),
                    other_fixed_opex_per_month=float(brand["other_fixed_opex_per_month"] or 0), horizon_months=int(brand["sales_horizon_months"] or 12),
                    launch_month=str(brand["expected_launch_date"] or "")[:7], target_segment=brand["target_segment"], description=brand["description"])
    return spec


# --------------------------------------------------------------------------------------
# Competitor analysis
# --------------------------------------------------------------------------------------
def provenance_label(synthetic: int | float, source: str) -> str:
    if int(synthetic) == 1:
        return "Synthetic"
    s = (source or "").lower()
    if "manual" in s:
        return "User-entered"
    if "import" in s:
        return "Imported"
    return "External"


def competitor_table(comp: pd.DataFrame, products: pd.DataFrame, as_of: str | None = None, stale_after_days: int = 180) -> pd.DataFrame:
    """Competitor records enriched with product attributes, provenance label and freshness."""
    if comp.empty:
        return comp
    as_of_ts = pd.Timestamp(as_of) if as_of else pd.Timestamp(datetime.now().date())
    df = comp.merge(products[["product_id", "colour", "design_style", "material", "opening_mechanism", "windproof", "canopy_size", "handle_type"]],
                    on="product_id", how="left")
    df["data_age_days"] = (as_of_ts - pd.to_datetime(df["data_date"], errors="coerce")).dt.days
    df["freshness"] = np.where(df["data_age_days"].isna(), "Unknown", np.where(df["data_age_days"] > stale_after_days, "Stale", "Fresh"))
    df["provenance"] = [provenance_label(s, src) for s, src in zip(df["synthetic_flag"], df["data_source"])]
    return df


def price_positioning(price: float, comp: pd.DataFrame, product_type: str | None = None) -> dict[str, Any]:
    same = comp[comp["product_type"] == product_type] if product_type else comp
    ref = same if len(same) >= 2 else comp
    scope = f"{product_type} competitors" if (product_type and len(same) >= 2) else "all competitors"
    if ref.empty:
        return {"available": False}
    med = float(ref["retail_price"].median())
    pct = float((ref["retail_price"] <= price).mean() * 100)
    ratio = price / med if med > 0 else float("nan")
    label = "Budget" if ratio < 0.85 else ("In line with market" if ratio <= 1.15 else ("Premium" if ratio <= 1.45 else "Very high premium"))
    return {"available": True, "scope": scope, "n": int(len(ref)), "median_competitor_price": med, "min": float(ref["retail_price"].min()),
            "max": float(ref["retail_price"].max()), "price_percentile": pct, "ratio_to_median": ratio, "label": label,
            "premium_pct": float(100 * (ratio - 1))}


def competitor_intensity(spec: dict[str, Any], comp: pd.DataFrame) -> dict[str, Any]:
    """0-100 intensity index (higher = harder market) from the number, sales share and rating of same-type competitors."""
    if comp.empty:
        return {"available": False, "index": float("nan")}
    same = comp[comp["product_type"] == spec["product_type"]]
    n_same = len(same)
    tot_sales = float(comp["estimated_monthly_sales"].fillna(0).sum())
    share = float(same["estimated_monthly_sales"].fillna(0).sum() / tot_sales) if tot_sales > 0 else 0.0
    rating = float(same["customer_rating"].mean()) if n_same and same["customer_rating"].notna().any() else float("nan")
    idx = 100 * (0.45 * min(n_same / 4, 1) + 0.30 * min(share / 0.4, 1) + 0.25 * (np.clip((rating - 3) / 2, 0, 1) if not np.isnan(rating) else 0.5))
    return {"available": True, "index": float(idx), "same_type_competitors": int(n_same), "same_type_sales_share": share,
            "same_type_avg_rating": rating, "brands": sorted(same["competitor_brand"].unique().tolist())}


def attribute_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Weighted 0-1 similarity of two products' attributes (type, style, colour, mechanism, windproof, size, price)."""
    pa, pb = float(a.get("price") or 0), float(b.get("price") or 0)
    price_close = 1 - min(abs(pa - pb) / max(pa, pb, 1e-9), 1) if (pa and pb) else 0.5
    size = 1 - min(abs(float(a.get("canopy_size") or 0) - float(b.get("canopy_size") or 0)) / 30, 1)
    return float(0.30 * (a["product_type"] == b["product_type"]) + 0.20 * style_match(a["design_style"], b["design_style"])
                 + 0.15 * colour_match(a["colour"], b["colour"]) + 0.10 * (a["opening_mechanism"] == b["opening_mechanism"])
                 + 0.05 * (int(a.get("windproof", 0)) == int(b.get("windproof", 0))) + 0.05 * size + 0.15 * price_close)


def closest_competitors(spec: dict[str, Any], comp_table: pd.DataFrame, es: EmbeddingSet | None = None, embedding: np.ndarray | None = None,
                        products: pd.DataFrame | None = None, top: int = 5) -> pd.DataFrame:
    """Rank competitor products by combined attribute (+ visual, when images exist) similarity."""
    if comp_table.empty:
        return pd.DataFrame()
    rows = []
    vis = {}
    if es is not None and embedding is not None and products is not None:
        v = compare_to_catalogue(embedding, es, products, group="Competitor")
        vis = dict(zip(v["product_id"], v["cosine_max"]))
        vis_rel = dict(zip(v["product_id"], v["relative_similarity"]))
    for r in comp_table.to_dict("records"):
        b = {"product_type": r["product_type"], "design_style": r.get("design_style") or "", "colour": r.get("colour") or "",
             "opening_mechanism": r.get("opening_mechanism") or "", "windproof": r.get("windproof") or 0, "canopy_size": r.get("canopy_size") or 0,
             "price": r["retail_price"]}
        a_sim = attribute_similarity(spec, b)
        v_sim = vis.get(r["product_id"])
        combined = a_sim if v_sim is None else 0.6 * a_sim + 0.4 * v_sim
        rows.append({"product_id": r["product_id"], "competitor_brand": r["competitor_brand"], "product_name": r["product_name"],
                     "product_type": r["product_type"], "retail_price": r["retail_price"], "attribute_similarity": a_sim,
                     "visual_similarity": v_sim if v_sim is not None else np.nan,
                     "relative_visual_similarity": vis_rel.get(r["product_id"], np.nan) if vis else np.nan, "combined_similarity": combined,
                     "provenance": r.get("provenance", "")})
    return pd.DataFrame(rows).sort_values("combined_similarity", ascending=False).head(top).reset_index(drop=True)


def differentiation(spec: dict[str, Any], comp_table: pd.DataFrame, es: EmbeddingSet | None, embedding: np.ndarray | None,
                    products: pd.DataFrame) -> dict[str, Any]:
    """0-100 (higher = more distinct). Attribute part always; visual part only when images are available."""
    if comp_table.empty:
        return {"score": float("nan"), "attribute_score": float("nan"), "visual_score": float("nan")}
    sims = []
    for r in comp_table.to_dict("records"):
        b = {"product_type": r["product_type"], "design_style": r.get("design_style") or "", "colour": r.get("colour") or "",
             "opening_mechanism": r.get("opening_mechanism") or "", "windproof": r.get("windproof") or 0, "canopy_size": r.get("canopy_size") or 0,
             "price": r["retail_price"]}
        sims.append(attribute_similarity(spec, b))
    top3 = float(np.mean(sorted(sims, reverse=True)[:3]))
    attr_score = float(np.clip((1 - top3) * 100 / 0.8, 0, 100))  # 20% similarity or less -> fully distinct
    vis_score = float("nan")
    if es is not None and embedding is not None:
        vis_score = differentiation_score(embedding, es, products, group="Competitor")["score"]
    score = attr_score if np.isnan(vis_score) else 0.6 * attr_score + 0.4 * vis_score
    return {"score": float(score), "attribute_score": attr_score, "visual_score": vis_score, "top3_attribute_similarity": top3}


# --------------------------------------------------------------------------------------
# Demand assessment
# --------------------------------------------------------------------------------------
def seasonal_index(sales: pd.DataFrame) -> pd.Series:
    """Calendar-month demand index (mean daily portfolio units by month / overall mean), indexed 1-12."""
    d = sales.groupby("date", as_index=False)["units_sold"].sum()
    d["month"] = pd.to_datetime(d["date"]).dt.month
    m = d.groupby("month")["units_sold"].mean()
    idx = (m / d["units_sold"].mean()).reindex(range(1, 13))
    return idx.fillna(1.0)


def market_size(comp: pd.DataFrame, sales: pd.DataFrame, settings: dict) -> float:
    cfg = settings["market"]["addressable_monthly_units"]
    if cfg:
        return float(cfg)
    shop = float(sales["units_sold"].sum() / max(1, sales["date"].nunique()) * DAYS_PER_MONTH)
    return float(comp["estimated_monthly_sales"].fillna(0).sum() + shop)


def demand_assessment(spec: dict[str, Any], comp_table: pd.DataFrame, prefs: pd.DataFrame, sales: pd.DataFrame, shop_products: pd.DataFrame,
                      predictor: ColdStartPredictor | None, embedding: np.ndarray | None, settings: dict,
                      basis: str = "model") -> dict[str, Any]:
    """Low / base / high steady-state monthly unit demand with provenance.

    ``basis='model'`` uses the cold-start model (images used only if an embedding is supplied);
    ``basis='user'`` uses the user's estimate (+/-30% range, an explicit assumption).
    """
    sales_hist = sales
    catalogue = pd.concat([
        shop_products[["product_id", "product_type", "list_price"]].rename(columns={"list_price": "price"}),
        comp_table[["product_id", "product_type", "retail_price"]].rename(columns={"retail_price": "price"}),
    ], ignore_index=True)
    out: dict[str, Any] = {"basis": basis, "provenance": [], "warnings": []}
    user_est = spec.get("user_estimated_monthly_sales")
    user_est = float(user_est) if user_est not in (None, "") and pd.notna(user_est) and float(user_est) > 0 else None
    model_est = None
    if predictor is not None and predictor.ready:
        s2 = {**spec, "windproof": int(spec.get("windproof", 0))}
        model_est = predictor.estimate(s2, catalogue, prefs, embedding)
        out["model"] = model_est
    if basis == "model" and model_est is None:
        if user_est is None:
            out.update(available=False, base=float("nan"), low=float("nan"), high=float("nan"))
            out["warnings"].append("No demand estimate available: train the cold-start model (Research and Model Evaluation) or enter your own monthly sales estimate.")
            return out
        basis = "user"
        out["basis"] = "user"
        out["warnings"].append("Cold-start model unavailable - using your own estimate.")
    if basis == "user":
        if user_est is None:
            out.update(available=False, base=float("nan"), low=float("nan"), high=float("nan"))
            out["warnings"].append("Enter an estimated monthly sales figure to use the user-estimate basis.")
            return out
        base, low, high = user_est, user_est * 0.7, user_est * 1.3
        out["provenance"].append("Base demand: user-entered assumption (range = base x 0.7 to x 1.3, an assumed band)")
    else:
        base, low, high = model_est["base"], model_est["low"], model_est["high"]
        src = "image + market features" if model_est["used_image"] else "market features (no image supplied)"
        out["provenance"].append(f"Base demand: model-generated estimate ({model_est['algo']}, {src}; trained on synthetic pool, leave-one-product-out WAPE {model_est['lopo_wape']:.0f}%)")
        out["provenance"].append(f"Low/high: 20th-80th percentile of leave-one-product-out errors ({low:.0f}-{high:.0f} units/month)")
    size = market_size(comp_table, sales_hist, settings)
    cap = float(settings["market"]["max_achievable_share"]) * size
    capped = False
    if high > cap:
        high = cap
        capped = True
    if base > cap:
        base, capped = cap, True
    low = min(low, base)
    out.update(available=True, base=float(base), low=float(low), high=float(high), market_size=size, cap_units=cap, cap_applied=capped,
               user_estimate=user_est, seasonal_index=seasonal_index(sales_hist).to_dict())
    out["provenance"].append(f"Market-share cap: {settings['market']['max_achievable_share']:.0%} of an addressable {size:,.0f} units/month = {cap:,.0f}" + (" (applied)" if capped else " (not binding)"))
    if user_est is not None and model_est is not None:
        out["provenance"].append(f"For comparison - {'model estimate' if basis == 'user' else 'your estimate'}: {(model_est['base'] if basis == 'user' else user_est):,.0f} units/month")
    if comp_table["synthetic_flag"].mean() > 0.5:
        out["warnings"].append("Competitor and customer data are SYNTHETIC; treat this as a method demonstration, not market research.")
    return out
