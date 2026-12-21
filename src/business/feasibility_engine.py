"""Transparent financial analysis and a rule-based feasibility recommendation for a new umbrella brand.

Definitions (to avoid double counting)
--------------------------------------
* **Landed unit cost**       = production/procurement + packaging + transportation + other variable cost.
* **Variable cost per unit** = landed unit cost + marketing cost per unit + storage cost per unit.
* **Contribution per unit**  = selling price - variable cost per unit.
* **Gross margin %**         = (price - landed unit cost) / price x 100.           (production economics only)
* **Contribution margin %**  = contribution per unit / price x 100.                (includes variable selling costs)
* **Gross profit**           = revenue - COGS, where COGS = units x landed unit cost.
* **Net operating profit**   = gross profit - variable selling costs - fixed launch cost - marketing campaign budget
                               - other fixed operating expenses.
* **Break-even quantity**    = total fixed costs / contribution per unit (only when contribution > 0).
* **ROI %**                  = net operating profit / initial investment x 100.
* **Investment recovery**    = first month in which cumulative contribution >= initial investment.

``initial_investment`` is the capital committed up front (it funds the fixed launch cost, campaign budget and
opening inventory). It is used only as the ROI / payback base and is **not** subtracted again from profit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RECOMMEND, CAUTION, NOT_REC, INSUFFICIENT = "Launch Recommended", "Launch with Caution", "Not Recommended Under Current Assumptions", "Insufficient Evidence"


# --------------------------------------------------------------------------------------
# Core formulas (pure functions - unit tested)
# --------------------------------------------------------------------------------------
def landed_unit_cost(production: float, packaging: float, transportation: float, other_variable: float = 0.0) -> float:
    return float(production + packaging + transportation + other_variable)


def variable_cost_per_unit(landed: float, marketing_per_unit: float = 0.0, storage_per_unit: float = 0.0) -> float:
    return float(landed + marketing_per_unit + storage_per_unit)


def contribution_per_unit(price: float, variable_cost: float) -> float:
    return float(price - variable_cost)


def gross_margin_pct(price: float, landed: float) -> float:
    return float((price - landed) / price * 100) if price > 0 else float("nan")


def contribution_margin_pct(price: float, variable_cost: float) -> float:
    return float((price - variable_cost) / price * 100) if price > 0 else float("nan")


def break_even_quantity(fixed_costs: float, contribution: float) -> float | None:
    """Units needed to cover fixed costs; ``None`` when contribution per unit is not positive."""
    if contribution is None or contribution <= 0:
        return None
    return float(fixed_costs / contribution)


def revenue(units: float, price: float) -> float:
    return float(units * price)


def gross_profit(rev: float, cogs: float) -> float:
    return float(rev - cogs)


def net_operating_profit(gross: float, fixed_launch: float, other_opex: float = 0.0) -> float:
    return float(gross - fixed_launch - other_opex)


def roi_pct(net_profit: float, initial_investment: float) -> float | None:
    return float(net_profit / initial_investment * 100) if initial_investment and initial_investment > 0 else None


@dataclass
class FinancialInputs:
    price: float
    production_cost: float
    packaging_cost: float = 0.0
    transportation_cost: float = 0.0
    other_variable_cost: float = 0.0
    marketing_cost_per_unit: float = 0.0
    storage_cost_per_unit: float = 0.0
    fixed_launch_cost: float = 0.0
    marketing_budget: float = 0.0
    other_fixed_opex_per_month: float = 0.0
    initial_investment: float = 0.0
    horizon_months: int = 12

    @classmethod
    def from_spec(cls, spec: dict[str, Any], default_horizon: int = 12) -> "FinancialInputs":
        g = lambda k, d=0.0: float(spec.get(k) if spec.get(k) not in (None, "") and pd.notna(spec.get(k)) else d)  # noqa: E731
        return cls(price=g("price"), production_cost=g("production_cost"), packaging_cost=g("packaging_cost"), transportation_cost=g("transportation_cost"),
                   other_variable_cost=g("other_variable_cost"), marketing_cost_per_unit=g("marketing_cost_per_unit"),
                   storage_cost_per_unit=g("storage_cost_per_unit"), fixed_launch_cost=g("fixed_launch_cost"), marketing_budget=g("marketing_budget"),
                   other_fixed_opex_per_month=g("other_fixed_opex_per_month"), initial_investment=g("initial_investment"),
                   horizon_months=int(spec.get("horizon_months") or default_horizon))

    def landed(self, cost_mult: float = 1.0) -> float:
        return landed_unit_cost(self.production_cost, self.packaging_cost, self.transportation_cost, self.other_variable_cost) * cost_mult

    def variable(self, cost_mult: float = 1.0) -> float:
        return variable_cost_per_unit(self.landed(cost_mult), self.marketing_cost_per_unit * cost_mult, self.storage_cost_per_unit * cost_mult)

    def fixed_total(self) -> float:
        return self.fixed_launch_cost + self.marketing_budget + self.other_fixed_opex_per_month * self.horizon_months


def unit_economics(fin: FinancialInputs, price_mult: float = 1.0, cost_mult: float = 1.0) -> dict[str, float | None]:
    price = fin.price * price_mult
    landed, var = fin.landed(cost_mult), fin.variable(cost_mult)
    contrib = contribution_per_unit(price, var)
    return {"price": price, "landed_unit_cost": landed, "variable_cost_per_unit": var, "contribution_per_unit": contrib,
            "gross_margin_pct": gross_margin_pct(price, landed), "contribution_margin_pct": contribution_margin_pct(price, var),
            "fixed_costs_total": fin.fixed_total(), "break_even_units": break_even_quantity(fin.fixed_total(), contrib)}


def launch_month_number(launch: str | None) -> int:
    """Calendar month (1-12) from 'YYYY-MM' / 'YYYY-MM-DD' / month number; defaults to January."""
    if launch in (None, ""):
        return 1
    try:
        return int(pd.Timestamp(str(launch)).month)
    except (ValueError, TypeError):
        try:
            return int(launch) if 1 <= int(launch) <= 12 else 1
        except (ValueError, TypeError):
            return 1


def monthly_unit_path(base_monthly: float, seasonal: dict[int, float], launch_month: int, n_months: int, ramp: list[float],
                      sales_mult: float = 1.0, delay: int = 0) -> np.ndarray:
    """Units per month: base x calendar seasonal index x ramp-up factor x scenario multiplier (zero during any launch delay)."""
    out = []
    for m in range(n_months):
        cal = (launch_month - 1 + m) % 12 + 1
        k = m - delay
        ramp_f = 0.0 if k < 0 else ramp[min(k, len(ramp) - 1)]
        out.append(base_monthly * float(seasonal.get(cal, 1.0)) * ramp_f * sales_mult)
    return np.array(out)


def run_scenario(fin: FinancialInputs, units: np.ndarray, price_mult: float = 1.0, cost_mult: float = 1.0) -> dict[str, Any]:
    ue = unit_economics(fin, price_mult, cost_mult)
    total_units = float(units.sum())
    rev = revenue(total_units, ue["price"])
    cogs = total_units * ue["landed_unit_cost"]
    gp = gross_profit(rev, cogs)
    var_selling = total_units * (ue["variable_cost_per_unit"] - ue["landed_unit_cost"])
    fixed = fin.fixed_total()
    opex = var_selling + fixed
    net = net_operating_profit(gp, fixed, var_selling)
    roi = roi_pct(net, fin.initial_investment)
    n = len(units)
    month_contrib = units * ue["contribution_per_unit"]
    cum_contrib = np.cumsum(month_contrib)
    monthly_fixed = np.zeros(n)
    if n:
        monthly_fixed[0] += fin.fixed_launch_cost + fin.marketing_budget
        monthly_fixed += fin.other_fixed_opex_per_month
    cum_net = np.cumsum(month_contrib - monthly_fixed)
    pb = next((i + 1 for i, v in enumerate(cum_contrib) if v >= fin.initial_investment > 0), None)
    be_month = next((i + 1 for i, v in enumerate(cum_net) if v >= 0), None)
    return {
        "units": total_units, "revenue": rev, "cogs": cogs, "gross_profit": gp, "variable_selling_costs": var_selling, "variable_costs_total": cogs + var_selling,
        "operating_expenses": opex, "fixed_costs": fixed, "net_profit": net, "roi_pct": roi, "payback_months": pb, "break_even_month": be_month,
        "break_even_units": ue["break_even_units"], "contribution_per_unit": ue["contribution_per_unit"], "gross_margin_pct": ue["gross_margin_pct"],
        "contribution_margin_pct": ue["contribution_margin_pct"], "price": ue["price"], "landed_unit_cost": ue["landed_unit_cost"],
        "variable_cost_per_unit": ue["variable_cost_per_unit"],
        "monthly": pd.DataFrame({"month": np.arange(1, n + 1), "units": units, "revenue": units * ue["price"], "contribution": month_contrib,
                                 "cumulative_contribution": cum_contrib, "cumulative_net_profit": cum_net}),
    }


def scenario_analysis(fin: FinancialInputs, base_monthly: float, seasonal: dict[int, float], launch_month: int, settings: dict,
                      demand_low: float | None = None, demand_high: float | None = None, cap: float | None = None) -> dict[str, dict[str, Any]]:
    """Conservative / base / optimistic outcomes.

    * conservative volume = min(base x sales_multiplier, demand low band), higher costs, slower ramp-up
    * base volume         = base demand estimate
    * optimistic volume   = max(base x sales_multiplier, demand high band) (never above the market-share cap)
    """
    cfg = settings["feasibility"]["scenarios"]
    ramp = settings["market"]["ramp_up"]
    out = {}
    for name in ("conservative", "base", "optimistic"):
        sc = cfg[name]
        vol = base_monthly * (sc["sales_multiplier"] if name != "base" else 1.0)
        if name == "conservative" and demand_low is not None:
            vol = min(vol, demand_low)
        if name == "optimistic":
            if demand_high is not None:
                vol = max(vol, demand_high)
            if cap:
                vol = max(min(vol, cap), base_monthly)
        units = monthly_unit_path(vol, seasonal, launch_month, fin.horizon_months, ramp, 1.0, int(sc["ramp_delay_months"]))
        res = run_scenario(fin, units, sc["price_multiplier"], sc["cost_multiplier"])
        res["assumptions"] = {"steady_state_units_per_month": float(vol), **{k: sc[k] for k in ("sales_multiplier", "cost_multiplier", "price_multiplier", "ramp_delay_months")}}
        out[name] = res
    return out


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------
def _lin(x: float, bad: float, good: float) -> float:
    """Map x linearly to 0 (at ``bad``) .. 100 (at ``good``), clipped. Works for either direction."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    if good == bad:
        return 100.0
    return float(np.clip((x - bad) / (good - bad) * 100, 0, 100))


@dataclass
class Factor:
    key: str
    label: str
    value: str
    score: float
    weight: float
    rating: str
    explanation: str

    @property
    def contribution(self) -> float:
        return self.score * self.weight


def _rating(score: float) -> str:
    return "Strong" if score >= 70 else ("Moderate" if score >= 40 else "Weak")


def data_reliability(spec: dict[str, Any], comp_table: pd.DataFrame, sales_synthetic: bool, demand: dict[str, Any], min_competitors: int) -> dict[str, Any]:
    parts: dict[str, float] = {}
    notes: list[str] = []
    parts["sales_history"] = 15.0 if sales_synthetic else 90.0
    notes.append("Sales history is SYNTHETIC" if sales_synthetic else "Sales history is observed")
    if comp_table.empty:
        parts["competitor_data"] = 0.0
        notes.append("No competitor records")
    else:
        fresh = (comp_table["freshness"] == "Fresh") if "freshness" in comp_table else pd.Series(True, index=comp_table.index)
        real = comp_table["synthetic_flag"] == 0
        score = 100 * float((fresh & real).mean())
        score = max(score, 15.0 * float(comp_table["synthetic_flag"].mean()))
        if len(comp_table) < min_competitors:
            score *= 0.5
            notes.append(f"Only {len(comp_table)} competitor records (< {min_competitors})")
        parts["competitor_data"] = score
        notes.append(f"{int((comp_table['synthetic_flag'] == 1).sum())}/{len(comp_table)} competitor records are synthetic; {int((comp_table['freshness'] != 'Fresh').sum()) if 'freshness' in comp_table else 0} stale/unknown")
    basis = demand.get("basis")
    parts["demand_estimate"] = 20.0 if basis == "model" else (45.0 if basis == "user" else 0.0)
    notes.append("Demand is a model-generated estimate trained on synthetic data" if basis == "model" else "Demand is a user-entered assumption")
    parts["cost_inputs"] = 60.0
    notes.append("Cost inputs are user-entered assumptions (not verified against supplier quotes)")
    parts["customer_preferences"] = 20.0
    notes.append("Customer preference data is synthetic")
    score = float(np.mean(list(parts.values())))
    return {"score": score, "components": parts, "notes": notes}


def evaluate(spec: dict[str, Any], demand: dict[str, Any], comp_table: pd.DataFrame, price_pos: dict[str, Any], intensity: dict[str, Any],
             differentiation: dict[str, Any], pref_alignment_score: float, market_unit_sales: pd.Series, seasonal: dict[int, float],
             settings: dict, sales_synthetic: bool = True) -> dict[str, Any]:
    """Run the full rule-based feasibility assessment and return a JSON-serialisable result."""
    fcfg = settings["feasibility"]
    th, w = fcfg["thresholds"], fcfg["weights"]
    fin = FinancialInputs.from_spec(spec, fcfg["horizon_months"])
    launch_month = launch_month_number(spec.get("launch_month"))
    missing: list[str] = []
    if fin.price <= 0:
        missing.append("selling price")
    if fin.production_cost <= 0:
        missing.append("production/procurement cost")
    if fin.initial_investment <= 0:
        missing.append("initial investment")
    if not demand.get("available", False):
        missing.append("demand estimate")
    if comp_table.empty or len(comp_table) < settings["market"]["min_competitor_records"]:
        missing.append(f"at least {settings['market']['min_competitor_records']} competitor records")
    result: dict[str, Any] = {"spec_name": spec.get("product_name"), "missing_inputs": missing, "thresholds": th, "weights": w,
                              "financial_inputs": fin.__dict__.copy(), "demand": {k: v for k, v in demand.items() if k != "model"},
                              "provenance": demand.get("provenance", [])}
    if "demand" in result and demand.get("model"):
        result["demand"]["model_summary"] = {k: demand["model"][k] for k in ("feature_set", "algo", "base", "low", "high", "used_image", "lopo_wape")}
    if fin.price <= 0 or fin.production_cost <= 0 or not demand.get("available", False):
        result.update(recommendation=INSUFFICIENT, provisional_recommendation=None, evidence_status="Insufficient evidence", overall_score=None, factors=[],
                      reasons=["Required inputs are missing: " + ", ".join(missing) + ". No recommendation is given."], scenarios={}, red_flags=[], amber_flags=[], unit_economics={})
        return result

    base_m = demand["base"]
    sc = scenario_analysis(fin, base_m, seasonal, launch_month, settings, demand.get("low"), demand.get("high"), demand.get("cap_units"))
    base, cons, opt = sc["base"], sc["conservative"], sc["optimistic"]
    ue = unit_economics(fin)
    result["unit_economics"] = ue

    factors: list[Factor] = []
    # 1 demand potential: percentile of estimated monthly units within market + shop product volumes
    pool = market_unit_sales.dropna()
    pct = float((pool <= base_m).mean() * 100) if len(pool) else 50.0
    factors.append(Factor("demand_potential", "Demand potential", f"{base_m:,.0f} units/month (percentile {pct:.0f} of market products)", pct, w["demand_potential"], _rating(pct),
                          "Estimated steady-state monthly demand ranked against monthly volumes of all shop and competitor products."))
    # 2 competitor intensity (lower is better)
    if intensity.get("available"):
        s = 100 - intensity["index"]
        factors.append(Factor("competitor_intensity", "Competitor intensity", f"index {intensity['index']:.0f}/100; {intensity['same_type_competitors']} same-type competitors, "
                                                                          f"{intensity['same_type_sales_share']:.0%} of competitor sales", s, w["competitor_intensity"], _rating(s),
                              "Intensity index combines the number, sales share and ratings of same-type competitors (lower intensity scores higher)."))
    else:
        factors.append(Factor("competitor_intensity", "Competitor intensity", "n/a", 0, w["competitor_intensity"], "Weak", "No competitor data."))
    # 3 price competitiveness
    if price_pos.get("available"):
        r = price_pos["ratio_to_median"]
        s_ratio = _lin(r, 1.55, 0.95)
        s = s_ratio
        factors.append(Factor("price_competitiveness", "Price competitiveness", f"{fin.price:.2f} vs median {price_pos['median_competitor_price']:.2f} ({price_pos['premium_pct']:+.0f}%, {price_pos['label']})",
                              s, w["price_competitiveness"], _rating(s), f"Compares the proposed price with {price_pos['scope']} (full marks at <=0.95x median, zero at >=1.55x)."))
    else:
        factors.append(Factor("price_competitiveness", "Price competitiveness", "n/a", 0, w["price_competitiveness"], "Weak", "No competitor prices."))
    # 4 differentiation (combined with customer preference fit)
    dif = differentiation.get("score")
    dscore = float(dif) if dif is not None and not math.isnan(dif) else 0.0
    fit = float(np.clip(pref_alignment_score / 0.6, 0, 1) * 100)
    s = 0.6 * dscore + 0.4 * fit
    vs_ = differentiation.get("visual_score")
    vis_txt = "attributes + visual" if (vs_ is not None and not math.isnan(vs_)) else "attributes only (no image)"
    factors.append(Factor("differentiation", "Product differentiation & preference fit", f"distinctness {dscore:.0f}/100 ({vis_txt}); customer preference fit {fit:.0f}/100", s,
                          w["differentiation"], _rating(s), "60% distinctness from the nearest competitors, 40% alignment with customer-segment preferences."))
    # 5 contribution margin
    cm = ue["contribution_margin_pct"]
    s = _lin(cm, 10, 45)
    factors.append(Factor("contribution_margin", "Contribution margin", f"{cm:.1f}% (gross margin {ue['gross_margin_pct']:.1f}%)", s, w["contribution_margin"], _rating(s),
                          "Contribution margin after all variable costs: 0 points at 10%, full marks at 45%."))
    # 6 break-even
    be = base["break_even_units"]
    if be is None:
        s, txt = 0.0, "not achievable (contribution per unit <= 0)"
    else:
        ratio = be / max(base["units"], 1e-9)
        s = _lin(ratio, 1.0, 0.3)
        txt = f"{be:,.0f} units = {ratio:.0%} of base-scenario {fin.horizon_months}-month sales ({base['units']:,.0f})"
    factors.append(Factor("break_even", "Break-even feasibility", txt, s, w["break_even"], _rating(s), "Break-even quantity relative to expected unit sales over the horizon (full marks at <=30%, zero at >=100%)."))
    # 7 investment recovery
    pb = base["payback_months"]
    s = 0.0 if pb is None else _lin(pb, fin.horizon_months, 6)
    factors.append(Factor("investment", "Investment requirement & recovery", f"initial investment {fin.initial_investment:,.0f}; payback " + (f"{pb} months" if pb else "not within horizon"),
                          s, w["investment"], _rating(s), "Months until cumulative contribution repays the initial investment (full marks <= 6 months, zero at the horizon)."))
    # 8 risk exposure
    inv = max(fin.initial_investment, 1.0)
    loss = max(0.0, -cons["net_profit"]) / inv
    s = float(np.clip((1 - loss / 0.5) * 100, 0, 100))
    factors.append(Factor("risk_exposure", "Risk exposure", f"conservative-scenario net profit {cons['net_profit']:,.0f} ({'loss of ' + format(loss, '.0%') + ' of investment' if loss > 0 else 'no loss'})",
                          s, w["risk_exposure"], _rating(s), "Downside: loss in the conservative scenario relative to the initial investment (zero points at a 50% loss)."))
    # 9 data reliability
    rel = data_reliability(spec, comp_table, sales_synthetic, demand, settings["market"]["min_competitor_records"])
    factors.append(Factor("data_reliability", "Data reliability", f"{rel['score']:.0f}/100", rel["score"], w["data_reliability"], _rating(rel["score"]),
                          "Share of inputs that are observed, fresh and sourced (synthetic data and unverified assumptions lower this)."))

    tw = sum(f.weight for f in factors) or 1.0
    overall = float(sum(f.contribution for f in factors) / tw)

    red, amber = [], []
    if ue["contribution_per_unit"] <= 0:
        red.append("Contribution per unit is not positive - every sale loses money before fixed costs.")
    if base["net_profit"] < 0:
        red.append(f"Base-scenario net operating profit is negative ({base['net_profit']:,.0f}).")
    if ue["gross_margin_pct"] < th["min_gross_margin_pct"]:
        amber.append(f"Gross margin {ue['gross_margin_pct']:.1f}% is below the {th['min_gross_margin_pct']:.0f}% threshold.")
    if cm < th["min_contribution_margin_pct"]:
        amber.append(f"Contribution margin {cm:.1f}% is below the {th['min_contribution_margin_pct']:.0f}% threshold.")
    if be is not None and be / max(base["units"], 1e-9) > th["max_break_even_share_of_base_sales"]:
        amber.append(f"Break-even needs {be / max(base['units'], 1e-9):.0%} of expected sales (limit {th['max_break_even_share_of_base_sales']:.0%}).")
    if pb is None or pb > th["max_investment_payback_months"]:
        amber.append("Investment is not recovered within " + str(th["max_investment_payback_months"]) + " months in the base scenario.")
    if loss > 0.25:
        amber.append(f"Conservative scenario loses {loss:.0%} of the initial investment.")
    if rel["score"] < th["min_reliability_for_confident"]:
        amber.append(f"Data reliability {rel['score']:.0f}/100 is below {th['min_reliability_for_confident']:.0f}: evidence is weak (synthetic data / unverified assumptions).")

    if red:
        outcome = NOT_REC
    elif overall >= th["recommend_score"] and not [a for a in amber if "reliability" not in a]:
        outcome = RECOMMEND
    elif overall >= th["caution_score"]:
        outcome = CAUTION
    else:
        outcome = NOT_REC
    evidence = "Sufficient inputs; low data reliability" if rel["score"] < th["min_reliability_for_confident"] else "Sufficient inputs"
    if missing:
        evidence = "Insufficient evidence: missing " + ", ".join(missing)
    final = INSUFFICIENT if missing else outcome

    pos = sorted(factors, key=lambda f: -f.contribution)[:2]
    neg = sorted(factors, key=lambda f: f.score)[:2]
    reasons = [f"Overall weighted score {overall:.0f}/100 (recommend >= {th['recommend_score']:.0f}, caution >= {th['caution_score']:.0f})."]
    reasons += [f"Strength - {f.label}: {f.value}." for f in pos if f.score >= 50]
    reasons += [f"Weakness - {f.label}: {f.value}." for f in neg if f.score < 50]
    reasons += red + amber
    if missing:
        reasons.insert(0, "Important inputs are missing (" + ", ".join(missing) + "), so the outcome below is only provisional.")
    result.update(
        recommendation=final, provisional_recommendation=outcome if missing else None, evidence_status=evidence, overall_score=overall,
        factors=[{**f.__dict__, "contribution": f.contribution} for f in factors], reasons=reasons, red_flags=red, amber_flags=amber,
        reliability=rel, scenarios={k: {kk: vv for kk, vv in v.items() if kk != "monthly"} for k, v in sc.items()},
        scenario_monthly={k: v["monthly"].to_dict(orient="records") for k, v in sc.items()}, launch_month=launch_month,
    )
    return result
