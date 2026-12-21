"""Deterministic business logic: inventory, supplier analysis, unit economics, scenarios, feasibility rules."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.business import feasibility_engine as fe
from src.business import inventory_engine as ie
from src.business import market_engine as me
from src.business import supplier_engine as se


# ------------------------------------------------------------------ inventory
def _inp(**kw):
    base = dict(product_id="P", forecast=np.full(30, 10.0), sigma=np.full(30, 3.0), on_hand=50.0, on_order=0.0, reorder_level=40.0, storage_capacity=2000.0,
                lead_time_days=5, moq=20, unit_price=8.0, budget=10_000.0, service_level=0.95, coverage_days=14)
    base.update(kw)
    return ie.InventoryInputs(**base)


def test_inventory_order_covers_target_and_respects_moq():
    r = ie.recommend(_inp())
    # target = (5+14) days * 10 + safety stock; position 50 -> big requirement
    assert r.order_needed and r.order_qty >= 20 and r.target_stock > 190
    assert r.order_qty >= r.net_requirement - 1e-9
    assert r.order_cost == pytest.approx(r.order_qty * 8.0)
    z = 1.645
    assert r.safety_stock == pytest.approx(z * 3.0 * np.sqrt(19), rel=0.01)


def test_inventory_no_order_when_overstocked():
    r = ie.recommend(_inp(on_hand=1000.0))
    assert not r.order_needed and r.order_qty == 0
    assert any("no additional purchase" in e.lower() for e in r.explanation)


def test_inventory_moq_lifts_small_requirements():
    r = ie.recommend(_inp(on_hand=205.0, moq=100))
    assert r.order_qty == 0 or r.order_qty >= 100


def test_inventory_budget_and_capacity_constraints():
    r = ie.recommend(_inp(budget=80.0))  # affords 10 units, below MOQ 20 -> cannot order
    assert r.order_qty == 0 and r.constraints
    r2 = ie.recommend(_inp(budget=400.0, moq=10))
    assert r2.order_qty <= 50 and any("Budget" in c for c in r2.constraints)
    r3 = ie.recommend(_inp(storage_capacity=120.0, moq=10))
    assert r3.order_qty <= 120 and any("Storage" in c for c in r3.constraints)


def test_inventory_risk_flags():
    assert ie.recommend(_inp(on_hand=10.0, lead_time_days=7)).shortage_risk == "High"
    assert ie.recommend(_inp(on_hand=900.0)).shortage_risk == "Low"
    assert ie.recommend(_inp(on_hand=900.0, forecast=np.full(30, 5.0))).overstock_risk in ("Medium", "High")


def test_inventory_higher_service_level_means_more_safety_stock():
    lo, hi = ie.recommend(_inp(service_level=0.80)), ie.recommend(_inp(service_level=0.99))
    assert hi.safety_stock > lo.safety_stock and hi.order_qty >= lo.order_qty


def test_portfolio_plan_respects_total_budget():
    inputs = [_inp(product_id=f"P{i}", on_hand=20.0 + 15 * i) for i in range(4)]
    plan = ie.portfolio_plan(inputs, 600.0)
    assert plan["order_cost"].sum() <= 600.0 + 1e-9
    assert plan.iloc[0]["days_of_cover_now"] <= plan.iloc[-1]["days_of_cover_now"]  # most urgent served first


# ------------------------------------------------------------------ supplier
def _prices():
    dates = pd.date_range("2025-01-01", periods=20, freq="7D")
    rows = []
    for sid, name, base in (("S1", "Cheap", 0.0), ("S2", "Dear", 2.0)):
        for i, d in enumerate(dates):
            rows.append({"date": d.strftime("%Y-%m-%d"), "supplier_id": sid, "supplier_name": name, "product_id": "P", "wholesale_price": 10 + base + i * 0.1,
                         "minimum_order_quantity": 24, "delivery_lead_time": 4 if sid == "S1" else 7, "supplier_reliability": 0.9 if sid == "S1" else 0.95})
    return pd.DataFrame(rows)


def test_price_position_labels():
    p = _prices()
    low = p.copy()
    low.loc[(low.supplier_id == "S1") & (low.date == low.date.max()), "wholesale_price"] = 5.0
    assert se.price_position(low, "P")["label"] == "Favourable"
    high = p.copy()
    high.loc[(high.supplier_id == "S1") & (high.date == high.date.max()), "wholesale_price"] = 25.0
    high.loc[(high.supplier_id == "S2") & (high.date == high.date.max()), "wholesale_price"] = 26.0
    pos = se.price_position(high, "P")
    assert pos["label"] == "Unfavourable" and pos["percentile"] >= 75
    assert "not a forecast" in pos["explanation"]
    assert not se.price_position(p, "ZZZ")["available"]


def test_supplier_scorecard_prefers_cheaper_faster():
    st_ = se.supplier_stats(_prices(), "P")
    sc = se.scorecard(st_, 0.55, 0.30, 0.15)
    assert sc.iloc[0]["supplier_name"] == "Cheap" and sc["score"].between(0, 100).all()


# ------------------------------------------------------------------ unit economics
def test_formulas():
    landed = fe.landed_unit_cost(6.0, 1.0, 1.0, 0.5)
    assert landed == pytest.approx(8.5)
    var = fe.variable_cost_per_unit(landed, 1.0, 0.5)
    assert var == pytest.approx(10.0)
    contrib = fe.contribution_per_unit(17.0, var)
    assert contrib == pytest.approx(7.0)
    assert fe.gross_margin_pct(17.0, landed) == pytest.approx(50.0)
    assert fe.contribution_margin_pct(17.0, var) == pytest.approx(100 * 7 / 17)
    assert fe.break_even_quantity(7000.0, contrib) == pytest.approx(1000.0)
    assert fe.roi_pct(5500.0, 11000.0) == pytest.approx(50.0)
    assert fe.net_operating_profit(20000.0, 4000.0, 1000.0) == pytest.approx(15000.0)
    assert fe.revenue(100, 17.0) == 1700 and fe.gross_profit(1700, 850) == 850


def test_break_even_only_when_contribution_positive():
    assert fe.break_even_quantity(5000.0, 0.0) is None
    assert fe.break_even_quantity(5000.0, -2.0) is None
    ue = fe.unit_economics(fe.FinancialInputs(price=10, production_cost=12, fixed_launch_cost=1000))
    assert ue["break_even_units"] is None and ue["contribution_per_unit"] < 0


def test_roi_undefined_without_investment():
    assert fe.roi_pct(100.0, 0.0) is None


def _fin(**kw):
    d = dict(price=17.0, production_cost=6.8, packaging_cost=0.7, transportation_cost=0.8, other_variable_cost=0.2, marketing_cost_per_unit=1.0,
             storage_cost_per_unit=0.3, fixed_launch_cost=4000.0, marketing_budget=3000.0, initial_investment=11000.0, horizon_months=12)
    d.update(kw)
    return fe.FinancialInputs(**d)


def test_scenarios_are_ordered(settings):
    seasonal = {m: 1.0 for m in range(1, 13)}
    sc = fe.scenario_analysis(_fin(), 250.0, seasonal, 3, settings)
    c, b, o = sc["conservative"], sc["base"], sc["optimistic"]
    assert c["units"] < b["units"] < o["units"]
    assert c["net_profit"] < b["net_profit"] < o["net_profit"]
    assert b["revenue"] == pytest.approx(b["units"] * 17.0, rel=1e-6)
    assert set(sc["base"]["monthly"].columns) >= {"month", "units", "cumulative_net_profit"}
    assert b["roi_pct"] == pytest.approx(100 * b["net_profit"] / 11000.0, rel=1e-6)


def test_ramp_up_reduces_early_sales(settings):
    seasonal = {m: 1.0 for m in range(1, 13)}
    sc = fe.scenario_analysis(_fin(), 300.0, seasonal, 1, settings)["base"]["monthly"]
    assert sc["units"].iloc[0] < sc["units"].iloc[-1]


# ------------------------------------------------------------------ feasibility rules
@pytest.fixture()
def market(bundle, settings):
    prods = bundle["products"]
    ct = me.competitor_table(bundle["competitor_market"], prods, as_of="2026-12-14", stale_after_days=180)
    seasonal = {m: 1.0 for m in range(1, 13)}
    pool = pd.Series(np.linspace(40, 400, 20))
    return ct, seasonal, pool


def _evaluate(spec_over, demand_over, settings, market, price=17.0):
    ct, seasonal, pool = market
    spec = dict(product_name="T", price=price, production_cost=6.8, packaging_cost=0.7, transportation_cost=0.8, other_variable_cost=0.2, marketing_cost_per_unit=1.0,
                storage_cost_per_unit=0.3, fixed_launch_cost=4000.0, marketing_budget=3000.0, initial_investment=11000.0, horizon_months=12, launch_month="2027-03")
    spec.update(spec_over)
    demand = dict(available=True, base=260.0, low=180.0, high=380.0, basis="user", provenance=["test"], warnings=[], cap_units=520.0, cap_applied=False, market_size=3000.0)
    demand.update(demand_over)
    pp = me.price_positioning(float(spec["price"]), ct, None)
    inten = me.competitor_intensity({"product_type": "Compact Folding"}, ct)
    dif = {"score": 60.0, "attribute_score": 60.0, "visual_score": None, "top3_attribute_similarity": 0.5}
    return fe.evaluate(spec, demand, ct, pp, inten, dif, 75.0, pool, seasonal, settings, True)


def test_launch_recommended_for_strong_case(settings, market):
    s = copy.deepcopy(settings)
    s["feasibility"]["thresholds"]["min_reliability_for_confident"] = 0.0
    r = _evaluate({}, {"base": 400.0, "low": 300.0, "high": 520.0, "cap_units": 800.0}, s, market, price=19.0)
    assert r["recommendation"] == fe.RECOMMEND and r["overall_score"] >= s["feasibility"]["thresholds"]["recommend_score"]


def test_not_recommended_when_losing_money(settings, market):
    r = _evaluate({"production_cost": 15.0}, {}, settings, market)  # contribution negative
    assert r["recommendation"] == fe.NOT_REC
    assert any("Contribution per unit is not positive" in x for x in r["red_flags"])
    assert r["unit_economics"]["break_even_units"] is None


def test_caution_in_the_middle(settings, market):
    r = _evaluate({"production_cost": 9.5, "fixed_launch_cost": 9000.0, "initial_investment": 14000.0}, {"base": 150.0, "low": 100.0, "high": 220.0}, settings, market)
    assert r["recommendation"] in (fe.CAUTION, fe.NOT_REC)


def test_insufficient_evidence_when_inputs_missing(settings, market):
    r = _evaluate({}, {"available": False, "base": None, "low": None, "high": None}, settings, market)
    assert r["recommendation"] == fe.INSUFFICIENT and r["overall_score"] is None
    assert "demand estimate" in r["missing_inputs"]
    r2 = _evaluate({"initial_investment": 0.0}, {}, settings, market)
    assert "initial investment" in r2["missing_inputs"] and r2["recommendation"] == fe.INSUFFICIENT
    assert r2.get("provisional_recommendation") in (fe.RECOMMEND, fe.CAUTION, fe.NOT_REC)


def test_thresholds_change_the_outcome(settings, market):
    r1 = _evaluate({}, {}, settings, market)
    s2 = copy.deepcopy(settings)
    s2["feasibility"]["thresholds"]["recommend_score"] = 99.0
    s2["feasibility"]["thresholds"]["caution_score"] = 98.0
    r2 = _evaluate({}, {}, s2, market)
    assert r2["recommendation"] == fe.NOT_REC and r1["overall_score"] == pytest.approx(r2["overall_score"])


def test_synthetic_data_lowers_reliability(settings, market):
    r = _evaluate({}, {}, settings, market)
    assert r["reliability"]["score"] < 60 and any("SYNTHETIC" in n.upper() for n in r["reliability"]["notes"])


def test_factor_weights_sum_logic(settings, market):
    r = _evaluate({}, {}, settings, market)
    tw = sum(f["weight"] for f in r["factors"])
    assert r["overall_score"] == pytest.approx(sum(f["contribution"] for f in r["factors"]) / tw)
    assert all(0 <= f["score"] <= 100 for f in r["factors"])


def test_competitor_table_provenance_and_freshness(bundle):
    ct = me.competitor_table(bundle["competitor_market"], bundle["products"], as_of="2026-12-14", stale_after_days=180)
    assert {"provenance", "freshness"} <= set(ct.columns)
    old = bundle["competitor_market"].copy()
    old.loc[old.index[0], "data_date"] = "2020-01-01"
    old.loc[old.index[1], "data_date"] = None
    ct2 = me.competitor_table(old, bundle["products"], as_of="2026-12-14", stale_after_days=180)
    assert ct2.iloc[0]["freshness"] == "Stale" and ct2.iloc[1]["freshness"] == "Unknown"
