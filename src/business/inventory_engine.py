"""Deterministic inventory & purchasing recommendations.

Every number comes from explicit formulas (periodic-review, order-up-to logic with a safety stock), never from an
LLM. The recommendation is built from:

* forecast daily demand (from the forecasting engine) and its uncertainty,
* stock on hand / on order, reorder level, storage capacity,
* supplier lead time, minimum order quantity and wholesale price,
* the purchasing budget.

Formulae
--------
``lead_demand       = sum(forecast[1..L])``
``cover_demand      = sum(forecast[1..L+C])``              (C = coverage days after delivery)
``safety_stock      = z * sqrt(sum(sigma_d^2 for d in 1..L+C))``   (z from the service level)
``target_stock      = cover_demand + safety_stock``
``net_requirement   = max(0, target_stock - (on_hand + on_order))``
``order_qty         = clamp(max(net_requirement, MOQ), storage room, budget)``
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class InventoryInputs:
    product_id: str
    forecast: np.ndarray                 # expected daily demand for days 1..H
    sigma: np.ndarray | None             # daily demand std-dev for days 1..H (None -> sqrt(mean))
    on_hand: float
    on_order: float
    reorder_level: float
    storage_capacity: float
    lead_time_days: int
    moq: int
    unit_price: float
    budget: float
    service_level: float = 0.95
    coverage_days: int = 14
    overstock_cover_days: int = 45
    shortage_cover_days: int = 3


@dataclass
class InventoryRecommendation:
    product_id: str
    order_needed: bool
    order_qty: int
    order_cost: float
    target_stock: float
    safety_stock: float
    lead_time_demand: float
    cover_demand: float
    net_requirement: float
    stock_on_arrival_without_order: float
    stock_after_purchase: float
    days_of_cover_now: float
    days_of_cover_after: float
    shortage_risk: str
    stockout_probability: float
    overstock_risk: str
    capacity_utilisation_after: float
    constraints: list[str] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _extend(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, float)
    if len(x) >= n:
        return x[:n]
    fill = x[-7:].mean() if len(x) else 0.0
    return np.r_[x, np.full(n - len(x), fill)]


def recommend(i: InventoryInputs) -> InventoryRecommendation:
    L, C = int(max(1, i.lead_time_days)), int(max(0, i.coverage_days))
    f = _extend(i.forecast, L + C)
    avg = float(f.mean()) if len(f) else 0.0
    sig = _extend(i.sigma, L + C) if i.sigma is not None else np.sqrt(np.clip(f, 0.25, None))
    z = float(norm.ppf(min(max(i.service_level, 0.5), 0.999)))
    lead_demand = float(f[:L].sum())
    cover = float(f.sum())
    sigma_lead = float(np.sqrt(np.sum(sig[:L] ** 2)))
    safety = z * float(np.sqrt(np.sum(sig ** 2)))
    target = cover + safety
    position = i.on_hand + i.on_order
    net = max(0.0, target - position)
    expl: list[str] = []
    cons: list[str] = []

    arrival_wo = max(i.on_hand - lead_demand, 0.0) + i.on_order
    cover_days_now = i.on_hand / avg if avg > 0 else float("inf")
    p_short = float(1 - norm.cdf((i.on_hand + i.on_order - lead_demand) / sigma_lead)) if sigma_lead > 0 else float(lead_demand > i.on_hand + i.on_order)

    qty = 0
    if net > 0:
        raw = max(net, i.moq)
        qty = int(math.ceil(raw))
        room = max(0.0, i.storage_capacity - arrival_wo)
        if qty > room:
            cons.append(f"Storage capacity limits the order to {int(room)} units (capacity {int(i.storage_capacity)}; about {int(arrival_wo)} units expected on arrival without an order).")
            qty = int(math.floor(room))
        afford = int(math.floor(i.budget / i.unit_price)) if i.unit_price > 0 else qty
        if qty > afford:
            cons.append(f"Budget limits the order to {afford} units (budget {i.budget:,.0f} at {i.unit_price:,.2f} per unit).")
            qty = afford
        if 0 < qty < i.moq:
            cons.append(f"After constraints the affordable/storable quantity ({qty}) is below the supplier minimum order quantity ({i.moq}); no valid order can be placed.")
            qty = 0
    order_needed = qty > 0
    after = arrival_wo + qty
    cover_after = (i.on_hand + i.on_order + qty) / avg if avg > 0 else float("inf")
    util_after = after / i.storage_capacity if i.storage_capacity > 0 else float("nan")

    # shortage risk: stock cover vs lead time, probability of running out before delivery, and any unmet requirement
    levels = ["Low", "Medium", "High"]
    if cover_days_now < L or p_short > 0.5:
        lvl = 2
    elif cover_days_now < L + i.shortage_cover_days or p_short > 0.15:
        lvl = 1
    else:
        lvl = 0
    if net > 0 and qty < net - 1e-9:  # constraints prevent covering the full requirement
        lvl = min(2, lvl + 1)
    short = levels[lvl]
    over = "High" if cover_after > i.overstock_cover_days or util_after > 0.95 else ("Medium" if cover_after > 0.75 * i.overstock_cover_days or util_after > 0.8 else "Low")

    # explanation (every statement is tied to a computed quantity)
    expl.append(f"Forecast demand averages {avg:.1f} units/day; expected demand during the {L}-day supplier lead time is {lead_demand:.0f} units "
                f"and over lead time + {C} coverage days is {cover:.0f} units.")
    expl.append(f"Safety stock for a {i.service_level:.0%} service level is {safety:.0f} units (z = {z:.2f}), giving a target stock of {target:.0f} units.")
    expl.append(f"Inventory position is {position:.0f} units ({i.on_hand:.0f} on hand + {i.on_order:.0f} on order) = {cover_days_now:.1f} days of cover at the forecast rate.")
    if net <= 0:
        expl.append("Position already meets the target stock, so no additional purchase is required.")
    else:
        expl.append(f"The shortfall against target is {net:.0f} units.")
        if order_needed:
            expl.append(f"Recommended order: {qty} units (MOQ {i.moq}), costing {qty * i.unit_price:,.2f}.")
        else:
            expl.append("No order can be placed under the current constraints.")
    if i.on_hand <= i.reorder_level:
        expl.append(f"Stock on hand ({i.on_hand:.0f}) is at or below the configured reorder level ({i.reorder_level:.0f}).")
    expl.append(f"Probability that demand over the lead time exceeds the stock you will have: {p_short:.0%}.")
    return InventoryRecommendation(
        i.product_id, order_needed, qty, float(qty * i.unit_price), target, safety, lead_demand, cover, net, arrival_wo, after,
        cover_days_now, cover_after, short, p_short, over, util_after, cons, expl)


def portfolio_plan(inputs: list[InventoryInputs], total_budget: float) -> pd.DataFrame:
    """Recommend for all products, allocating a shared budget by urgency (lowest cover relative to lead time first)."""
    def urgency(i: InventoryInputs) -> float:
        avg = float(np.mean(i.forecast)) if len(i.forecast) else 0.0
        return (i.on_hand / avg if avg > 0 else 1e9) - i.lead_time_days

    remaining = float(total_budget)
    rows = []
    for i in sorted(inputs, key=urgency):
        i.budget = remaining
        r = recommend(i)
        remaining = max(0.0, remaining - r.order_cost)
        d = r.as_dict()
        d.pop("explanation"), d.pop("constraints")
        d.update({"on_hand": i.on_hand, "on_order": i.on_order, "lead_time_days": i.lead_time_days, "moq": i.moq, "unit_price": i.unit_price,
                  "avg_daily_forecast": float(np.mean(i.forecast)), "budget_remaining_after": remaining, "notes": " | ".join(r.constraints)})
        rows.append(d)
    return pd.DataFrame(rows)


def stockout_risk_overview(on_hand: pd.Series, avg_forecast: pd.Series, lead_time: pd.Series, shortage_days: int = 3) -> pd.DataFrame:
    """Quick risk flag per product from days of cover vs supplier lead time."""
    cover = on_hand / avg_forecast.replace(0, np.nan)
    out = pd.DataFrame({"on_hand": on_hand, "avg_daily_forecast": avg_forecast, "days_of_cover": cover, "lead_time_days": lead_time})
    out["risk"] = np.where(out["days_of_cover"] < out["lead_time_days"], "High",
                           np.where(out["days_of_cover"] < out["lead_time_days"] + shortage_days, "Medium", "Low"))
    return out
