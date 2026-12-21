"""Supplier price analysis: purely descriptive, based on historical quotes.

The module does **not** forecast future wholesale prices. "Favourable" means the *current* quote sits low
compared with the history of observed quotes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def latest_quotes(prices: pd.DataFrame, product_id: str) -> pd.DataFrame:
    p = prices[prices["product_id"] == product_id]
    if p.empty:
        return p
    idx = p.groupby("supplier_id")["date"].idxmax()
    return p.loc[idx].reset_index(drop=True)


def supplier_stats(prices: pd.DataFrame, product_id: str, window_days: int | None = None) -> pd.DataFrame:
    """Per-supplier history statistics and the position of the latest quote inside its own history."""
    p = prices[prices["product_id"] == product_id].copy()
    if p.empty:
        return pd.DataFrame()
    p["date"] = pd.to_datetime(p["date"])
    if window_days:
        p = p[p["date"] >= p["date"].max() - pd.Timedelta(days=window_days)]
    rows = []
    for sid, g in p.sort_values("date").groupby("supplier_id"):
        cur = float(g["wholesale_price"].iloc[-1])
        hist = g["wholesale_price"].to_numpy()
        rows.append({
            "supplier_id": sid, "supplier_name": g["supplier_name"].iloc[-1] if "supplier_name" in g else sid,
            "latest_date": g["date"].iloc[-1].strftime("%Y-%m-%d"), "current_price": cur,
            "avg_price": float(hist.mean()), "min_price": float(hist.min()), "max_price": float(hist.max()),
            "price_volatility_cv": float(hist.std(ddof=0) / hist.mean()) if hist.mean() else float("nan"),
            "percentile_in_history": float(stats.percentileofscore(hist, cur, kind="weak")),
            "vs_average_pct": float(100 * (cur / hist.mean() - 1)),
            "avg_reliability": float(g["supplier_reliability"].mean()),
            "avg_lead_time_days": float(g["delivery_lead_time"].mean()),
            "latest_lead_time_days": int(g["delivery_lead_time"].iloc[-1]),
            "latest_moq": int(g["minimum_order_quantity"].iloc[-1]),
            "n_quotes": int(len(g)),
        })
    return pd.DataFrame(rows).sort_values("current_price").reset_index(drop=True)


def scorecard(stats_df: pd.DataFrame, w_price: float = 0.55, w_rel: float = 0.30, w_lead: float = 0.15) -> pd.DataFrame:
    """Composite 0-100 supplier score: cheaper, more reliable and faster is better (min-max across suppliers)."""
    if stats_df.empty:
        return stats_df
    df = stats_df.copy()

    def norm(s: pd.Series, higher_better: bool) -> pd.Series:
        rng = s.max() - s.min()
        z = pd.Series(1.0, index=s.index) if rng == 0 else (s - s.min()) / rng
        return z if higher_better else 1 - z

    tot = w_price + w_rel + w_lead
    df["score"] = 100 * (w_price * norm(df["current_price"], False) + w_rel * norm(df["avg_reliability"], True) + w_lead * norm(df["avg_lead_time_days"], False)) / tot
    return df.sort_values("score", ascending=False).reset_index(drop=True)


def price_position(prices: pd.DataFrame, product_id: str, favourable_pct: float = 25, unfavourable_pct: float = 75,
                   recent_window_days: int = 90) -> dict[str, Any]:
    """Is today's best quote cheap or expensive relative to *all* historical quotes for this product?"""
    p = prices[prices["product_id"] == product_id]
    if p.empty:
        return {"available": False, "message": "No supplier quotes for this product."}
    cur = latest_quotes(prices, product_id).sort_values("wholesale_price")
    best = cur.iloc[0]
    hist = p["wholesale_price"].to_numpy()
    pct = float(stats.percentileofscore(hist, float(best["wholesale_price"]), kind="weak"))
    label = "Favourable" if pct <= favourable_pct else ("Unfavourable" if pct >= unfavourable_pct else "Typical")
    d = p.copy()
    d["date"] = pd.to_datetime(d["date"])
    recent = d[d["date"] >= d["date"].max() - pd.Timedelta(days=recent_window_days)].groupby("date")["wholesale_price"].min().reset_index()
    slope_pct = float("nan")
    if len(recent) >= 5:
        x = (recent["date"] - recent["date"].min()).dt.days.to_numpy(float)
        slope = np.polyfit(x, recent["wholesale_price"].to_numpy(), 1)[0]
        slope_pct = float(100 * slope * 30 / recent["wholesale_price"].mean())
    avg = float(hist.mean())
    expl = (f"The best current quote ({best['supplier_name']}: {best['wholesale_price']:.2f}) is at the {pct:.0f}th percentile of {len(hist)} historical quotes "
            f"(history range {hist.min():.2f}-{hist.max():.2f}, average {avg:.2f}; {100 * (best['wholesale_price'] / avg - 1):+.1f}% vs average). "
            f"Thresholds: <= {favourable_pct:g}th percentile = favourable, >= {unfavourable_pct:g}th = unfavourable. "
            "This compares with past prices only; it is not a forecast.")
    return {"available": True, "label": label, "percentile": pct, "best_supplier_id": best["supplier_id"], "best_supplier": best["supplier_name"],
            "current_best_price": float(best["wholesale_price"]), "historical_avg": avg, "historical_min": float(hist.min()),
            "historical_max": float(hist.max()), "vs_average_pct": float(100 * (best["wholesale_price"] / avg - 1)),
            "recent_trend_pct_per_30d": slope_pct, "explanation": expl, "n_quotes": int(len(hist))}


def portfolio_overview(prices: pd.DataFrame, products: pd.DataFrame, fav: float = 25, unfav: float = 75) -> pd.DataFrame:
    rows = []
    names = products.set_index("product_id")["product_name"].to_dict()
    for pid in sorted(prices["product_id"].unique()):
        pos = price_position(prices, pid, fav, unfav)
        if pos.get("available"):
            rows.append({"product_id": pid, "product_name": names.get(pid, pid), "best_supplier": pos["best_supplier"],
                         "current_best_price": pos["current_best_price"], "historical_avg": pos["historical_avg"],
                         "vs_average_pct": pos["vs_average_pct"], "percentile": pos["percentile"], "assessment": pos["label"],
                         "trend_pct_30d": pos["recent_trend_pct_per_30d"]})
    return pd.DataFrame(rows)
