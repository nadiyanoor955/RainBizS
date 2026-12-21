"""Shared product/market feature logic and loaders used across data, models and business layers.

``preference_alignment`` turns the customer-preference table into a single 0-1 score describing how well a
product (type, colour, style, price) matches the customer segments. It is deliberately a *transparent
rule*, not a learned model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COLOUR_FAMILIES = {
    "Black": "dark", "Navy": "dark", "Grey": "dark", "Burgundy": "dark",
    "Red": "bright", "Yellow": "bright", "Orange": "bright", "Pink": "bright",
    "Royal Blue": "cool", "Sky Blue": "cool", "Teal": "cool", "Green": "cool", "Purple": "cool",
    "White": "neutral", "Clear": "neutral", "Beige": "neutral",
}
STYLE_FAMILIES = {
    "Solid Classic": "plain", "Minimalist": "plain",
    "Striped": "pattern", "Checked": "pattern", "Geometric": "pattern", "Polka Dot": "pattern",
    "Floral": "pattern", "Camouflage": "pattern", "Kids Print": "pattern",
    "Ombre Gradient": "fancy", "Transparent Clear": "fancy",
}


def colour_match(a: str, b: str) -> float:
    if a == b:
        return 1.0
    fa, fb = COLOUR_FAMILIES.get(a), COLOUR_FAMILIES.get(b)
    return 0.6 if fa and fa == fb else 0.3


def style_match(a: str, b: str) -> float:
    if a == b:
        return 1.0
    fa, fb = STYLE_FAMILIES.get(a), STYLE_FAMILIES.get(b)
    return 0.55 if fa and fa == fb else 0.3


def price_fit(price: float, wtp: float, sensitivity: float) -> float:
    """1.0 while price is comfortably below willingness-to-pay; falls with price/WTP, scaled by sensitivity."""
    if wtp <= 0:
        return 0.05
    excess = max(0.0, price / wtp - 0.8) / 0.6
    return float(np.clip(1.0 - sensitivity * excess, 0.05, 1.0))


@dataclass
class AlignmentResult:
    score: float
    by_segment: pd.DataFrame
    best_segment: str


def preference_alignment(product_type: str, colour: str, style: str, price: float,
                         prefs: pd.DataFrame) -> AlignmentResult:
    """Share-weighted alignment (0-1) between a product and all customer segments.

    For every segment row matching the product type::

        a_g = type_score * (0.4 + 0.6 * (design_pref * design_fit + (1 - design_pref) * price_fit))
        design_fit = 0.5 * colour_match + 0.5 * style_match
    """
    rows = prefs[prefs["product_type"] == product_type]
    if rows.empty:
        return AlignmentResult(0.0, pd.DataFrame(columns=["customer_segment", "alignment", "share"]), "n/a")
    out = []
    for r in rows.itertuples(index=False):
        design_fit = 0.5 * colour_match(colour, r.preferred_colour) + 0.5 * style_match(style, r.preferred_style)
        pf = price_fit(price, float(r.willingness_to_pay), float(r.price_sensitivity))
        dp = float(r.design_preference)
        a = float(r.preference_score) * (0.4 + 0.6 * (dp * design_fit + (1 - dp) * pf))
        share = float(getattr(r, "segment_share", 1.0 / len(rows)))
        out.append((r.customer_segment, a, share, design_fit, pf))
    df = pd.DataFrame(out, columns=["customer_segment", "alignment", "share", "design_fit", "price_fit"])
    total_share = df["share"].sum() or 1.0
    score = float((df["alignment"] * df["share"]).sum() / total_share)
    best = str(df.sort_values("alignment", ascending=False).iloc[0]["customer_segment"])
    return AlignmentResult(score, df, best)
