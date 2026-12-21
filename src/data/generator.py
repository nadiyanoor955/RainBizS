"""Controlled synthetic multimodal dataset generator for RainBiz.

Everything generated here is **synthetic**. The process is deliberately structured (not uniform random):

* Weather follows a seasonal first-order Markov rain process (+ temperature / humidity coupling).
* Latent demand per product = base popularity x seasonality x weekday x trend x rain response x
  price response x promotion lift, drawn from a Gamma-Poisson (negative-binomial-like) distribution.
* Base popularity depends on product type, colour, style, customer-preference alignment
  and a latent *visual appeal* factor that is also reflected in the rendered product images.
* Actual sales are censored by inventory (a simple reorder-point policy), producing realistic stock-outs.
* Supplier prices follow a mean-reverting random walk with a pre-season bump and supplier-specific offsets.

See ``research/dataset_methodology.md`` for the full description of assumptions.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import preference_alignment
from src.utils.config import DATASET_SCHEMA_VERSION, PATHS, rel
from src.utils.helpers import hash_dataframe, rainfall_category

# --------------------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------------------
# type -> (popularity, rain_sensitivity, typical_price, price_elasticity, sun_sensitivity)
TYPE_SPECS: dict[str, dict[str, float]] = {
    "Compact Folding":   dict(pop=1.00, rain=2.4, price=18.0, elast=1.6, sun=0.0),
    "Auto-Open Folding": dict(pop=0.95, rain=2.2, price=23.0, elast=1.4, sun=0.0),
    "Stick":             dict(pop=0.62, rain=1.8, price=23.0, elast=1.3, sun=0.0),
    "Golf":              dict(pop=0.35, rain=1.0, price=38.0, elast=1.0, sun=0.1),
    "Windproof Vented":  dict(pop=0.80, rain=2.0, price=30.0, elast=1.2, sun=0.0),
    "Kids":              dict(pop=0.42, rain=1.5, price=12.0, elast=1.7, sun=0.0),
    "Transparent Dome":  dict(pop=0.52, rain=1.6, price=22.0, elast=1.3, sun=0.0),
    "UV Sun-Rain":       dict(pop=0.58, rain=0.9, price=24.0, elast=1.4, sun=0.7),
    "Mini Pocket":       dict(pop=0.72, rain=2.6, price=13.5, elast=1.9, sun=0.0),
}
COLOUR_POP = {"Black": 1.0, "Navy": 0.95, "Royal Blue": 0.95, "Sky Blue": 0.85, "Grey": 0.8, "Red": 0.85,
              "Burgundy": 0.8, "Pink": 0.82, "Yellow": 0.78, "Green": 0.75, "Orange": 0.72, "Purple": 0.7,
              "Teal": 0.82, "White": 0.7, "Clear": 0.8, "Beige": 0.72}
STYLE_POP = {"Solid Classic": 1.0, "Minimalist": 1.0, "Striped": 0.9, "Floral": 0.86, "Geometric": 0.86,
             "Polka Dot": 0.82, "Camouflage": 0.65, "Ombre Gradient": 0.82, "Checked": 0.76,
             "Transparent Clear": 0.82, "Kids Print": 0.9}
MATERIALS = ["Polyester", "Pongee", "Nylon", "Pongee (UV-coated)", "POE Transparent"]
HANDLES = ["J-Hook", "Straight Grip", "Ergonomic Rubber", "Wrist-Loop", "Wooden Crook"]
MECHANISMS = ["Manual", "Auto Open", "Auto Open/Close"]
GROUP_EXISTING, GROUP_COMPETITOR, GROUP_CANDIDATE = "Existing", "Competitor", "New-Brand Candidate"
GROUP_DIR = {GROUP_EXISTING: "existing", GROUP_COMPETITOR: "competitor", GROUP_CANDIDATE: "candidate"}

SHOP_BRAND = "Shop Select"
CANDIDATE_BRAND = "Rainora"
COMPETITOR_BRANDS = {"StormGuard": "C01", "NimbusCo": "C02", "Parasolix": "C03", "DropWard": "C04", "AeroShade": "C05"}
POSITION_PRICE_FACTOR = {"Budget": 0.78, "Mid-range": 1.0, "Premium": 1.30, "Luxury": 1.75}

# name, type, colour, secondary, style, material, canopy_in, folds, mechanism, handle, windproof, wp_rating, price
_EXISTING = [
    ("Classic Compact 3-Fold", "Compact Folding", "Black", "Grey", "Solid Classic", "Polyester", 21, 3, "Manual", "Straight Grip", False, 3, 16.0),
    ("Navy Auto-Open Folding", "Auto-Open Folding", "Navy", "Grey", "Minimalist", "Pongee", 23, 3, "Auto Open", "Ergonomic Rubber", True, 4, 24.0),
    ("Blossom Floral Compact", "Compact Folding", "Pink", "White", "Floral", "Polyester", 21, 3, "Manual", "Wrist-Loop", False, 3, 17.0),
    ("Gentleman Stick Black", "Stick", "Black", "Grey", "Solid Classic", "Nylon", 30, 0, "Auto Open", "Wooden Crook", False, 3, 25.0),
    ("Stripe Stick Blue", "Stick", "Royal Blue", "White", "Striped", "Pongee", 27, 0, "Manual", "J-Hook", False, 3, 20.0),
    ("Sunshield UV Folding", "UV Sun-Rain", "Grey", "Beige", "Solid Classic", "Pongee (UV-coated)", 23, 3, "Manual", "Straight Grip", False, 4, 22.0),
    ("Storm Vented Windproof", "Windproof Vented", "Burgundy", "Black", "Solid Classic", "Pongee", 48, 0, "Auto Open", "Ergonomic Rubber", True, 5, 33.0),
    ("Kids Rainbow Dots", "Kids", "Yellow", "Red", "Polka Dot", "Nylon", 18, 0, "Manual", "J-Hook", False, 3, 11.0),
    ("Clear Bubble Dome", "Transparent Dome", "Clear", "Black", "Transparent Clear", "POE Transparent", 32, 0, "Manual", "J-Hook", False, 2, 21.0),
    ("Pocket Mini 5-Fold", "Mini Pocket", "Teal", "White", "Geometric", "Polyester", 19, 5, "Manual", "Straight Grip", False, 3, 12.5),
]
# brand, name, type, colour, secondary, style, material, canopy, folds, mechanism, handle, windproof, wp, position
_COMPETITOR = [
    ("StormGuard", "StormGuard Pro Compact", "Auto-Open Folding", "Black", "Grey", "Solid Classic", "Pongee", 23, 3, "Auto Open/Close", "Ergonomic Rubber", True, 4, "Premium"),
    ("StormGuard", "StormGuard Basic Stick", "Stick", "Black", "Grey", "Solid Classic", "Polyester", 27, 0, "Manual", "J-Hook", False, 2, "Budget"),
    ("NimbusCo", "Nimbus Cloud Compact", "Compact Folding", "Sky Blue", "White", "Ombre Gradient", "Polyester", 21, 3, "Manual", "Wrist-Loop", False, 3, "Mid-range"),
    ("NimbusCo", "Nimbus Golf Elite", "Golf", "Green", "White", "Striped", "Pongee", 62, 0, "Auto Open", "Ergonomic Rubber", True, 4, "Premium"),
    ("Parasolix", "Parasolix Floral Auto", "Auto-Open Folding", "Red", "White", "Floral", "Polyester", 23, 3, "Auto Open", "Wrist-Loop", False, 3, "Mid-range"),
    ("Parasolix", "Parasolix Kids Safari", "Kids", "Orange", "Green", "Kids Print", "Nylon", 18, 0, "Manual", "J-Hook", False, 3, "Budget"),
    ("DropWard", "DropWard Windproof Max", "Windproof Vented", "Black", "Teal", "Minimalist", "Pongee", 48, 0, "Auto Open/Close", "Ergonomic Rubber", True, 5, "Premium"),
    ("DropWard", "DropWard Clear Classic", "Transparent Dome", "Clear", "Navy", "Transparent Clear", "POE Transparent", 34, 0, "Manual", "J-Hook", False, 2, "Mid-range"),
    ("AeroShade", "AeroShade UV Lite", "UV Sun-Rain", "Beige", "White", "Solid Classic", "Pongee (UV-coated)", 23, 3, "Manual", "Straight Grip", False, 4, "Mid-range"),
    ("AeroShade", "AeroShade Micro 5-Fold", "Mini Pocket", "Purple", "White", "Polka Dot", "Polyester", 20, 5, "Manual", "Straight Grip", False, 3, "Budget"),
]
# name, type, colour, secondary, style, material, canopy, folds, mech, handle, windproof, wp, price,
# prod_cost, pack, transport, mkt/unit, storage, other, fixed_launch, mkt_budget, invest, seg, desc
_CANDIDATE = [
    ("Rainora Aero Compact", "Auto-Open Folding", "Navy", "Teal", "Minimalist", "Pongee", 23, 3, "Auto Open/Close", "Ergonomic Rubber", True, 5, 26.0,
     11.5, 1.1, 1.0, 1.6, 0.35, 0.4, 9000, 6000, 22000, "Premium Professionals",
     "Ultralight windproof auto-open/close compact for commuters; premium finish."),
    ("Rainora Bloom", "Compact Folding", "Pink", "Burgundy", "Floral", "Polyester", 21, 3, "Manual", "Wrist-Loop", False, 3, 17.0,
     6.8, 0.7, 0.8, 1.0, 0.3, 0.2, 4000, 3000, 11000, "Fashion-conscious Young Adults",
     "Fashion-led floral compact for young adults at a mid-market price."),
    ("Rainora Clear Dome", "Transparent Dome", "Clear", "Navy", "Transparent Clear", "POE Transparent", 34, 0, "Auto Open", "J-Hook", False, 3, 24.0,
     12.5, 1.4, 1.3, 1.5, 0.5, 0.5, 14000, 5000, 28000, "Fashion-conscious Young Adults",
     "Transparent dome umbrella with a moulded canopy; high tooling cost, niche appeal."),
    ("Rainora Urban Stick", "Stick", "Black", "Grey", "Solid Classic", "Polyester", 27, 0, "Manual", "Wooden Crook", False, 3, 14.0,
     8.2, 0.6, 0.9, 0.8, 0.3, 0.3, 3000, 2500, 8000, "Budget Shoppers",
     "Classic black stick umbrella entering a crowded segment at a low price."),
    ("Rainora Kids Splash", "Kids", "Green", "Yellow", "Kids Print", "Nylon", 18, 0, "Manual", "J-Hook", False, 3, 12.0,
     5.6, 0.6, 0.7, 0.9, 0.2, 0.2, 5500, 3500, 12000, "Families with Children",
     "Safety-tip kids umbrella with animal prints."),
]

_SEGMENTS = [
    # name, share, wtp_factor, sens, quality, design, affinity, colours, styles
    ("Daily Commuters", 0.24, 1.15, 0.55, 0.60, 0.35,
     {"Compact Folding": .95, "Auto-Open Folding": .90, "Mini Pocket": .75, "Windproof Vented": .60, "Stick": .35, "Golf": .10, "Kids": .05, "Transparent Dome": .25, "UV Sun-Rain": .50},
     ["Black", "Navy"], ["Solid Classic", "Minimalist"]),
    ("Students", 0.18, 0.85, 0.80, 0.40, 0.55,
     {"Compact Folding": .90, "Mini Pocket": .85, "Auto-Open Folding": .60, "Stick": .30, "Transparent Dome": .45, "UV Sun-Rain": .40, "Windproof Vented": .30, "Golf": .05, "Kids": .02},
     ["Royal Blue", "Black", "Teal"], ["Geometric", "Solid Classic"]),
    ("Fashion-conscious Young Adults", 0.14, 1.20, 0.45, 0.55, 0.85,
     {"Compact Folding": .70, "Transparent Dome": .80, "Auto-Open Folding": .60, "Stick": .50, "Mini Pocket": .55, "UV Sun-Rain": .50, "Windproof Vented": .35, "Golf": .05, "Kids": .02},
     ["Pink", "Burgundy", "White"], ["Floral", "Transparent Clear", "Ombre Gradient"]),
    ("Families with Children", 0.14, 1.00, 0.65, 0.60, 0.50,
     {"Kids": .95, "Stick": .60, "Auto-Open Folding": .55, "Windproof Vented": .55, "Compact Folding": .50, "Golf": .30, "Mini Pocket": .30, "Transparent Dome": .30, "UV Sun-Rain": .35},
     ["Yellow", "Green", "Orange"], ["Kids Print", "Polka Dot"]),
    ("Premium Professionals", 0.12, 1.60, 0.25, 0.90, 0.60,
     {"Windproof Vented": .90, "Auto-Open Folding": .85, "Golf": .60, "Stick": .60, "Compact Folding": .50, "UV Sun-Rain": .40, "Transparent Dome": .25, "Mini Pocket": .20, "Kids": .02},
     ["Black", "Navy", "Burgundy"], ["Minimalist", "Solid Classic"]),
    ("Budget Shoppers", 0.12, 0.70, 0.90, 0.30, 0.20,
     {"Compact Folding": .70, "Stick": .65, "Mini Pocket": .60, "Kids": .50, "Auto-Open Folding": .35, "UV Sun-Rain": .35, "Transparent Dome": .25, "Windproof Vented": .20, "Golf": .05},
     ["Black", "Grey", "Red"], ["Solid Classic", "Striped"]),
    ("Seniors & Comfort Seekers", 0.06, 1.00, 0.50, 0.70, 0.30,
     {"Stick": .85, "UV Sun-Rain": .75, "Auto-Open Folding": .70, "Golf": .45, "Windproof Vented": .50, "Compact Folding": .45, "Transparent Dome": .20, "Mini Pocket": .20, "Kids": .02},
     ["Navy", "Grey", "Beige"], ["Checked", "Solid Classic"]),
]

_SUPPLIERS = [  # id, name, price_mult, reliability, lead_time, moq
    ("SUP-A", "Metro Wholesale", 1.00, 0.93, 4, 24),
    ("SUP-B", "Sunrise Imports", 0.95, 0.88, 7, 48),
    ("SUP-C", "Delta Trading Co.", 1.08, 0.97, 3, 12),
    ("SUP-D", "Harbour Direct", 0.92, 0.80, 10, 96),
    ("SUP-E", "Crescent Supply", 1.03, 0.90, 5, 36),
]

_CLIMATE = {
    "tropical_monsoon": dict(
        wet_prob=[.04, .07, .12, .22, .38, .65, .75, .72, .62, .35, .08, .03],
        mean_wet=[5, 7, 9, 14, 18, 22, 24, 23, 20, 16, 8, 5],
        tmax=[25, 28, 32, 34, 34, 32, 31, 31.5, 32, 31.5, 29, 26],
        tmin=[13, 16, 21, 24, 25, 26, 26, 26, 26, 24, 19, 14],
        hum=[68, 62, 60, 66, 72, 80, 84, 84, 82, 76, 70, 70],
        persistence=0.40),
    "temperate_oceanic": dict(
        wet_prob=[.45, .42, .40, .38, .36, .34, .33, .34, .37, .42, .46, .47],
        mean_wet=[4.5, 4, 3.5, 3.2, 3.5, 3.5, 3.5, 3.8, 3.8, 4.5, 4.8, 4.8],
        tmax=[8, 9, 12, 15, 18, 21, 23, 23, 20, 16, 11, 9],
        tmin=[2, 2, 4, 5, 8, 11, 13, 13, 11, 8, 5, 3],
        hum=[86, 83, 78, 72, 70, 70, 71, 73, 77, 82, 86, 87],
        persistence=0.40),
}

_DOW_FACTOR = np.array([0.95, 0.95, 0.97, 1.00, 1.05, 1.12, 1.08])  # Mon..Sun


@dataclass
class GeneratorConfig:
    """All quantities are configurable. ``start_date`` is fixed by default so datasets are reproducible."""

    seed: int = 42
    start_date: str = "2024-12-15"
    n_days: int = 730
    n_existing: int = 10
    n_competitor: int = 10
    n_candidate: int = 5
    n_suppliers: int = 3
    n_segments: int = 7
    images_per_product: int = 3
    supplier_quote_every_days: int = 7
    climate_profile: str = "tropical_monsoon"
    demand_noise_k: float = 14.0
    annual_growth: float = 0.08

    @classmethod
    def from_settings(cls, settings: dict) -> "GeneratorConfig":
        g = settings.get("generator", {})
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in g.items() if k in allowed})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetBundle:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    ground_truth: pd.DataFrame = field(default_factory=pd.DataFrame)
    config: GeneratorConfig = field(default_factory=GeneratorConfig)

    def __getitem__(self, k: str) -> pd.DataFrame:
        return self.tables[k]


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------
class SyntheticDatasetGenerator:
    """Builds all numerical tables + the hidden ground-truth parameters used for evaluation only."""

    def __init__(self, config: GeneratorConfig | None = None):
        self.cfg = config or GeneratorConfig()

    def _rng(self, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.cfg.seed, stream])

    # ---- products ---------------------------------------------------------------
    def _procedural_row(self, rng: np.random.Generator, group: str, idx: int) -> dict[str, Any]:
        ptype = str(rng.choice(list(TYPE_SPECS)))
        colour = str(rng.choice(list(COLOUR_POP)))
        style = "Transparent Clear" if ptype == "Transparent Dome" else str(rng.choice([s for s in STYLE_POP if s != "Transparent Clear"]))
        if ptype == "Transparent Dome":
            colour = "Clear"
        folds = {"Compact Folding": 3, "Auto-Open Folding": 3, "UV Sun-Rain": 3, "Mini Pocket": 5}.get(ptype, 0)
        spec = TYPE_SPECS[ptype]
        return dict(name=f"{group[:3]} {ptype} #{idx + 1}", type=ptype, colour=colour, secondary=str(rng.choice(["White", "Grey", "Black"])),
                    style=style, material="POE Transparent" if ptype == "Transparent Dome" else str(rng.choice(MATERIALS[:4])),
                    canopy=int(rng.choice([19, 21, 23, 27, 30, 48])) if ptype not in ("Kids", "Golf") else (18 if ptype == "Kids" else 60),
                    folds=folds, mech=str(rng.choice(MECHANISMS)), handle=str(rng.choice(HANDLES)),
                    windproof=bool(rng.random() < 0.3), wp=int(rng.integers(2, 6)),
                    price=round(spec["price"] * float(rng.uniform(0.8, 1.25)), 1))

    def _build_products(self) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
        cfg, rng = self.cfg, self._rng(2)
        rows: list[dict[str, Any]] = []
        extra: dict[str, dict[str, Any]] = {}

        def add(pid: str, group: str, brand: str, spec: dict[str, Any], stage: str, meta: dict[str, Any]) -> None:
            rows.append(dict(
                product_id=pid, product_name=spec["name"], brand_name=brand, product_group=group,
                product_type=spec["type"], colour=spec["colour"], material=spec["material"], canopy_size=spec["canopy"],
                fold_count=spec["folds"], opening_mechanism=spec["mech"], handle_type=spec["handle"],
                design_style=spec["style"], windproof=bool(spec["windproof"]), waterproof_rating=spec["wp"],
                product_stage=stage, image_directory=rel(PATHS.images / GROUP_DIR[group] / pid),
                secondary_colour=spec["secondary"], list_price=float(spec["price"]),
            ))
            extra[pid] = meta

        for i in range(cfg.n_existing):
            if i < len(_EXISTING):
                t = _EXISTING[i]
                spec = dict(zip(["name", "type", "colour", "secondary", "style", "material", "canopy", "folds", "mech", "handle", "windproof", "wp", "price"], t))
            else:
                spec = self._procedural_row(rng, "Existing", i)
            add(f"SHP-{i + 1:02d}", GROUP_EXISTING, SHOP_BRAND, spec, "Active - in stock", {})
        brands = list(COMPETITOR_BRANDS)
        for i in range(cfg.n_competitor):
            if i < len(_COMPETITOR):
                b, *rest = _COMPETITOR[i]
                keys = ["name", "type", "colour", "secondary", "style", "material", "canopy", "folds", "mech", "handle", "windproof", "wp", "position"]
                spec = dict(zip(keys, rest))
                position = spec.pop("position")
            else:
                spec = self._procedural_row(rng, "Competitor", i)
                b, position = brands[i % len(brands)], str(rng.choice(list(POSITION_PRICE_FACTOR)))
            spec["price"] = spec.get("price") or round(TYPE_SPECS[spec["type"]]["price"] * POSITION_PRICE_FACTOR[position] * float(rng.uniform(0.95, 1.08)), 1)
            add(f"CMP-{i + 1:02d}", GROUP_COMPETITOR, b, spec, "Active - market", {"position": position, "brand": b})
        for i in range(cfg.n_candidate):
            if i < len(_CANDIDATE):
                t = _CANDIDATE[i]
                keys = ["name", "type", "colour", "secondary", "style", "material", "canopy", "folds", "mech", "handle", "windproof", "wp", "price",
                        "prod_cost", "pack", "transport", "mkt_unit", "storage", "other", "fixed_launch", "mkt_budget", "invest", "segment", "desc"]
                full = dict(zip(keys, t))
                meta = {k: full.pop(k) for k in ["prod_cost", "pack", "transport", "mkt_unit", "storage", "other", "fixed_launch", "mkt_budget", "invest", "segment", "desc"]}
                spec = full
            else:
                spec = self._procedural_row(rng, "Candidate", i)
                p = spec["price"]
                meta = dict(prod_cost=round(p * 0.46, 2), pack=0.8, transport=0.9, mkt_unit=1.0, storage=0.3, other=0.3,
                            fixed_launch=float(rng.integers(3, 12) * 1000), mkt_budget=float(rng.integers(2, 6) * 1000),
                            invest=float(rng.integers(9, 25) * 1000), segment=_SEGMENTS[i % len(_SEGMENTS)][0], desc="Procedurally generated concept.")
            add(f"NEW-{i + 1:02d}", GROUP_CANDIDATE, CANDIDATE_BRAND, spec, "Concept", meta)
        return pd.DataFrame(rows), extra

    # ---- customer preferences -----------------------------------------------------
    def _build_preferences(self) -> pd.DataFrame:
        cfg, rng = self.cfg, self._rng(6)
        segs = _SEGMENTS[: max(1, min(cfg.n_segments, len(_SEGMENTS)))]
        total = sum(s[1] for s in segs)
        kids_cols = ["Yellow", "Pink", "Orange", "Green"]
        rows = []
        for si, (name, share, wtp_f, sens, qual, design, aff, cols, styles) in enumerate(segs):
            for ti, (ptype, spec) in enumerate(TYPE_SPECS.items()):
                if ptype == "Transparent Dome":
                    colour, style = "Clear", "Transparent Clear"
                elif ptype == "Kids":
                    colour, style = kids_cols[(si + ti) % len(kids_cols)], "Kids Print" if (si + ti) % 2 == 0 else "Polka Dot"
                else:
                    colour, style = cols[(si + ti) % len(cols)], styles[(si + 2 * ti) % len(styles)]
                rows.append(dict(
                    customer_segment=name, product_type=ptype, preferred_colour=colour, preferred_style=style,
                    price_sensitivity=round(float(np.clip(sens + rng.normal(0, 0.03), 0.05, 0.98)), 3),
                    willingness_to_pay=round(spec["price"] * wtp_f * float(1 + rng.normal(0, 0.04)), 2),
                    quality_preference=round(float(np.clip(qual + rng.normal(0, 0.03), 0.05, 0.98)), 3),
                    design_preference=round(float(np.clip(design + rng.normal(0, 0.03), 0.05, 0.98)), 3),
                    preference_score=round(float(np.clip(aff.get(ptype, 0.2) + rng.normal(0, 0.02), 0.01, 0.99)), 3),
                    segment_share=round(share / total, 4),
                ))
        return pd.DataFrame(rows)

    # ---- weather -----------------------------------------------------------------
    def _build_weather(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        rng = self._rng(1)
        prof = _CLIMATE[self.cfg.climate_profile]
        n, m = len(dates), dates.month.values - 1
        p = np.array(prof["wet_prob"])[m]
        rho = prof["persistence"]
        wet = np.zeros(n, dtype=bool)
        u = rng.random(n)
        wet[0] = u[0] < p[0]
        for i in range(1, n):
            pw = p[i] + rho * (1 - p[i]) if wet[i - 1] else p[i] * (1 - rho)
            wet[i] = u[i] < pw
        mean_wet = np.array(prof["mean_wet"])[m]
        amount = rng.gamma(shape=0.75, scale=mean_wet / 0.75)
        rain = np.where(wet, np.clip(amount, 0.2, 190.0), 0.0).round(1)
        # temperature: seasonal mean + AR(1) anomaly, cooler on rainy days
        anom = np.zeros(n)
        for i in range(1, n):
            anom[i] = 0.7 * anom[i - 1] + rng.normal(0, 1.1)
        cool = 2.8 * (1 - np.exp(-rain / 10))
        tmax = np.array(prof["tmax"])[m] + anom - cool
        tmin = np.array(prof["tmin"])[m] + 0.5 * anom + rng.normal(0, 0.8, n) - 0.4 * cool
        tmin = np.minimum(tmin, tmax - 3.0)
        hum = np.array(prof["hum"])[m] + 12 * (1 - np.exp(-rain / 8)) + rng.normal(0, 4, n)
        hum = np.clip(hum, 25, 100)
        cond = []
        for r, h, tx in zip(rain, hum, tmax):
            if r >= 35:
                cond.append("Thunderstorm")
            elif r >= 10:
                cond.append("Heavy rain")
            elif r >= 2.5:
                cond.append("Moderate rain")
            elif r >= 0.1:
                cond.append("Light rain")
            elif h > 82:
                cond.append("Cloudy")
            elif h > 65:
                cond.append("Partly cloudy")
            else:
                cond.append("Clear")
        return pd.DataFrame(dict(
            date=dates.strftime("%Y-%m-%d"), rainfall_mm=rain, temperature_max=tmax.round(1), temperature_min=tmin.round(1),
            humidity=hum.round(0).astype(int), weather_condition=cond, rainfall_category=[rainfall_category(r) for r in rain],
        ))

    # ---- demand -----------------------------------------------------------------
    @staticmethod
    def _expected_demand(par: dict[str, float], dates: pd.DatetimeIndex, rain: np.ndarray, tmax: np.ndarray,
                         price: np.ndarray, ref_price: float, promo: np.ndarray, growth: float, trend: bool = True) -> np.ndarray:
        n = len(dates)
        doy = dates.day_of_year.values
        seasonal = 1 + 0.20 * np.sin(2 * np.pi * (doy - 120) / 365.25)
        dow = _DOW_FACTOR[dates.day_of_week.values]
        t = np.arange(n) / 365.0
        tr = 1 + growth * t if trend else np.ones(n)
        g = 1 - np.exp(-rain / 6.0)
        rain_prev = np.r_[rain[0], rain[:-1]]
        g_prev = 1 - np.exp(-rain_prev / 6.0)
        s = par["rain_sens"]
        # dry-spell length before today (days since last day with >=1 mm)
        dry = np.zeros(n)
        for i in range(1, n):
            dry[i] = 0 if rain[i - 1] >= 1.0 else dry[i - 1] + 1
        onset = 1 + 0.25 * (dry >= 5) * g
        rain_eff = 1 + s * g + 0.30 * s * g_prev * (1 - g)
        sun_eff = 1 + par["sun_sens"] * ((tmax > 33) & (rain < 1.0))
        price_eff = (price / ref_price) ** (-par["price_elast"])
        promo_eff = 1 + 0.12 * promo
        return par["base_daily"] * seasonal * dow * tr * rain_eff * onset * sun_eff * price_eff * promo_eff

    def _product_params(self, products: pd.DataFrame, prefs: pd.DataFrame) -> pd.DataFrame:
        rng = self._rng(3)
        rows = []
        for r in products.itertuples(index=False):
            spec = TYPE_SPECS[r.product_type]
            align = preference_alignment(r.product_type, r.colour, r.design_style, float(r.list_price), prefs).score
            appeal = float(np.clip(rng.normal(0, 0.22), -0.5, 0.5))
            base = (6.0 * spec["pop"] * COLOUR_POP.get(r.colour, 0.8) * STYLE_POP.get(r.design_style, 0.85)
                    * (0.55 + 0.9 * align) * np.exp(appeal) * np.exp(rng.normal(0, 0.12)))
            rows.append(dict(
                product_id=r.product_id, base_daily=round(float(base), 4),
                rain_sens=round(float(spec["rain"] * np.exp(rng.normal(0, 0.12))), 3),
                price_elast=round(float(spec["elast"] * np.exp(rng.normal(0, 0.10))), 3),
                sun_sens=spec["sun"], visual_appeal=round(appeal, 4), pref_alignment=round(align, 4),
                ref_price=spec["price"], list_price=float(r.list_price),
            ))
        return pd.DataFrame(rows)

    # ---- main --------------------------------------------------------------------
    def generate(self) -> DatasetBundle:
        cfg = self.cfg
        dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
        products, extra = self._build_products()
        prefs = self._build_preferences()
        weather = self._build_weather(dates)
        params = self._product_params(products, prefs).set_index("product_id")
        rain = weather["rainfall_mm"].to_numpy()
        tmax = weather["temperature_max"].to_numpy()
        sales_rng, sup_rng, mkt_rng = self._rng(4), self._rng(5), self._rng(7)

        # --- suppliers & prices (existing products only) ---
        suppliers = pd.DataFrame(_SUPPLIERS[: max(1, min(cfg.n_suppliers, len(_SUPPLIERS)))],
                                 columns=["supplier_id", "supplier_name", "price_multiplier", "reliability", "lead_time_days", "moq"])
        existing = products[products["product_group"] == GROUP_EXISTING]
        quote_idx = np.arange(cfg.n_days - 1, -1, -cfg.supplier_quote_every_days)[::-1]
        sup_rows: list[pd.DataFrame] = []
        wholesale_base: dict[str, float] = {}
        for r in existing.itertuples(index=False):
            base_w = float(r.list_price) * float(sup_rng.uniform(0.46, 0.57))
            wholesale_base[r.product_id] = base_w
            for s in suppliers.itertuples(index=False):
                x = np.zeros(cfg.n_days)
                for i in range(1, cfg.n_days):
                    x[i] = 0.93 * x[i - 1] + sup_rng.normal(0, 0.012)
                doy = dates.day_of_year.values
                bump = 0.06 * np.sin(2 * np.pi * (doy - 60) / 365.25)
                shock = np.zeros(cfg.n_days)
                for _ in range(2):
                    k = int(sup_rng.integers(30, cfg.n_days - 30))
                    shock[k:] += float(sup_rng.normal(0, 0.03))
                price = base_w * s.price_multiplier * np.exp(x + bump + shock) * (1 + 0.03 * np.arange(cfg.n_days) / 365.0)
                q = quote_idx
                lead = np.clip(s.lead_time_days + sup_rng.choice([-1, 0, 0, 0, 1], size=len(q)), 1, None)
                rel_ = np.clip(s.reliability + sup_rng.normal(0, 0.015, len(q)) + float(sup_rng.normal(0, 0.01)), 0.5, 0.995)
                moq_f = 1 if sup_rng.random() < 0.7 else 2
                sup_rows.append(pd.DataFrame(dict(
                    date=dates[q].strftime("%Y-%m-%d"), supplier_id=s.supplier_id, product_id=r.product_id,
                    wholesale_price=price[q].round(2), minimum_order_quantity=int(s.moq * moq_f),
                    delivery_lead_time=lead.astype(int), supplier_reliability=rel_.round(3))))
        supplier_prices = pd.concat(sup_rows, ignore_index=True).sort_values(["date", "supplier_id", "product_id"]).reset_index(drop=True)

        # --- sales and inventory ---
        sales_rows, inv_rows = [], []
        global_promo = np.zeros(cfg.n_days)
        for _ in range(max(2, cfg.n_days // 180)):
            k = int(sales_rng.integers(10, max(11, cfg.n_days - 10)))
            global_promo[k:k + 5] = 1
        # primary supplier = best weighted (cheap & reliable)
        sup_best = suppliers.sort_values(["reliability", "price_multiplier"], ascending=[False, True]).iloc[0]
        for r in existing.itertuples(index=False):
            pid = r.product_id
            par = params.loc[pid].to_dict()
            promo = global_promo.copy()
            for _ in range(int(sales_rng.integers(max(2, cfg.n_days // 140), max(3, cfg.n_days // 90)))):
                k = int(sales_rng.integers(0, max(1, cfg.n_days - 10)))
                promo[k:k + int(sales_rng.integers(4, 10))] = 1
            disc = np.where(promo > 0, sales_rng.uniform(0.10, 0.22), 0.0)
            drift = 1 + 0.04 * np.arange(cfg.n_days) / 365.0
            step = np.ones(cfg.n_days)
            for _ in range(2):
                k = int(sales_rng.integers(40, max(41, cfg.n_days - 40)))
                step[k:] *= float(sales_rng.choice([0.95, 1.05]))
            price = np.round(float(r.list_price) * drift * step * (1 - disc), 2)
            lam = self._expected_demand(par, dates, rain, tmax, price, par["ref_price"], promo, cfg.annual_growth)
            k = cfg.demand_noise_k
            lam_n = lam * sales_rng.gamma(k, 1.0 / k, size=cfg.n_days)
            demand = sales_rng.poisson(lam_n)
            mean_d = float(np.mean(lam))
            lead = int(sup_best.lead_time_days)
            moq = int(sup_best.moq)
            reorder = int(np.ceil(mean_d * (lead + 1) * float(sales_rng.uniform(0.65, 1.0))))
            order_up_to = reorder + int(np.ceil(mean_d * 7))
            capacity = int(np.ceil(order_up_to * 1.7))
            stock = order_up_to
            pipeline: dict[int, int] = {}
            on_order = 0
            for d in range(cfg.n_days):
                opening = stock
                arrived = pipeline.pop(d, 0)
                on_order -= arrived
                avail = opening + arrived
                sold = int(min(demand[d], avail))
                closing = avail - sold
                if closing + on_order <= reorder:
                    qty = max(moq, order_up_to - (closing + on_order))
                    qty = int(min(qty, max(capacity - (closing + on_order), 0)))
                    if qty >= min(moq, capacity) and qty > 0:
                        delay = lead + (int(sales_rng.integers(2, 5)) if sales_rng.random() > sup_best.reliability else 0)
                        pipeline[d + delay] = pipeline.get(d + delay, 0) + qty
                        on_order += qty
                inv_rows.append((dates[d].strftime("%Y-%m-%d"), pid, opening, arrived, sold, closing, reorder, capacity))
                sales_rows.append((dates[d].strftime("%Y-%m-%d"), pid, int(demand[d]), sold, float(price[d]), round(sold * float(price[d]), 2),
                                   int(promo[d]), int(demand[d] > sold)))
                stock = closing
        daily_sales = pd.DataFrame(sales_rows, columns=["date", "product_id", "units_demanded", "units_sold", "selling_price",
                                                        "revenue", "promotion_active", "stockout_indicator"])
        inventory = pd.DataFrame(inv_rows, columns=["date", "product_id", "opening_stock", "purchased_quantity", "units_sold",
                                                    "closing_stock", "reorder_level", "storage_capacity"])

        # --- reference (noise-free) shop-equivalent monthly demand for every product ---
        truth = []
        zero = np.zeros(cfg.n_days)
        for r in products.itertuples(index=False):
            par = params.loc[r.product_id].to_dict()
            price_ref = np.full(cfg.n_days, float(r.list_price))
            lam = self._expected_demand(par, dates, rain, tmax, price_ref, par["ref_price"], zero, cfg.annual_growth, trend=False)
            truth.append(dict(product_id=r.product_id, true_monthly_units=round(float(np.mean(lam) * 30.4375), 2)))
        ground_truth = params.reset_index().merge(pd.DataFrame(truth), on="product_id")

        # --- competitor market ---
        comp = products[products["product_group"] == GROUP_COMPETITOR]
        gt_idx = ground_truth.set_index("product_id")
        pos_q = {"Budget": (45, 3.6), "Mid-range": (62, 4.0), "Premium": (80, 4.4), "Luxury": (90, 4.6)}
        comp_rows = []
        data_date = dates[-1].strftime("%Y-%m-%d")
        for r in comp.itertuples(index=False):
            position = extra[r.product_id]["position"]
            qmean, rmean = pos_q[position]
            true_units = float(gt_idx.loc[r.product_id, "true_monthly_units"])
            comp_rows.append(dict(
                competitor_id=COMPETITOR_BRANDS.get(extra[r.product_id]["brand"], "C99"), competitor_brand=extra[r.product_id]["brand"],
                product_id=r.product_id, product_name=r.product_name, product_type=r.product_type,
                retail_price=round(float(r.list_price), 2),
                estimated_monthly_sales=int(max(5, round(true_units * float(np.exp(mkt_rng.normal(0, 0.18)))))),
                market_position=position,
                product_quality_score=round(float(np.clip(qmean + mkt_rng.normal(0, 5), 20, 99)), 1),
                customer_rating=round(float(np.clip(rmean + mkt_rng.normal(0, 0.2), 2.5, 5.0)), 1),
                availability=str(mkt_rng.choice(["In stock", "In stock", "In stock", "Limited", "Out of stock"])),
                data_source="Synthetic - generated by RainBiz", data_date=data_date, synthetic_flag=1,
            ))
        competitor_market = pd.DataFrame(comp_rows)

        # --- financial costs (existing + candidates) ---
        fin_rows = []
        sup_mean = supplier_prices.groupby("product_id")["wholesale_price"].mean()
        rr = self._rng(8)
        for r in existing.itertuples(index=False):
            fin_rows.append(dict(product_id=r.product_id, procurement_or_production_cost=round(float(sup_mean[r.product_id]) * float(sup_rng.uniform(0.96, 1.0)), 2),
                                 packaging_cost=round(float(rr.uniform(0.2, 0.5)), 2), transportation_cost=round(float(rr.uniform(0.3, 0.9)), 2),
                                 marketing_cost_per_unit=round(float(rr.uniform(0.2, 0.7)), 2), storage_cost_per_unit=round(float(rr.uniform(0.1, 0.3)), 2),
                                 other_variable_cost=round(float(rr.uniform(0.05, 0.25)), 2), fixed_launch_cost=0.0))
        cand = products[products["product_group"] == GROUP_CANDIDATE]
        for r in cand.itertuples(index=False):
            m = extra[r.product_id]
            fin_rows.append(dict(product_id=r.product_id, procurement_or_production_cost=m["prod_cost"], packaging_cost=m["pack"],
                                 transportation_cost=m["transport"], marketing_cost_per_unit=m["mkt_unit"], storage_cost_per_unit=m["storage"],
                                 other_variable_cost=m["other"], fixed_launch_cost=float(m["fixed_launch"])))
        financial_costs = pd.DataFrame(fin_rows)

        # --- brand launch scenarios ---
        end = dates[-1]
        launch_base = (end + pd.offsets.MonthBegin(1))
        sc_rows = []
        for i, r in enumerate(cand.itertuples(index=False)):
            m = extra[r.product_id]
            est = int(round(float(gt_idx.loc[r.product_id, "true_monthly_units"]) * float(mkt_rng.uniform(0.85, 1.15))))
            sc_rows.append(dict(
                candidate_id=f"LAUNCH-{i + 1:02d}", proposed_brand=CANDIDATE_BRAND, product_id=r.product_id, proposed_selling_price=float(r.list_price),
                expected_marketing_budget=float(m["mkt_budget"]), initial_investment=float(m["invest"]),
                expected_launch_month=(launch_base + pd.DateOffset(months=i % 3)).strftime("%Y-%m"),
                target_customer_segment=m["segment"], estimated_monthly_sales=est, scenario_description=m["desc"]))
        scenarios = pd.DataFrame(sc_rows)

        # image_metadata is produced by the image pipeline; products carry the link.
        tables = {
            "products": products,
            "daily_sales": daily_sales,
            "weather_daily": weather,
            "supplier_prices": supplier_prices,
            "inventory_daily": inventory,
            "competitor_market": competitor_market,
            "customer_preferences": prefs,
            "financial_costs": financial_costs,
            "brand_launch_scenarios": scenarios,
            "suppliers": suppliers,
        }
        return DatasetBundle(tables=tables, ground_truth=ground_truth, config=cfg)


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------
def write_bundle(bundle: DatasetBundle, numerical_dir: Path | None = None) -> dict[str, Any]:
    """Write CSV files, ground truth and a manifest (with dataset version hash). Returns the manifest."""
    numerical_dir = numerical_dir or PATHS.numerical
    numerical_dir.mkdir(parents=True, exist_ok=True)
    PATHS.annotations.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, df in bundle.tables.items():
        df.to_csv(numerical_dir / f"{name}.csv", index=False)
        hashes[name] = hash_dataframe(df)
    bundle.ground_truth.to_csv(PATHS.ground_truth, index=False)
    version = hash_dataframe(pd.DataFrame({"k": list(hashes), "v": list(hashes.values())}))[:12]
    manifest = {
        "dataset_version": version,
        "schema_version": DATASET_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": True,
        "generator_config": bundle.config.to_dict(),
        "row_counts": {k: int(len(v)) for k, v in bundle.tables.items()},
        "table_hashes": hashes,
        "notice": "All numerical tables are SYNTHETIC. They are not real market research.",
    }
    PATHS.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_manifest() -> dict[str, Any] | None:
    if PATHS.manifest.exists():
        try:
            return json.loads(PATHS.manifest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None
