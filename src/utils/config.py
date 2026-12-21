"""Central configuration for RainBiz.

* All file-system locations are derived from the project root with ``pathlib`` (no absolute paths).
* Editable settings live in ``config/settings.json`` and are merged over ``DEFAULT_SETTINGS``.
* Secrets (OpenAI key) are read from the environment / ``.env`` only and are never written to disk by the app.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT: Path = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)

APP_NAME = "RainBiz"
APP_VERSION = "1.0.0"
DATASET_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class Paths:
    """All project paths in one place."""

    root: Path = ROOT
    dataset: Path = ROOT / "dataset"
    numerical: Path = ROOT / "dataset" / "numerical"
    images: Path = ROOT / "dataset" / "images"
    annotations: Path = ROOT / "dataset" / "annotations"
    processed: Path = ROOT / "dataset" / "processed"
    models: Path = ROOT / "models"
    research: Path = ROOT / "research"
    research_results: Path = ROOT / "research" / "results"
    docs: Path = ROOT / "docs"
    uploads: Path = ROOT / "uploads"
    backups: Path = ROOT / "backups"
    config_dir: Path = ROOT / "config"
    settings_file: Path = ROOT / "config" / "settings.json"
    db_path: Path = ROOT / "rainbiz.db"
    manifest: Path = ROOT / "dataset" / "annotations" / "dataset_manifest.json"
    ground_truth: Path = ROOT / "dataset" / "annotations" / "synthetic_ground_truth.csv"
    image_manifest: Path = ROOT / "dataset" / "annotations" / "generated_image_hashes.json"
    image_metadata: Path = ROOT / "dataset" / "annotations" / "image_metadata.csv"

    def ensure(self) -> None:
        for p in (self.dataset, self.numerical, self.images, self.annotations, self.processed, self.models,
                  self.research, self.research_results, self.docs, self.uploads, self.backups, self.config_dir):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()


def rel(path: Path | str) -> str:
    """Return a project-relative POSIX path string (portable across machines)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def resolve(rel_path: str | Path) -> Path:
    """Inverse of :func:`rel`."""
    p = Path(rel_path)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------------------
# Default, user-editable settings
# --------------------------------------------------------------------------------------
DEFAULT_SETTINGS: dict[str, Any] = {
    "general": {
        "currency_symbol": "$",
        "business_name": "My Umbrella Shop",
    },
    "generator": {
        "seed": 42,
        "start_date": "2024-12-15",  # 730 days -> ends 2026-12-14
        "n_days": 730,
        "n_existing": 10,
        "n_competitor": 10,
        "n_candidate": 5,
        "n_suppliers": 3,
        "n_segments": 7,
        "images_per_product": 3,
        "supplier_quote_every_days": 7,
        "climate_profile": "tropical_monsoon",  # or temperate_oceanic
        "demand_noise_k": 14.0,
        "annual_growth": 0.08,
    },
    "weather": {
        "location_name": "Dhaka, Bangladesh",
        "latitude": 23.8103,
        "longitude": 90.4125,
        "timezone": "auto",
        "forecast_cache_hours": 3,
    },
    "forecasting": {
        "max_horizon": 30,
        "val_frac": 0.15,
        "test_frac": 0.15,
        "origin_stride": 3,
        "rf_n_estimators": 150,
        "rf_max_depth": [8, 14],
        "rf_min_samples_leaf": [3, 8],
        "n_visual_components": 6,
        "interval_coverage": 0.80,
        "default_model": "B_RF",
        "target": "units_sold",
    },
    "inventory": {
        "service_level": 0.95,
        "coverage_days": 14,           # how many days beyond lead time the stock should cover
        "purchasing_budget": 4000.0,
        "overstock_cover_days": 45,
        "shortage_cover_days": 3,
        "default_on_order": 0,
    },
    "supplier": {
        "favourable_percentile": 25,
        "unfavourable_percentile": 75,
        "weight_price": 0.55,
        "weight_reliability": 0.30,
        "weight_lead_time": 0.15,
        "recent_window_days": 90,
    },
    "market": {
        "addressable_monthly_units": None,   # None -> derived from data (competitor + shop monthly units)
        "max_achievable_share": 0.15,
        "stale_after_days": 180,
        "ramp_up": [0.35, 0.65, 0.85, 1.0],
        "min_competitor_records": 3,
        "demand_interval_quantiles": [0.2, 0.8],
    },
    "feasibility": {
        "horizon_months": 12,
        "other_fixed_opex_per_month": 0.0,
        "weights": {
            "demand_potential": 0.18,
            "competitor_intensity": 0.10,
            "price_competitiveness": 0.12,
            "differentiation": 0.10,
            "contribution_margin": 0.15,
            "break_even": 0.12,
            "investment": 0.08,
            "risk_exposure": 0.10,
            "data_reliability": 0.05,
        },
        "thresholds": {
            "recommend_score": 68.0,
            "caution_score": 45.0,
            "min_gross_margin_pct": 25.0,
            "min_contribution_margin_pct": 15.0,
            "max_break_even_share_of_base_sales": 0.65,
            "max_investment_payback_months": 12,
            "min_reliability_for_confident": 40.0,
        },
        "scenarios": {
            "conservative": {"sales_multiplier": 0.60, "cost_multiplier": 1.10, "price_multiplier": 0.97, "ramp_delay_months": 1},
            "base": {"sales_multiplier": 1.00, "cost_multiplier": 1.00, "price_multiplier": 1.00, "ramp_delay_months": 0},
            "optimistic": {"sales_multiplier": 1.35, "cost_multiplier": 0.97, "price_multiplier": 1.00, "ramp_delay_months": 0},
        },
    },
    "vision": {
        "encoder": "auto",        # auto | hog_color | resnet18
        "image_size": 224,
        "allow_model_download": False,
    },
    "assistant": {
        "max_tool_rounds": 6,
        "temperature": 0.2,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _env_overrides(settings: dict) -> dict:
    seed = os.getenv("RAINBIZ_SEED")
    if seed and seed.strip().lstrip("-").isdigit():
        settings["generator"]["seed"] = int(seed)
    if os.getenv("RAINBIZ_ALLOW_MODEL_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}:
        settings["vision"]["allow_model_download"] = True
    return settings


def load_settings(path: Path | None = None) -> dict:
    """Load settings (defaults <- settings.json <- environment). Never raises on a bad file."""
    path = path or PATHS.settings_file
    user: dict = {}
    if path.exists():
        try:
            user = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            user = {}
    return _env_overrides(deep_merge(DEFAULT_SETTINGS, user))


def save_settings(settings: dict, path: Path | None = None) -> Path:
    """Persist only values that differ from the defaults, keeping the file small and readable."""
    path = path or PATHS.settings_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_diff(DEFAULT_SETTINGS, settings), indent=2), encoding="utf-8")
    return path


def _diff(base: dict, new: dict) -> dict:
    out: dict = {}
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            d = _diff(base[k], v)
            if d:
                out[k] = d
        elif base.get(k) != v:
            out[k] = v
    return out


def get_setting(settings: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = settings
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


# --------------------------------------------------------------------------------------
# Secrets (environment only)
# --------------------------------------------------------------------------------------
def openai_api_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return key or None


def openai_model() -> str:
    return os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini"


DATA_SOURCE_LABELS = {
    "synthetic": "Synthetic (generated)",
    "observed": "Observed (real)",
    "user": "User-entered assumption",
    "model": "Model-generated estimate",
    "external": "Externally sourced",
}
