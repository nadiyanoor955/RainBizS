"""Application service layer: loads data/models once and exposes the business operations.

Both the Streamlit pages and the AI assistant's tools call these methods, so there is exactly one
implementation of every calculation (the assistant never computes numbers itself).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.business import feasibility_engine as fe
from src.business import inventory_engine as ie
from src.business import market_engine as me
from src.business import supplier_engine as se
from src.data.generator import load_manifest
from src.data.preprocessing import preference_alignment
from src.data.weather_api import WeatherAPIError, WeatherLocation, fetch_forecast
from src.database.repository import Repository
from src.models.cold_start import DAYS_PER_MONTH, ColdStartPredictor
from src.models.forecasting import (BASELINES, ForecastEngine, ForecastResult, WeatherPlan, climatology_plan, load_registry, open_meteo_plan,
                                    scenario_plan, weather_demand_analysis)
from src.pipeline import active_encoder
from src.utils.config import PATHS, load_settings, resolve
from src.utils.helpers import get_logger
from src.vision import similarity as sim
from src.vision.feature_extractor import EmbeddingSet, encode_uploaded, load_embeddings
from src.vision.image_processor import ImageValidationError, load_image

log = get_logger("services")


def data_token() -> tuple:
    """Cheap fingerprint of everything the cached context depends on (DB, manifest, models, embeddings, settings)."""
    def m(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    return (m(PATHS.db_path), m(PATHS.manifest), m(PATHS.models / "forecast_registry.json"), m(PATHS.models / "cold_start_models.joblib"),
            m(PATHS.settings_file), tuple(sorted(m(p) for p in PATHS.processed.glob("embeddings_*.npz"))))


@dataclass
class AppContext:
    settings: dict
    repo: Repository
    products: pd.DataFrame
    sales: pd.DataFrame
    weather: pd.DataFrame
    prefs: pd.DataFrame
    competitors: pd.DataFrame
    supplier_prices: pd.DataFrame
    inventory: pd.DataFrame
    costs: pd.DataFrame
    scenarios: pd.DataFrame
    manifest: dict | None
    encoder: str
    embeddings: EmbeddingSet | None
    engine: ForecastEngine
    predictor: ColdStartPredictor
    _cand_emb: dict[str, np.ndarray | None] = field(default_factory=dict)
    _fc_cache: dict[tuple, ForecastResult] = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def load(cls, settings: dict | None = None) -> "AppContext":
        settings = settings or load_settings()
        repo = Repository()
        products = repo.products()
        enc = active_encoder(settings)
        es = load_embeddings(enc) or load_embeddings("hog_color")
        enc = es.encoder if es is not None else enc
        emb = es.by_product() if es is not None else None
        sales, weather = repo.sales(), repo.weather()
        return cls(settings, repo, products, sales, weather, repo.preferences(), repo.competitor_market(), repo.supplier_prices(), repo.inventory(),
                   repo.financial_costs(), repo.scenarios(), load_manifest(), enc, es, ForecastEngine(sales, weather, products, emb), ColdStartPredictor())

    # ------------------------------------------------------------------ basics
    @property
    def currency(self) -> str:
        return self.settings["general"]["currency_symbol"]

    @property
    def last_date(self) -> pd.Timestamp:
        return pd.to_datetime(self.sales["date"]).max()

    @property
    def synthetic(self) -> bool:
        return bool(self.manifest.get("synthetic", True)) if self.manifest else True

    def shop_products(self) -> pd.DataFrame:
        return self.products[self.products["product_group"] == "Existing"]

    def product_name(self, pid: str) -> str:
        r = self.products[self.products["product_id"] == pid]
        return str(r["product_name"].iloc[0]) if len(r) else pid

    def comp_table(self) -> pd.DataFrame:
        comp = self.repo.competitor_market()
        self.competitors = comp
        return me.competitor_table(comp, self.products, as_of=str(self.last_date.date()), stale_after_days=self.settings["market"]["stale_after_days"])

    # ------------------------------------------------------------------ weather plans
    def weather_plan(self, source: str, horizon: int, scenario: str = "normal") -> WeatherPlan:
        start = self.last_date + pd.Timedelta(days=1)
        if source == "scenario":
            return scenario_plan(self.weather, start, horizon, scenario)
        if source == "open_meteo":
            try:
                loc = WeatherLocation.from_settings(self.settings)
                fc = fetch_forecast(loc, days=16, cache_hours=float(self.settings["weather"]["forecast_cache_hours"]))
                days = pd.date_range(start, periods=horizon)
                have = pd.to_datetime(fc["date"])
                if not ((have >= days[0]) & (have <= days[-1])).any():
                    p = climatology_plan(self.weather, start, horizon)
                    p.notes.append(f"Live forecast covers {have.min().date()}..{have.max().date()}, which does not overlap the forecast window "
                                   f"({days[0].date()}..{days[-1].date()}) because the sales history ends on {self.last_date.date()}. Using climatology instead.")
                    p.label = "Climatology (Open-Meteo forecast not aligned with the data)"
                    return p
                return open_meteo_plan(self.weather, start, horizon, fc)
            except WeatherAPIError as exc:
                p = climatology_plan(self.weather, start, horizon)
                p.notes.append(f"Open-Meteo unavailable ({exc}). Using climatology instead.")
                p.label = "Climatology (Open-Meteo unavailable)"
                return p
        return climatology_plan(self.weather, start, horizon)

    # ------------------------------------------------------------------ forecasting
    def forecast(self, product_id: str, horizon: int, model_key: str | None = None, weather_source: str = "climatology",
                 scenario: str = "normal") -> ForecastResult:
        key = (product_id, horizon, model_key or self.engine.default_model(), weather_source, scenario, self.last_date)
        if key not in self._fc_cache:
            plan = self.weather_plan(weather_source, horizon, scenario)
            self._fc_cache[key] = self.engine.forecast(product_id, horizon, model_key, plan)
        return self._fc_cache[key]

    # ------------------------------------------------------------------ suppliers
    def supplier_view(self, product_id: str) -> dict[str, Any]:
        s = self.settings["supplier"]
        st = se.supplier_stats(self.supplier_prices, product_id)
        sc = se.scorecard(st, s["weight_price"], s["weight_reliability"], s["weight_lead_time"])
        pos = se.price_position(self.supplier_prices, product_id, s["favourable_percentile"], s["unfavourable_percentile"], s["recent_window_days"])
        return {"stats": st, "scorecard": sc, "position": pos}

    # ------------------------------------------------------------------ inventory
    def inventory_state(self, product_id: str) -> dict[str, float]:
        inv = self.inventory[self.inventory["product_id"] == product_id].sort_values("date")
        last = inv.iloc[-1]
        return {"on_hand": float(last["closing_stock"]), "reorder_level": float(last["reorder_level"]), "storage_capacity": float(last["storage_capacity"]),
                "as_of": str(last["date"])}

    def inventory_inputs(self, product_id: str, budget: float | None = None, supplier_id: str | None = None, on_order: float | None = None,
                         model_key: str | None = None, weather_source: str = "climatology", scenario: str = "normal") -> tuple[ie.InventoryInputs, dict[str, Any]]:
        cfg = self.settings["inventory"]
        view = self.supplier_view(product_id)
        sc = view["scorecard"]
        if sc.empty:
            raise ValueError(f"No supplier quotes available for {product_id}")
        row = sc[sc["supplier_id"] == supplier_id].iloc[0] if supplier_id and (sc["supplier_id"] == supplier_id).any() else sc.iloc[0]
        H = int(self.engine.registry["max_horizon"]) if self.engine.registry else 30
        fc = self.forecast(product_id, H, model_key, weather_source, scenario)
        f = fc.frame
        sigma = ((f["upper"] - f["lower"]) / (2 * 1.2816)).clip(lower=0.5).to_numpy()
        st = self.inventory_state(product_id)
        inp = ie.InventoryInputs(
            product_id, f["prediction"].to_numpy(), sigma, st["on_hand"], float(cfg["default_on_order"] if on_order is None else on_order), st["reorder_level"],
            st["storage_capacity"], int(round(row["latest_lead_time_days"])), int(row["latest_moq"]), float(row["current_price"]),
            float(cfg["purchasing_budget"] if budget is None else budget), float(cfg["service_level"]), int(cfg["coverage_days"]),
            int(cfg["overstock_cover_days"]), int(cfg["shortage_cover_days"]))
        info = {"supplier_id": row["supplier_id"], "supplier_name": row["supplier_name"], "forecast": fc, "inventory_state": st}
        return inp, info

    def inventory_recommendation(self, product_id: str, **kw: Any) -> dict[str, Any]:
        inp, info = self.inventory_inputs(product_id, **kw)
        rec = ie.recommend(inp)
        return {"recommendation": rec, "inputs": inp, **info}

    def inventory_plan(self, budget: float | None = None, **kw: Any) -> pd.DataFrame:
        inputs = [self.inventory_inputs(p, budget=budget, **kw)[0] for p in self.shop_products()["product_id"]]
        plan = ie.portfolio_plan(inputs, float(self.settings["inventory"]["purchasing_budget"] if budget is None else budget))
        plan.insert(1, "product_name", plan["product_id"].map(self.product_name))
        return plan

    # ------------------------------------------------------------------ candidates & market
    def candidate_refs(self) -> dict[str, str]:
        refs = {r.product_id: f"{r.product_id} - {r.product_name} (sample concept)" for r in self.products[self.products["product_group"] == "New-Brand Candidate"].itertuples()}
        uc = self.repo.list_candidate_products()
        brands = self.repo.list_brands().set_index("brand_id")["brand_name"].to_dict() if len(uc) else {}
        for r in uc.itertuples():
            refs[r.candidate_product_id] = f"{r.candidate_product_id} - {r.product_name} ({brands.get(r.brand_id, 'brand')})"
        return refs

    def candidate_embedding(self, ref: str) -> np.ndarray | None:
        if ref in self._cand_emb:
            return self._cand_emb[ref]
        emb = None
        if self.embeddings is not None and ref in self.embeddings.by_product():
            emb = self.embeddings.by_product()[ref]
        elif ref.startswith("UC-"):
            vecs = []
            for r in self.repo.images(candidate_product_id=ref).itertuples():
                try:
                    vecs.append(encode_uploaded(load_image(resolve(r.image_path)), self.encoder, bool(self.settings["vision"]["allow_model_download"])))
                except (ImageValidationError, Exception) as exc:  # noqa: BLE001 - an unreadable upload must not break the assessment
                    log.warning("Could not embed %s: %s", r.image_path, exc)
            if vecs:
                v = np.mean(vecs, axis=0)
                emb = v / max(np.linalg.norm(v), 1e-9)
        self._cand_emb[ref] = emb
        return emb

    def resolve_candidate(self, ref: str) -> tuple[dict[str, Any], np.ndarray | None]:
        if ref in set(self.products["product_id"]):
            spec = me.spec_from_catalogue(ref, self.products, self.costs, self.scenarios)
            spec.setdefault("horizon_months", self.settings["feasibility"]["horizon_months"])
            return spec, self.candidate_embedding(ref)
        cand = self.repo.list_candidate_products()
        row = cand[cand["candidate_product_id"] == ref]
        if row.empty:
            raise ValueError(f"Unknown candidate '{ref}'. Use list_candidates to see valid references.")
        brands = self.repo.list_brands()
        brand = brands[brands["brand_id"] == row.iloc[0]["brand_id"]].iloc[0]
        return me.spec_from_db_candidate(row.iloc[0], brand), self.candidate_embedding(ref)

    def unit_pool(self) -> pd.Series:
        shop = self.sales.groupby("product_id")["units_sold"].mean() * DAYS_PER_MONTH
        comp = self.competitors.set_index("product_id")["estimated_monthly_sales"].dropna()
        return pd.concat([shop, comp])

    def assess(self, spec: dict[str, Any], embedding: np.ndarray | None, basis: str = "model") -> dict[str, Any]:
        """Complete market + financial + feasibility assessment for a candidate spec."""
        ct = self.comp_table()
        s = self.settings
        spec = {**spec}
        spec.setdefault("horizon_months", s["feasibility"]["horizon_months"])
        spec.setdefault("other_fixed_opex_per_month", s["feasibility"]["other_fixed_opex_per_month"])
        spec["windproof"] = int(spec.get("windproof", 0) or 0)
        demand = me.demand_assessment(spec, ct, self.prefs, self.sales, self.shop_products(), self.predictor if self.predictor.ready else None, embedding, s, basis)
        pp = me.price_positioning(float(spec["price"]), ct, spec["product_type"])
        inten = me.competitor_intensity(spec, ct)
        dif = me.differentiation(spec, ct, self.embeddings, embedding, self.products)
        al = preference_alignment(spec["product_type"], spec["colour"], spec["design_style"], float(spec["price"]), self.prefs)
        seasonal = me.seasonal_index(self.sales).to_dict()
        res = fe.evaluate(spec, demand, ct, pp, inten, dif, al.score, self.unit_pool(), seasonal, s, self.synthetic)
        res["market"] = {"price_positioning": pp, "intensity": inten, "differentiation": dif,
                         "preference_alignment": {"score": al.score, "best_segment": al.best_segment, "by_segment": al.by_segment.to_dict(orient="records")},
                         "closest_competitors": me.closest_competitors(spec, ct, self.embeddings, embedding, self.products).to_dict(orient="records")}
        res["spec"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in spec.items() if k not in ("embedding",)}
        res["synthetic_data"] = self.synthetic
        return res

    # ------------------------------------------------------------------ misc analytics
    def weather_effect(self) -> dict[str, Any]:
        return weather_demand_analysis(self.sales, self.weather)

    def registry(self) -> dict | None:
        return load_registry()

    def research_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in ("forecast_metrics", "forecast_significance", "coldstart_metrics", "coldstart_candidates", "forecast_weather_robustness"):
            p = PATHS.research_results / f"{name}.csv"
            out[name] = pd.read_csv(p) if p.exists() else None
        return out
