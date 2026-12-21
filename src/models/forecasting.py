"""Demand forecasting: numerical (A), weather-aware (B) and multimodal (C) models.

Design (direct multi-horizon, leakage-safe)
-------------------------------------------
Every training/evaluation row is a triple *(product, forecast origin o, horizon h)* predicting demand on
``T = o + h``. Features are split into

* **origin features** - computed only from data observed up to and including ``o`` (lags, rolling means,
  stock-out rate, recent prices, rain in the previous 7 days),
* **target-day features** - calendar, *planned* price/promotion for day ``T`` and (family B/C) the weather
  for day ``T``. Retrospective experiments use observed weather as a stand-in for a perfect weather forecast;
  :func:`ForecastLab.weather_robustness` re-evaluates with noisy forecasts and with climatology only.

Chronological splits are made on the **target date** (train < validation < test), so no future information
is ever used to predict an earlier date.

Feature families
----------------
``A``  sales history + calendar/seasonality + price + promotion (no weather)
``B``  A + weather (rain, temperature, humidity, rain lags, dry-spell length)
``BM`` B + product metadata (ablation: metadata but no image)
``C``  B + product metadata + visual embedding components (multimodal)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.evaluation import (ChronoSplit, assert_no_overlap, block_bootstrap_wape_diff, chronological_split, horizon_group,
                                   metrics, standardized_residual_quantiles)
from src.models.multimodal import ProductFeatureBuilder
from src.utils.config import PATHS
from src.utils.helpers import get_logger, to_jsonable

log = get_logger("forecast")

LAGS = (0, 1, 2, 3, 6, 13, 27)
ROLLS = (7, 14, 28)
WARMUP = 28
BASE_COLS = (["h"] + [f"lag{k}" for k in LAGS] + [f"roll{w}" for w in ROLLS] + ["std7", "stockout7", "snaive"]
             + [f"dow{d}" for d in range(7)] + ["is_weekend", "month_sin", "month_cos", "doy_sin", "doy_cos", "price", "price_ratio", "promo"])
WEATHER_COLS = ["rain", "rain_lag1", "rain_sum3", "tmax", "tmin", "hum", "days_since_rain", "rain7_prior"]
FAMILY_LABELS = {"A": "A - Numerical only", "B": "B - Weather-aware", "BM": "B+meta (ablation)", "C": "C - Multimodal (weather + metadata + visual)"}
ALGOS = {"LR": "Linear Regression", "RF": "Random Forest"}
BASELINES = {"SEASONAL_NAIVE": "Seasonal naive (same weekday, last observed week)", "ROLLING_MEAN7": "Rolling 7-day mean"}


# --------------------------------------------------------------------------------------
# Series & feature construction
# --------------------------------------------------------------------------------------
@dataclass
class ProductSeries:
    product_id: str
    dates: pd.DatetimeIndex
    y: np.ndarray
    y_demand: np.ndarray
    stockout: np.ndarray
    price: np.ndarray
    promo: np.ndarray
    rain: np.ndarray
    tmax: np.ndarray
    tmin: np.ndarray
    hum: np.ndarray
    n_hist: int

    def weather_arrays(self) -> dict[str, np.ndarray]:
        return {"rain": self.rain, "tmax": self.tmax, "tmin": self.tmin, "hum": self.hum}


def _days_since_rain(rain: np.ndarray, thresh: float = 1.0) -> np.ndarray:
    """Days elapsed since the last day with rain >= thresh, strictly before each day."""
    out = np.zeros(len(rain))
    for i in range(1, len(rain)):
        out[i] = 0 if rain[i - 1] >= thresh else out[i - 1] + 1
    return out


def build_series(sales: pd.DataFrame, weather: pd.DataFrame, product_ids: list[str], target: str = "units_sold",
                 future_weather: pd.DataFrame | None = None, future_price: dict[str, float] | None = None,
                 future_promo: dict[str, np.ndarray] | None = None) -> dict[str, ProductSeries]:
    """Assemble aligned daily arrays per product; optionally append future days (exogenous only)."""
    w = weather.copy()
    w["date"] = pd.to_datetime(w["date"])
    w = w.set_index("date").sort_index()
    out: dict[str, ProductSeries] = {}
    for pid in product_ids:
        s = sales[sales["product_id"] == pid].copy()
        if s.empty:
            continue
        s["date"] = pd.to_datetime(s["date"])
        s = s.set_index("date").sort_index()
        idx = s.index
        wh = w.reindex(idx)
        n = len(idx)
        y = s[target].to_numpy(float)
        yd = s["units_demanded"].to_numpy(float)
        so = s["stockout_indicator"].to_numpy(float)
        price = s["selling_price"].to_numpy(float)
        promo = s["promotion_active"].to_numpy(float)
        rain, tmax, tmin, hum = (wh[c].to_numpy(float) for c in ("rainfall_mm", "temperature_max", "temperature_min", "humidity"))
        dates = idx
        if future_weather is not None and len(future_weather):
            fw = future_weather.copy()
            fw["date"] = pd.to_datetime(fw["date"])
            fdates = pd.DatetimeIndex(fw["date"])
            m = len(fdates)
            dates = idx.append(fdates)
            nan = np.full(m, np.nan)
            y, yd, so = np.r_[y, nan], np.r_[yd, nan], np.r_[so, nan]
            base_price = float((future_price or {}).get(pid, np.median(price[-30:])))
            price = np.r_[price, np.full(m, base_price)]
            fp = (future_promo or {}).get(pid)
            promo = np.r_[promo, fp if fp is not None else np.zeros(m)]
            rain = np.r_[rain, fw["rain"].to_numpy(float)]
            tmax = np.r_[tmax, fw["tmax"].to_numpy(float)]
            tmin = np.r_[tmin, fw["tmin"].to_numpy(float)]
            hum = np.r_[hum, fw["hum"].to_numpy(float)]
        out[pid] = ProductSeries(pid, dates, y, yd, so, price, promo, rain, tmax, tmin, hum, n)
    return out


def _origin_features(ser: ProductSeries) -> dict[str, np.ndarray]:
    n = ser.n_hist
    y = pd.Series(ser.y[:n])
    f: dict[str, np.ndarray] = {}
    for k in LAGS:
        f[f"lag{k}"] = y.shift(k).to_numpy()
    for w in ROLLS:
        f[f"roll{w}"] = y.rolling(w).mean().to_numpy()
    f["std7"] = y.rolling(7).std().to_numpy()
    f["stockout7"] = pd.Series(ser.stockout[:n]).rolling(7).mean().to_numpy()
    f["price_med90"] = pd.Series(ser.price[:n]).rolling(90, min_periods=7).median().to_numpy()
    f["rain7_prior"] = pd.Series(ser.rain[:n]).rolling(7, min_periods=1).sum().to_numpy()
    return f


def build_rows(ser: ProductSeries, origins: np.ndarray, horizons: np.ndarray, max_target_idx: int | None = None,
               weather: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Vectorised construction of (origin x horizon) feature rows for one product."""
    wx = weather or ser.weather_arrays()
    last = len(ser.dates) - 1 if max_target_idx is None else max_target_idx
    O, H = np.meshgrid(origins, horizons, indexing="ij")
    O, H = O.ravel(), H.ravel()
    T = O + H
    keep = T <= last
    O, H, T = O[keep], H[keep], T[keep]
    of = _origin_features(ser)
    d = ser.dates
    tdates = d[T]
    cols: dict[str, Any] = {
        "product_id": ser.product_id, "origin_date": d[O], "target_date": tdates, "h": H.astype(float),
        "y_true": ser.y[T], "y_demand": ser.y_demand[T],
    }
    for k in LAGS:
        cols[f"lag{k}"] = of[f"lag{k}"][O]
    for w in ROLLS:
        cols[f"roll{w}"] = of[f"roll{w}"][O]
    cols["std7"] = of["std7"][O]
    cols["stockout7"] = of["stockout7"][O]
    snaive_idx = T - 7 * np.ceil(H / 7).astype(int)
    cols["snaive"] = ser.y[snaive_idx]
    dow = tdates.day_of_week.to_numpy()
    for k in range(7):
        cols[f"dow{k}"] = (dow == k).astype(float)
    cols["is_weekend"] = (dow >= 5).astype(float)
    m = tdates.month.to_numpy()
    doy = tdates.day_of_year.to_numpy()
    cols["month_sin"], cols["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    cols["doy_sin"], cols["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    cols["price"] = ser.price[T]
    cols["price_ratio"] = ser.price[T] / np.where(np.isnan(of["price_med90"][O]) | (of["price_med90"][O] <= 0), ser.price[T], of["price_med90"][O])
    cols["promo"] = ser.promo[T]
    rain = wx["rain"]
    rain_lag1 = np.r_[rain[:1], rain[:-1]]
    rain_sum3 = pd.Series(rain).rolling(3, min_periods=1).sum().to_numpy()
    dsr = _days_since_rain(rain)
    cols["rain"], cols["rain_lag1"], cols["rain_sum3"] = rain[T], rain_lag1[T], rain_sum3[T]
    cols["tmax"], cols["tmin"], cols["hum"] = wx["tmax"][T], wx["tmin"][T], wx["hum"][T]
    cols["days_since_rain"] = dsr[T]
    cols["rain7_prior"] = of["rain7_prior"][O]
    df = pd.DataFrame(cols)
    return df


# --------------------------------------------------------------------------------------
# Weather plans for future days
# --------------------------------------------------------------------------------------
@dataclass
class WeatherPlan:
    trajectories: list[pd.DataFrame]   # each: date, rain, tmax, tmin, hum
    label: str
    source: str                         # climatology | scenario | open_meteo
    notes: list[str] = field(default_factory=list)

    def expected(self) -> pd.DataFrame:
        stack = np.stack([t[["rain", "tmax", "tmin", "hum"]].to_numpy() for t in self.trajectories])
        out = self.trajectories[0][["date"]].copy()
        for i, c in enumerate(["rain", "tmax", "tmin", "hum"]):
            out[c] = stack[:, :, i].mean(axis=0)
        return out


def _traj_frame(dates: pd.DatetimeIndex, rain, tmax, tmin, hum) -> pd.DataFrame:
    return pd.DataFrame({"date": dates, "rain": rain, "tmax": tmax, "tmin": tmin, "hum": hum})


def climatology_plan(hist_weather: pd.DataFrame, start: pd.Timestamp, horizon: int, n_traj: int = 40, seed: int = 0,
                     rain_multiplier: float = 1.0, window: int = 12, label: str | None = None, source: str = "climatology",
                     rain_quantiles: tuple[float, float] | None = None) -> WeatherPlan:
    """Block-bootstrap of historical weather aligned by day-of-year (keeps wet/dry persistence)."""
    rng = np.random.default_rng(seed)
    hw = hist_weather.copy()
    hw["date"] = pd.to_datetime(hw["date"])
    hw = hw.sort_values("date").reset_index(drop=True)
    fdates = pd.date_range(start, periods=horizon, freq="D")
    n = len(hw)
    doy_h = hw["date"].dt.day_of_year.to_numpy()
    target = fdates[0].day_of_year
    diff = np.abs(((doy_h - target + 183) % 365) - 183)
    starts = np.where((diff <= window) & (np.arange(n) + horizon <= n))[0]
    arr = hw[["rainfall_mm", "temperature_max", "temperature_min", "humidity"]].to_numpy(float)
    if rain_quantiles is not None and len(starts) >= 10:  # keep only the driest / wettest historical periods
        tot = np.array([arr[i:i + horizon, 0].sum() for i in starts])
        lo, hi = np.quantile(tot, rain_quantiles)
        starts = starts[(tot >= lo) & (tot <= hi)]
    trajs = []
    if len(starts) >= 5:
        for s in rng.choice(starts, size=n_traj, replace=True):
            blk = arr[s:s + horizon].copy()
            blk[:, 0] = np.clip(blk[:, 0] * rain_multiplier, 0, 190)
            trajs.append(_traj_frame(fdates, blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3]))
        note = f"{len(trajs)} trajectories resampled from {len(starts)} historical start days within ±{window} days of the season"
    else:  # not enough history: day-wise resampling
        for _ in range(n_traj):
            rows = []
            for fd in fdates:
                dd = np.abs(((doy_h - fd.day_of_year + 183) % 365) - 183)
                cand = np.where(dd <= window)[0]
                cand = cand if len(cand) else np.arange(n)
                rows.append(arr[rng.choice(cand)])
            blk = np.array(rows)
            blk[:, 0] = np.clip(blk[:, 0] * rain_multiplier, 0, 190)
            trajs.append(_traj_frame(fdates, blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3]))
        note = "day-wise resampling (short history)"
    return WeatherPlan(trajs, label or "Seasonal climatology (historical resampling)", source, [note])


def scenario_plan(hist_weather: pd.DataFrame, start: pd.Timestamp, horizon: int, scenario: str, seed: int = 0) -> WeatherPlan:
    """Dry / normal / wet what-if: *normal* = seasonal climatology; *dry* / *wet* = the driest / wettest 30% of historical periods of the same
    length found within +-60 days of this time of year (so the scenarios differ even in a dry season)."""
    if scenario == "normal":
        p = climatology_plan(hist_weather, start, horizon, seed=seed, label="Scenario: normal (typical seasonal weather)", source="scenario")
    else:
        q = (0.0, 0.3) if scenario == "dry" else (0.7, 1.0)
        desc = "driest" if scenario == "dry" else "wettest"
        p = climatology_plan(hist_weather, start, horizon, seed=seed, window=60, rain_quantiles=q,
                             label=f"Scenario: {scenario} ({desc} 30% of historical {horizon}-day periods near this season)", source="scenario")
    p.notes.append("User-selected scenario - not a prediction of actual weather.")
    return p


def open_meteo_plan(hist_weather: pd.DataFrame, start: pd.Timestamp, horizon: int, forecast: pd.DataFrame) -> WeatherPlan:
    """Use a live Open-Meteo forecast for the days it covers and climatology beyond (clearly labelled)."""
    fdates = pd.date_range(start, periods=horizon, freq="D")
    clim = climatology_plan(hist_weather, start, horizon, n_traj=40).expected().set_index("date")
    fc = forecast.copy()
    fc["date"] = pd.to_datetime(fc["date"])
    fc = fc.set_index("date")
    rows, covered = [], 0
    for d in fdates:
        if d in fc.index:
            r = fc.loc[d]
            hum = r["humidity"] if pd.notna(r["humidity"]) else clim.loc[d, "hum"]
            rows.append((d, float(r["rainfall_mm"]), float(r["temperature_max"]), float(r["temperature_min"]), float(hum)))
            covered += 1
        else:
            c = clim.loc[d]
            rows.append((d, float(c["rain"]), float(c["tmax"]), float(c["tmin"]), float(c["hum"])))
    df = pd.DataFrame(rows, columns=["date", "rain", "tmax", "tmin", "hum"])
    label = f"Open-Meteo forecast ({covered} of {horizon} days)" + (" + climatology mean for the rest" if covered < horizon else "")
    return WeatherPlan([df], label, "open_meteo", [f"Source: {forecast['source'].iloc[0]} @ {forecast['location_name'].iloc[0]}"])


# --------------------------------------------------------------------------------------
# Model factory
# --------------------------------------------------------------------------------------
def make_model(algo: str, params: dict[str, Any], seed: int, n_estimators: int = 150):
    if algo == "LR":
        return make_pipeline(StandardScaler(), LinearRegression())
    if algo == "RF":
        return RandomForestRegressor(n_estimators=n_estimators, max_depth=params.get("max_depth"), min_samples_leaf=params.get("min_samples_leaf", 3),
                                     max_features=0.5, n_jobs=-1, random_state=seed)
    raise ValueError(algo)


def _fill(X: pd.DataFrame) -> pd.DataFrame:
    return X.fillna(0.0)


# --------------------------------------------------------------------------------------
# Experiment runner
# --------------------------------------------------------------------------------------
class ForecastLab:
    """Runs the A/B/C forecasting experiments, saves models + reports."""

    def __init__(self, sales: pd.DataFrame, weather: pd.DataFrame, products: pd.DataFrame, embeddings: dict[str, np.ndarray] | None,
                 settings: dict, dataset_version: str = "unknown", encoder: str = "none", models_dir: Path | None = None,
                 results_dir: Path | None = None):
        self.sales, self.weather, self.products = sales, weather, products
        self.embeddings = embeddings
        self.cfg = settings["forecasting"]
        self.seed = int(settings["generator"]["seed"])
        self.dataset_version, self.encoder = dataset_version, encoder
        self.models_dir = models_dir or PATHS.models
        self.results_dir = results_dir or PATHS.research_results
        self.target = self.cfg.get("target", "units_sold")
        self.horizons = np.arange(1, int(self.cfg["max_horizon"]) + 1)
        self.pids = sorted(sales["product_id"].unique().tolist())

    # ---- data -----------------------------------------------------------------
    def prepare(self) -> None:
        self.series = build_series(self.sales, self.weather, self.pids, self.target)
        n = min(s.n_hist for s in self.series.values())
        dates = next(iter(self.series.values())).dates
        self.split = chronological_split(dates, self.cfg["val_frac"], self.cfg["test_frac"])
        stride = int(self.cfg["origin_stride"])
        frames = []
        for ser in self.series.values():
            origins = np.arange(WARMUP, ser.n_hist - 1, stride)
            frames.append(build_rows(ser, origins, self.horizons, max_target_idx=ser.n_hist - 1))
        df = pd.concat(frames, ignore_index=True)
        df["split"] = self.split.label(df["target_date"])
        assert_no_overlap(df["split"].to_numpy(), df["target_date"])
        # product-level features (meta + visual). PCA is unsupervised (no sales) so fitting on the full catalogue is leak-free.
        self.pfb = ProductFeatureBuilder(int(self.cfg["n_visual_components"]), True, bool(self.embeddings)).fit(self.products, self.embeddings or {}, list((self.embeddings or {}).keys()))
        pf = self.pfb.transform(self.products[self.products["product_id"].isin(self.pids)], self.embeddings)
        self.meta_cols, self.vis_cols = self.pfb.meta_columns_, self.pfb.visual_columns_
        self.pf = pf
        df = df.merge(pf.reset_index(), on="product_id", how="left")
        self.frame = df
        self.family_cols = {"A": list(BASE_COLS), "B": BASE_COLS + WEATHER_COLS, "BM": BASE_COLS + WEATHER_COLS + self.meta_cols}
        if self.vis_cols:
            self.family_cols["C"] = BASE_COLS + WEATHER_COLS + self.meta_cols + self.vis_cols
        log.info("Prepared %d rows (%d products) split %s", len(df), len(self.pids), df["split"].value_counts().to_dict())

    # ---- helpers --------------------------------------------------------------
    def _grid(self) -> list[dict[str, Any]]:
        return [{"max_depth": d, "min_samples_leaf": l} for d in self.cfg["rf_max_depth"] for l in self.cfg["rf_min_samples_leaf"]]

    def _weather_override(self, mode: str, rng: np.random.Generator) -> dict[str, dict[str, np.ndarray]]:
        """Replace weather in the **test** period according to ``mode`` (observed / noisy:<sd> / climatology)."""
        out = {}
        hist = self.weather.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        fit = hist[hist["date"] <= self.split.val_end]
        clim = fit.groupby(fit["date"].dt.month)[["rainfall_mm", "temperature_max", "temperature_min", "humidity"]].mean()
        for pid, ser in self.series.items():
            w = {k: v.copy() for k, v in ser.weather_arrays().items()}
            test_mask = ser.dates > self.split.val_end
            if mode.startswith("noisy"):
                sd = float(mode.split(":")[1])
                w["rain"] = np.where(test_mask, w["rain"] * np.exp(rng.normal(0, sd, len(w["rain"]))), w["rain"])
                w["tmax"] = np.where(test_mask, w["tmax"] + rng.normal(0, 1.5, len(w["tmax"])), w["tmax"])
                w["tmin"] = np.where(test_mask, w["tmin"] + rng.normal(0, 1.5, len(w["tmin"])), w["tmin"])
            elif mode == "climatology":
                mon = ser.dates.month
                for k, c in (("rain", "rainfall_mm"), ("tmax", "temperature_max"), ("tmin", "temperature_min"), ("hum", "humidity")):
                    w[k] = np.where(test_mask, clim.loc[mon, c].to_numpy(), w[k])
            out[pid] = w
        return out

    def _test_frame(self, mode: str) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed + 17)
        ov = self._weather_override(mode, rng)
        stride = int(self.cfg["origin_stride"])
        frames = []
        for pid, ser in self.series.items():
            origins = np.arange(WARMUP, ser.n_hist - 1, stride)
            frames.append(build_rows(ser, origins, self.horizons, max_target_idx=ser.n_hist - 1, weather=ov[pid]))
        df = pd.concat(frames, ignore_index=True)
        df["split"] = self.split.label(df["target_date"])
        df = df[df["split"] == "test"].merge(self.pf.reset_index(), on="product_id", how="left")
        return df

    # ---- main -----------------------------------------------------------------
    def run(self, progress: Callable[[float, str], None] | None = None, save: bool = True) -> dict[str, Any]:
        t0 = time.time()
        prog = progress or (lambda p, m: None)
        self.prepare()
        df = self.frame
        tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
        trva = pd.concat([tr, va])
        families = list(self.family_cols)
        combos = [(f, a) for f in families for a in ("LR", "RF")]
        results: dict[str, Any] = {"models": {}}
        preds_val, preds_test = va[["product_id", "target_date", "h", "y_true"]].copy(), te[["product_id", "origin_date", "target_date", "h", "y_true", "y_demand"]].copy()
        preds_val["split"] = "val"
        resid_q: dict[str, dict[str, list[float]]] = {}
        fitted_prod: dict[str, dict[str, Any]] = {}
        final_models: dict[str, tuple[Any, list[str]]] = {}
        # baselines
        for name, col in (("SEASONAL_NAIVE", "snaive"), ("ROLLING_MEAN7", "roll7")):
            preds_val[name] = va[col].to_numpy()
            preds_test[name] = te[col].to_numpy()
            resid_q[name] = self._resid_q(va["y_true"].to_numpy(), va[col].to_numpy(), va["h"].to_numpy())
        for i, (fam, algo) in enumerate(combos):
            key = f"{fam}_{algo}"
            prog(0.05 + 0.75 * i / len(combos), f"Training {key}")
            cols = self.family_cols[fam]
            Xtr, ytr, Xva, yva = _fill(tr[cols]), tr["y_true"].to_numpy(), _fill(va[cols]), va["y_true"].to_numpy()
            best_params, best_w, best_pred = {}, math.inf, None
            for params in (self._grid() if algo == "RF" else [{}]):
                m = make_model(algo, params, self.seed, n_estimators=80 if algo == "RF" else 0)
                m.fit(Xtr, ytr)
                pv = np.clip(m.predict(Xva), 0, None)
                w = metrics(yva, pv)["WAPE"]
                if w < best_w:
                    best_w, best_params, best_pred = w, params, pv
            preds_val[key] = best_pred
            resid_q[key] = self._resid_q(yva, best_pred, va["h"].to_numpy())
            final = make_model(algo, best_params, self.seed)
            final.fit(_fill(trva[cols]), trva["y_true"].to_numpy())
            preds_test[key] = np.clip(final.predict(_fill(te[cols])), 0, None)
            final_models[key] = (final, cols)
            prod = make_model(algo, best_params, self.seed)
            prod.fit(_fill(df[cols]), df["y_true"].to_numpy())
            fitted_prod[key] = {"model": prod, "columns": cols, "family": fam, "algo": algo, "params": best_params}
            results["models"][key] = {"family": fam, "algo": algo, "params": best_params, "n_features": len(cols), "val_wape": best_w}
            if algo == "RF" and fam in ("B", "C"):
                results["models"][key]["top_features"] = sorted(zip(cols, final.feature_importances_.tolist()), key=lambda x: -x[1])[:15]
        prog(0.82, "Evaluating")
        keys = list(BASELINES) + [f"{f}_{a}" for f, a in combos]
        results["metrics"] = self._metrics_table(preds_val, preds_test, keys)
        results["by_product"] = self._by_product(preds_test, keys)
        results["significance"] = self._significance(preds_test, [("A_RF", "B_RF"), ("B_RF", "C_RF"), ("A_LR", "B_LR"), ("B_LR", "C_LR"), ("B_RF", "BM_RF"), ("BM_RF", "C_RF")])
        results["weather_robustness"] = self._weather_robustness(final_models)
        results["oracle_diagnostic"] = {k: metrics(preds_test["y_demand"].to_numpy(), preds_test[k].to_numpy()) for k in keys if k in preds_test}
        results["split"] = {"train_end": str(self.split.train_end.date()), "val_end": str(self.split.val_end.date()),
                            "test_start": str(self.split.test_start.date()), "last_date": str(self.split.last_date.date()),
                            "rows": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")}}
        results["config"] = {"target": self.target, "max_horizon": int(self.cfg["max_horizon"]), "origin_stride": int(self.cfg["origin_stride"]),
                             "seed": self.seed, "encoder": self.encoder, "dataset_version": self.dataset_version, "families": {k: len(v) for k, v in self.family_cols.items()}}
        results["predictions_test"] = preds_test
        results["residual_quantiles"] = resid_q
        results["weather_effect"] = weather_demand_analysis(self.sales, self.weather)
        if save:
            self._save(results, fitted_prod, resid_q)
        results["seconds"] = round(time.time() - t0, 1)
        prog(1.0, "Done")
        return results

    # ---- evaluation tables ------------------------------------------------------
    def _resid_q(self, y: np.ndarray, p: np.ndarray, h: np.ndarray) -> dict[str, list[float]]:
        cov = float(self.cfg["interval_coverage"])
        out = {}
        for g in ("1-7 days", "8-14 days", "15-30 days"):
            m = horizon_group(h) == g
            if m.sum() > 20:
                out[g] = list(standardized_residual_quantiles(y[m], p[m], cov))
        out["all"] = list(standardized_residual_quantiles(y, p, cov))
        for g in ("1-7 days", "8-14 days", "15-30 days"):
            out.setdefault(g, out["all"])
        return out

    def _metrics_table(self, pv: pd.DataFrame, pt: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        rows = []
        for split, d in (("validation", pv), ("test", pt)):
            hg = horizon_group(d["h"].to_numpy())
            for k in keys:
                for g in ("All horizons", "1-7 days", "8-14 days", "15-30 days"):
                    m = np.ones(len(d), bool) if g == "All horizons" else hg == g
                    r = metrics(d["y_true"].to_numpy()[m], d[k].to_numpy()[m])
                    rows.append({"model_key": k, "split": split, "horizon_group": g, **r})
        out = pd.DataFrame(rows)
        out["family"] = out["model_key"].map(lambda k: k.split("_")[0] if k not in BASELINES else "Baseline")
        out["algorithm"] = out["model_key"].map(lambda k: ALGOS.get(k.split("_")[-1], BASELINES.get(k, k)))
        return out

    def _by_product(self, pt: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        rows = []
        for pid, g in pt.groupby("product_id"):
            for k in keys:
                rows.append({"product_id": pid, "model_key": k, **metrics(g["y_true"].to_numpy(), g[k].to_numpy())})
        return pd.DataFrame(rows)

    def _significance(self, pt: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
        blocks = (pd.to_datetime(pt["target_date"]).dt.to_period("W")).astype(str).to_numpy()
        rows = []
        for a, b in pairs:
            if a in pt and b in pt:
                r = block_bootstrap_wape_diff(pt["y_true"].to_numpy(), pt[a].to_numpy(), pt[b].to_numpy(), blocks, n_boot=300, seed=self.seed)
                rows.append({"comparison": f"{a} -> {b}", "baseline": a, "challenger": b, "WAPE_improvement_pts": r["wape_diff"], "ci_low": r["ci_low"],
                             "ci_high": r["ci_high"], "significant_95": r["significant"]})
        return pd.DataFrame(rows)

    def _weather_robustness(self, final_models: dict[str, tuple[Any, list[str]]]) -> pd.DataFrame:
        """Re-score the final (train+val) models when test-period weather is noisy or climatology-only."""
        rows = []
        for mode in ("observed", "noisy:0.5", "noisy:1.0", "climatology"):
            tf = self._test_frame(mode)
            for key, (m, cols) in final_models.items():
                if key.endswith("_LR") and key.startswith("A"):
                    continue
                p = np.clip(m.predict(_fill(tf[cols])), 0, None)
                rows.append({"weather_input": mode, "model_key": key, **metrics(tf["y_true"].to_numpy(), p)})
        return pd.DataFrame(rows)

    # ---- persistence --------------------------------------------------------------
    def _save(self, results: dict[str, Any], fitted: dict[str, dict[str, Any]], resid_q: dict) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for key, info in fitted.items():
            joblib.dump({**info, "trained_through": str(self.split.last_date.date()), "dataset_version": self.dataset_version, "target": self.target},
                        self.models_dir / f"forecast_{key}.joblib", compress=3)
        joblib.dump(self.pfb, self.models_dir / "product_feature_builder.joblib", compress=3)
        met = results["metrics"]
        cand = met[(met["split"] == "validation") & (met["horizon_group"] == "All horizons") & (~met["model_key"].isin(list(BASELINES)))]
        best = cand.sort_values("WAPE").iloc[0]["model_key"]
        test_all = met[(met["split"] == "test") & (met["horizon_group"] == "All horizons")].set_index("model_key")
        registry = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset_version": self.dataset_version,
            "encoder": self.encoder, "seed": self.seed, "target": self.target, "trained_through": str(self.split.last_date.date()),
            "best_model_by_validation": best, "default_model": best,
            "models": {k: {**{kk: vv for kk, vv in v.items() if kk != "top_features"}, "test_wape": float(test_all.loc[k, "WAPE"]),
                           "test_mae": float(test_all.loc[k, "MAE"]), "test_rmse": float(test_all.loc[k, "RMSE"]),
                           "label": f"{FAMILY_LABELS.get(v['family'], v['family'])} | {ALGOS[v['algo']]}"} for k, v in results["models"].items()},
            "baselines": {k: {"test_wape": float(test_all.loc[k, "WAPE"]), "label": BASELINES[k]} for k in BASELINES},
            "residual_quantiles": resid_q, "interval_coverage": float(self.cfg["interval_coverage"]),
            "split": results["split"], "max_horizon": int(self.cfg["max_horizon"]),
        }
        (self.models_dir / "forecast_registry.json").write_text(json.dumps(to_jsonable(registry), indent=2), encoding="utf-8")
        met.to_csv(self.results_dir / "forecast_metrics.csv", index=False)
        results["by_product"].to_csv(self.results_dir / "forecast_by_product.csv", index=False)
        results["significance"].to_csv(self.results_dir / "forecast_significance.csv", index=False)
        results["weather_robustness"].to_csv(self.results_dir / "forecast_weather_robustness.csv", index=False)
        results["predictions_test"].to_csv(self.results_dir / "forecast_test_predictions.csv", index=False)
        tf = {k: v.get("top_features") for k, v in results["models"].items() if v.get("top_features")}
        (self.results_dir / "forecast_feature_importance.json").write_text(json.dumps(to_jsonable(tf), indent=2), encoding="utf-8")
        (self.results_dir / "forecast_summary.json").write_text(json.dumps(to_jsonable({
            "split": results["split"], "config": results["config"], "oracle_diagnostic": results["oracle_diagnostic"],
            "weather_effect": results["weather_effect"]}), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------------------
def load_registry(models_dir: Path | None = None) -> dict[str, Any] | None:
    p = (models_dir or PATHS.models) / "forecast_registry.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@dataclass
class ForecastResult:
    frame: pd.DataFrame
    model_key: str
    model_label: str
    weather_label: str
    notes: list[str]
    plan: WeatherPlan | None = None


class ForecastEngine:
    """Loads persisted models (never retrains on page refresh) and produces forecasts."""

    def __init__(self, sales: pd.DataFrame, weather: pd.DataFrame, products: pd.DataFrame, embeddings: dict[str, np.ndarray] | None,
                 models_dir: Path | None = None):
        self.sales, self.weather, self.products, self.embeddings = sales, weather, products, embeddings
        self.models_dir = models_dir or PATHS.models
        self.registry = load_registry(self.models_dir)
        self._cache: dict[str, dict[str, Any]] = {}
        self._pfb: ProductFeatureBuilder | None = None

    @property
    def ready(self) -> bool:
        return self.registry is not None

    def model_options(self) -> dict[str, str]:
        if not self.registry:
            return {}
        opts = {k: v["label"] for k, v in self.registry["models"].items()}
        opts.update({k: v["label"] for k, v in self.registry["baselines"].items()})
        return opts

    def default_model(self) -> str:
        return (self.registry or {}).get("default_model", "B_RF")

    def _load(self, key: str) -> dict[str, Any]:
        if key not in self._cache:
            self._cache[key] = joblib.load(self.models_dir / f"forecast_{key}.joblib")
        return self._cache[key]

    def _product_features(self) -> pd.DataFrame:
        if self._pfb is None:
            self._pfb = joblib.load(self.models_dir / "product_feature_builder.joblib")
        return self._pfb.transform(self.products, self.embeddings)

    def forecast(self, product_id: str, horizon: int, model_key: str | None = None, plan: WeatherPlan | None = None,
                 start_date: pd.Timestamp | None = None) -> ForecastResult:
        if not self.registry:
            raise RuntimeError("Forecast models have not been trained yet. Use Research and Model Evaluation -> Run experiments.")
        key = model_key or self.default_model()
        horizon = int(min(horizon, self.registry["max_horizon"]))
        s = self.sales[self.sales["product_id"] == product_id]
        if s.empty:
            raise ValueError(f"No sales history for {product_id}")
        last = pd.to_datetime(s["date"]).max()
        start = start_date or last + pd.Timedelta(days=1)
        if plan is None:
            plan = climatology_plan(self.weather, start, horizon)
        notes = list(plan.notes)
        pfeat = None if (key in BASELINES) else self._product_features().reset_index()
        w_pre = self.weather.copy()  # prepared once; build_series copies it per trajectory
        frames = []
        for traj in plan.trajectories:
            series = build_series(s, w_pre, [product_id], self.registry["target"], future_weather=traj)[product_id]
            origin = np.array([series.n_hist - 1])
            frames.append(build_rows(series, origin, np.arange(1, horizon + 1)))
        n_traj = len(frames)
        X = pd.concat(frames, ignore_index=True)
        if key in BASELINES:
            p_all = X["snaive"].to_numpy() if key == "SEASONAL_NAIVE" else X["roll7"].to_numpy()
        else:
            art = self._load(key)
            X = X.merge(pfeat, on="product_id", how="left")
            p_all = np.clip(art["model"].predict(_fill(X[art["columns"]])), 0, None)  # one batched prediction for all trajectories
        preds = list(np.asarray(p_all, float).reshape(n_traj, horizon))
        P = np.stack(preds)
        mean = P.mean(axis=0)
        rq = self.registry["residual_quantiles"].get(key, {})
        groups = horizon_group(np.arange(1, horizon + 1))
        qlo = np.array([rq.get(g, rq.get("all", [-1.0, 1.0]))[0] for g in groups])
        qhi = np.array([rq.get(g, rq.get("all", [-1.0, 1.0]))[1] for g in groups])
        lower = np.clip(mean + qlo * np.sqrt(mean + 1), 0, None)
        upper = mean + qhi * np.sqrt(mean + 1)
        if len(P) > 1:  # include weather-ensemble spread
            lower = np.minimum(lower, np.quantile(P, 0.1, axis=0))
            upper = np.maximum(upper, np.quantile(P, 0.9, axis=0))
        exp_w = plan.expected()
        frame = pd.DataFrame({"date": pd.to_datetime(exp_w["date"]), "h": np.arange(1, horizon + 1), "prediction": mean, "lower": lower,
                              "upper": upper, "expected_rain_mm": exp_w["rain"].to_numpy()})
        label = self.model_options().get(key, key)
        if key.startswith("A_") or key in BASELINES:
            notes.append("This model does not use weather information.")
        return ForecastResult(frame, key, label, plan.label, notes, plan)


# --------------------------------------------------------------------------------------
# Weather-demand relationship (descriptive statistics, used by the app and the assistant)
# --------------------------------------------------------------------------------------
def weather_demand_analysis(sales: pd.DataFrame, weather: pd.DataFrame) -> dict[str, Any]:
    """Descriptive evidence about how rainfall relates to umbrella sales (portfolio level)."""
    import statsmodels.api as sm

    d = sales.groupby("date", as_index=False)[["units_sold", "units_demanded"]].sum().merge(weather, on="date")
    d["date"] = pd.to_datetime(d["date"])
    rho, p_s = stats.spearmanr(d["rainfall_mm"], d["units_sold"])
    by_cat = d.groupby("rainfall_category")["units_sold"].agg(["mean", "median", "count"]).reset_index()
    X = pd.DataFrame({"log_rain": np.log1p(d["rainfall_mm"]), "log_rain_lag1": np.log1p(d["rainfall_mm"].shift(1).bfill()),
                      "tmax": d["temperature_max"], "weekend": (d["date"].dt.day_of_week >= 5).astype(float),
                      "trend": np.arange(len(d)) / 365.0})
    y = np.log(d["units_sold"].clip(lower=1))
    ols = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
    coef = {k: {"coef": float(ols.params[k]), "p_value": float(ols.pvalues[k])} for k in ols.params.index}
    dry = d.loc[d["rainfall_mm"] < 0.1, "units_sold"].mean()
    wet = d.loc[d["rainfall_mm"] >= 10, "units_sold"].mean()
    return {"spearman_rho": float(rho), "spearman_p": float(p_s), "by_category": by_cat, "ols": coef, "r_squared": float(ols.rsquared),
            "dry_day_mean_units": float(dry), "heavy_rain_day_mean_units": float(wet),
            "uplift_heavy_vs_dry_pct": float(100 * (wet / dry - 1)) if dry else float("nan"), "n_days": int(len(d))}
