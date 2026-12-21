"""Open-Meteo integration (historical archive + forecast) with on-disk caching and explicit source metadata.

* No API key is required. All failures raise :class:`WeatherAPIError` with a readable message so the app can
  carry on with synthetic / climatology weather.
* Real observations are stored in ``weather_real`` (never mixed into the synthetic ``weather_daily`` table).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.config import PATHS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SRC_ARCHIVE = "Open-Meteo Historical Weather API"
SRC_FORECAST = "Open-Meteo Forecast API"
DAILY_VARS = "precipitation_sum,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean"


class WeatherAPIError(RuntimeError):
    """Raised for network / API / parsing problems (message is safe to show to users)."""


@dataclass(frozen=True)
class WeatherLocation:
    name: str
    latitude: float
    longitude: float
    timezone: str = "auto"

    @classmethod
    def from_settings(cls, settings: dict) -> "WeatherLocation":
        w = settings["weather"]
        return cls(w["location_name"], float(w["latitude"]), float(w["longitude"]), w.get("timezone", "auto"))

    def validate(self) -> None:
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180):
            raise WeatherAPIError("Latitude must be within [-90, 90] and longitude within [-180, 180].")


def _cache_dir() -> Path:
    d = PATHS.processed / "weather_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_path(url: str, params: dict[str, Any]) -> Path:
    key = hashlib.sha256((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:24]
    return _cache_dir() / f"{key}.json"


def _get_json(url: str, params: dict[str, Any], ttl_hours: float | None, timeout: float = 20.0) -> tuple[dict, bool]:
    """GET with cache. Returns (payload, from_cache)."""
    cp = _cache_path(url, params)
    if cp.exists():
        age_h = (time.time() - cp.stat().st_mtime) / 3600
        if ttl_hours is None or age_h <= ttl_hours:
            try:
                return json.loads(cp.read_text(encoding="utf-8")), True
            except (OSError, json.JSONDecodeError):
                pass
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                raise WeatherAPIError("Open-Meteo rate limit reached. Please try again in a few minutes.")
            if r.status_code >= 400:
                reason = ""
                try:
                    reason = r.json().get("reason", "")
                except ValueError:
                    pass
                raise WeatherAPIError(f"Open-Meteo returned HTTP {r.status_code}. {reason}".strip())
            payload = r.json()
            cp.write_text(json.dumps(payload), encoding="utf-8")
            return payload, False
        except WeatherAPIError:
            raise
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_err = exc
            time.sleep(0.8)
        except ValueError as exc:
            raise WeatherAPIError("Open-Meteo returned an unreadable response.") from exc
    if cp.exists():  # offline but we have an (expired) cached copy: use it, caller is told via source label
        try:
            return json.loads(cp.read_text(encoding="utf-8")), True
        except (OSError, json.JSONDecodeError):
            pass
    raise WeatherAPIError(f"Could not reach Open-Meteo (offline or blocked): {last_err}")


def _frame(payload: dict, loc: WeatherLocation, source: str, is_forecast: bool) -> pd.DataFrame:
    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise WeatherAPIError("Open-Meteo response did not contain daily data.")
    df = pd.DataFrame({
        "date": daily["time"],
        "rainfall_mm": daily.get("precipitation_sum"),
        "temperature_max": daily.get("temperature_2m_max"),
        "temperature_min": daily.get("temperature_2m_min"),
        "humidity": daily.get("relative_humidity_2m_mean"),
    })
    df = df.dropna(subset=["rainfall_mm"]).copy()
    df["latitude"], df["longitude"], df["location_name"] = loc.latitude, loc.longitude, loc.name
    df["source"] = source
    df["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    df["is_forecast"] = int(is_forecast)
    return df.reset_index(drop=True)


def fetch_historical(loc: WeatherLocation, start: str, end: str) -> pd.DataFrame:
    """Daily observations/reanalysis for ``[start, end]`` (cached indefinitely; the archive lags ~5 days)."""
    loc.validate()
    s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if s > e:
        raise WeatherAPIError("Start date must not be after the end date.")
    e = min(e, date.today() - timedelta(days=2))
    if s > e:
        raise WeatherAPIError("The requested period is too recent for the historical archive.")
    params = {"latitude": loc.latitude, "longitude": loc.longitude, "start_date": s.isoformat(), "end_date": e.isoformat(),
              "daily": DAILY_VARS, "timezone": loc.timezone}
    try:
        payload, cached = _get_json(ARCHIVE_URL, params, ttl_hours=None)
    except WeatherAPIError as exc:
        if "HTTP 400" in str(exc):  # humidity variable not available for this model -> retry without it
            params["daily"] = "precipitation_sum,temperature_2m_max,temperature_2m_min"
            payload, cached = _get_json(ARCHIVE_URL, params, ttl_hours=None)
        else:
            raise
    return _frame(payload, loc, SRC_ARCHIVE + (" (cached)" if cached else ""), False)


def fetch_forecast(loc: WeatherLocation, days: int = 16, cache_hours: float = 3.0) -> pd.DataFrame:
    """Daily forecast starting today (max 16 days)."""
    loc.validate()
    params = {"latitude": loc.latitude, "longitude": loc.longitude, "daily": DAILY_VARS, "forecast_days": int(max(1, min(16, days))),
              "timezone": loc.timezone}
    try:
        payload, cached = _get_json(FORECAST_URL, params, ttl_hours=cache_hours)
    except WeatherAPIError as exc:
        if "HTTP 400" in str(exc):
            params["daily"] = "precipitation_sum,temperature_2m_max,temperature_2m_min"
            payload, cached = _get_json(FORECAST_URL, params, ttl_hours=cache_hours)
        else:
            raise
    return _frame(payload, loc, SRC_FORECAST + (" (cached)" if cached else ""), True)


def check_connection(loc: WeatherLocation) -> tuple[bool, str]:
    try:
        df = fetch_forecast(loc, days=1, cache_hours=0)
        return True, f"Connected. Today's forecast rainfall at {loc.name}: {df['rainfall_mm'].iloc[0]:.1f} mm."
    except WeatherAPIError as exc:
        return False, str(exc)
