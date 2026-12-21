"""Data-quality checks and import validation.

``run_quality_checks`` audits a full set of tables (as DataFrames) and returns a tidy report.
``validate_import`` is used to vet a single uploaded CSV *before* it is accepted into the database.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.database.models import REQUIRED_COLUMNS
from src.utils.config import ROOT

DATE_COLS = {"date"}
KEYS = {
    "products": ["product_id"], "weather_daily": ["date"], "daily_sales": ["date", "product_id"],
    "inventory_daily": ["date", "product_id"], "supplier_prices": ["date", "supplier_id", "product_id"],
    "financial_costs": ["product_id"], "brand_launch_scenarios": ["candidate_id"], "image_metadata": ["image_id"],
}
POSITIVE = {
    "daily_sales": ["selling_price"], "supplier_prices": ["wholesale_price"], "competitor_market": ["retail_price"],
    "brand_launch_scenarios": ["proposed_selling_price"],
}
NON_NEGATIVE = {
    "daily_sales": ["units_demanded", "units_sold", "revenue"],
    "inventory_daily": ["opening_stock", "purchased_quantity", "units_sold", "closing_stock", "reorder_level", "storage_capacity"],
    "weather_daily": ["rainfall_mm"],
    "competitor_market": ["estimated_monthly_sales"],
    "financial_costs": ["procurement_or_production_cost", "packaging_cost", "transportation_cost", "marketing_cost_per_unit",
                        "storage_cost_per_unit", "other_variable_cost", "fixed_launch_cost"],
    "supplier_prices": ["minimum_order_quantity", "delivery_lead_time"],
}


@dataclass
class Issue:
    severity: str  # error | warning
    check: str
    table: str
    count: int
    detail: str


@dataclass
class ValidationResult:
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([i.__dict__ for i in self.issues], columns=["severity", "check", "table", "count", "detail"])


def _bad_dates(s: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    return parsed.isna() & s.notna()


def validate_import(table: str, df: pd.DataFrame, known: dict[str, set[str]] | None = None) -> ValidationResult:
    """Validate an uploaded table. ``known`` holds existing IDs (``product_ids``, ``supplier_ids``, ``dates``, ``competitor_ids``)."""
    res = ValidationResult()
    known = known or {}
    req = REQUIRED_COLUMNS.get(table)
    if req is None:
        res.issues.append(Issue("error", "unsupported_table", table, 0, f"Import into '{table}' is not supported"))
        return res
    missing = [c for c in req if c not in df.columns]
    if missing:
        res.issues.append(Issue("error", "missing_columns", table, len(missing), "Missing columns: " + ", ".join(missing)))
        return res
    if df.empty:
        res.issues.append(Issue("error", "empty_file", table, 0, "The file has no rows"))
        return res
    for c in req:
        n = int(df[c].isna().sum())
        if n:
            res.issues.append(Issue("error", "missing_values", table, n, f"Column '{c}' has {n} empty value(s)"))
    for c in DATE_COLS & set(df.columns):
        n = int(_bad_dates(df[c].astype(str).where(df[c].notna())).sum())
        if n:
            res.issues.append(Issue("error", "bad_date_format", table, n, f"Column '{c}' must use YYYY-MM-DD ({n} invalid)"))
    for c in POSITIVE.get(table, []):
        v = pd.to_numeric(df[c], errors="coerce")
        n = int(((v <= 0) | v.isna()).sum())
        if n:
            res.issues.append(Issue("error", "invalid_price", table, n, f"Column '{c}' must be a positive number ({n} invalid)"))
    for c in NON_NEGATIVE.get(table, []):
        v = pd.to_numeric(df[c], errors="coerce")
        n = int(((v < 0) | (v.isna() & df[c].notna())).sum())
        if n:
            res.issues.append(Issue("error", "negative_or_non_numeric", table, n, f"Column '{c}' must be numeric and >= 0 ({n} invalid)"))
    key = [k for k in KEYS.get(table, []) if k in df.columns]
    if key:
        n = int(df.duplicated(key).sum())
        if n:
            res.issues.append(Issue("error", "duplicate_keys", table, n, f"{n} duplicate rows on key {key}"))
    # foreign keys
    pid = known.get("product_ids")
    if pid is not None and "product_id" in df.columns and table not in ("products", "competitor_market"):
        n = int((~df["product_id"].isin(pid)).sum())
        if n:
            res.issues.append(Issue("error", "unknown_product_id", table, n, f"{n} rows reference product IDs that do not exist"))
    sid = known.get("supplier_ids")
    if sid is not None and "supplier_id" in df.columns:
        n = int((~df["supplier_id"].isin(sid)).sum())
        if n:
            res.issues.append(Issue("error", "unknown_supplier_id", table, n, f"{n} rows reference unknown supplier IDs"))
    dates = known.get("dates")
    if dates is not None and table == "daily_sales":
        n = int((~df["date"].isin(dates)).sum())
        if n:
            res.issues.append(Issue("error", "missing_weather_date", table, n, f"{n} sales rows have no weather record for that date"))
    # table-specific logic
    if table == "daily_sales":
        sold, dem = pd.to_numeric(df["units_sold"], errors="coerce"), pd.to_numeric(df["units_demanded"], errors="coerce")
        n = int((sold > dem).sum())
        if n:
            res.issues.append(Issue("error", "sold_exceeds_demand", table, n, f"{n} rows have units_sold > units_demanded"))
    if table == "inventory_daily":
        bal = pd.to_numeric(df["opening_stock"]) + pd.to_numeric(df["purchased_quantity"]) - pd.to_numeric(df["units_sold"]) - pd.to_numeric(df["closing_stock"])
        n = int((bal != 0).sum())
        if n:
            res.issues.append(Issue("error", "inventory_balance", table, n, f"{n} rows violate closing = opening + purchased - sold"))
    if table == "weather_daily":
        h = pd.to_numeric(df["humidity"], errors="coerce")
        n = int(((h < 0) | (h > 100)).sum())
        if n:
            res.issues.append(Issue("error", "humidity_range", table, n, f"{n} humidity values outside 0-100"))
    if table == "competitor_market":
        for c in ("customer_rating",):
            v = pd.to_numeric(df[c], errors="coerce")
            n = int(((v < 0) | (v > 5)).sum())
            if n:
                res.issues.append(Issue("error", "rating_range", table, n, "customer_rating must be 0-5"))
        if "data_source" not in df.columns:
            res.issues.append(Issue("warning", "no_source", table, len(df), "No 'data_source' column: records will be labelled 'Imported (source unspecified)'"))
        if "data_date" not in df.columns:
            res.issues.append(Issue("warning", "no_freshness", table, len(df), "No 'data_date' column: freshness is unknown"))
    if table == "customer_preferences":
        for c in ("price_sensitivity", "quality_preference", "design_preference", "preference_score"):
            v = pd.to_numeric(df[c], errors="coerce")
            n = int(((v < 0) | (v > 1) | v.isna()).sum())
            if n:
                res.issues.append(Issue("error", "score_range", table, n, f"{c} must be between 0 and 1"))
    return res


# --------------------------------------------------------------------------------------
# Whole-dataset quality audit
# --------------------------------------------------------------------------------------
def _row(check: str, table: str, bad: int, total: int, detail: str, warn_only: bool = False) -> dict[str, Any]:
    status = "PASS" if bad == 0 else ("WARN" if warn_only else "FAIL")
    return dict(check=check, table=table, status=status, affected_rows=int(bad), total_rows=int(total), detail=detail if bad else "OK")


def run_quality_checks(tables: dict[str, pd.DataFrame], image_metadata: pd.DataFrame | None = None,
                       root: Path | None = None) -> pd.DataFrame:
    """Audit all tables and return a DataFrame with one row per check."""
    root = Path(root) if root else ROOT
    out: list[dict[str, Any]] = []
    products = tables.get("products", pd.DataFrame())
    pids = set(products["product_id"]) if not products.empty else set()

    # missing values (required columns)
    for t, cols in REQUIRED_COLUMNS.items():
        df = tables.get(t) if t != "image_metadata" else image_metadata
        if df is None or df.empty:
            continue
        cols = [c for c in cols if c in df.columns]
        bad = int(df[cols].isna().any(axis=1).sum())
        out.append(_row("Missing values", t, bad, len(df), f"{bad} rows have empty required fields"))
    # duplicates
    for t, key in KEYS.items():
        df = tables.get(t) if t != "image_metadata" else image_metadata
        if df is None or df.empty or not set(key) <= set(df.columns):
            continue
        bad = int(df.duplicated(key).sum())
        out.append(_row("Duplicate records", t, bad, len(df), f"{bad} duplicate rows on {key}"))
    # invalid product ids
    for t in ("daily_sales", "inventory_daily", "supplier_prices", "financial_costs", "competitor_market", "brand_launch_scenarios"):
        df = tables.get(t)
        if df is None or df.empty or "product_id" not in df.columns:
            continue
        bad = int((~df["product_id"].isin(pids)).sum())
        out.append(_row("Invalid product IDs", t, bad, len(df), f"{bad} rows reference unknown product IDs"))
    # date formats
    for t, df in tables.items():
        if df is not None and not df.empty and "date" in df.columns:
            bad = int(_bad_dates(df["date"].astype(str)).sum())
            out.append(_row("Incorrect date format", t, bad, len(df), f"{bad} dates are not YYYY-MM-DD"))
    sales, inv, w = tables.get("daily_sales"), tables.get("inventory_daily"), tables.get("weather_daily")
    sup = tables.get("supplier_prices")
    if inv is not None and not inv.empty:
        neg = int(((inv[["opening_stock", "closing_stock", "purchased_quantity"]] < 0).any(axis=1)).sum())
        out.append(_row("Negative stock", "inventory_daily", neg, len(inv), f"{neg} rows with negative stock quantities"))
        bal = int(((inv["opening_stock"] + inv["purchased_quantity"] - inv["units_sold"]) != inv["closing_stock"]).sum())
        out.append(_row("Inconsistent inventory balance (within day)", "inventory_daily", bal, len(inv), f"{bal} rows violate closing = opening + purchased - sold"))
        inv_s = inv.sort_values(["product_id", "date"])
        prev_close = inv_s.groupby("product_id")["closing_stock"].shift(1)
        cont = int(((inv_s["opening_stock"] != prev_close) & prev_close.notna()).sum())
        out.append(_row("Inconsistent inventory balance (day to day)", "inventory_daily", cont, len(inv), f"{cont} rows where opening != previous closing"))
        over = int((inv["closing_stock"] > inv["storage_capacity"]).sum())
        out.append(_row("Stock above storage capacity", "inventory_daily", over, len(inv), f"{over} rows exceed capacity", warn_only=True))
    if sales is not None and not sales.empty:
        imp = int(((sales["units_sold"] > sales["units_demanded"]) | (sales["units_sold"] < 0)).sum())
        out.append(_row("Impossible sales values", "daily_sales", imp, len(sales), f"{imp} rows with sold > demanded or negative sales"))
        if inv is not None and not inv.empty:
            m = sales.merge(inv[["date", "product_id", "opening_stock", "purchased_quantity", "units_sold"]], on=["date", "product_id"], suffixes=("", "_inv"), how="left")
            avail = int((m["units_sold"] > (m["opening_stock"] + m["purchased_quantity"])).sum())
            out.append(_row("Sales exceed available inventory", "daily_sales", avail, len(sales), f"{avail} rows sold more than available stock"))
            mism = int((m["units_sold"] != m["units_sold_inv"]).sum())
            out.append(_row("Sales/inventory mismatch", "daily_sales", mism, len(sales), f"{mism} rows where units_sold differs between sales and inventory"))
        rev = int((np.abs(sales["revenue"] - sales["units_sold"] * sales["selling_price"]) > 0.02 * (1 + sales["revenue"].abs())).sum())
        out.append(_row("Revenue != units x price", "daily_sales", rev, len(sales), f"{rev} rows with inconsistent revenue", warn_only=True))
        bad_price = int((sales["selling_price"] <= 0).sum())
        out.append(_row("Invalid prices", "daily_sales", bad_price, len(sales), f"{bad_price} non-positive selling prices"))
        if w is not None and not w.empty:
            miss = int((~sales["date"].isin(set(w["date"]))).sum())
            out.append(_row("Missing foreign key: sales.date -> weather", "daily_sales", miss, len(sales), f"{miss} sales rows without weather"))
        # coverage gaps
        d = pd.to_datetime(sales["date"], errors="coerce")
        span = (d.max() - d.min()).days + 1 if d.notna().any() else 0
        per = sales.groupby("product_id")["date"].nunique()
        gaps = int((span - per).clip(lower=0).sum()) if span else 0
        out.append(_row("Missing daily records (coverage gaps)", "daily_sales", gaps, len(sales), f"{gaps} product-days missing within the date span", warn_only=True))
    if sup is not None and not sup.empty:
        bad = int((sup["wholesale_price"] <= 0).sum())
        out.append(_row("Invalid prices", "supplier_prices", bad, len(sup), f"{bad} non-positive wholesale prices"))
        sids = tables.get("suppliers")
        if sids is not None and not sids.empty:
            miss = int((~sup["supplier_id"].isin(set(sids["supplier_id"]))).sum())
            out.append(_row("Missing foreign key: supplier", "supplier_prices", miss, len(sup), f"{miss} rows with unknown supplier"))
    comp = tables.get("competitor_market")
    if comp is not None and not comp.empty:
        bad = int((comp["retail_price"] <= 0).sum())
        out.append(_row("Invalid prices", "competitor_market", bad, len(comp), f"{bad} non-positive retail prices"))
    # images
    if image_metadata is not None:
        if not image_metadata.empty:
            broken = int((~image_metadata["image_path"].map(lambda p: (root / p).exists())).sum())
            out.append(_row("Broken image paths", "image_metadata", broken, len(image_metadata), f"{broken} image files not found on disk"))
            miss_p = int((~image_metadata["product_id"].isin(pids)).sum()) if pids else 0
            out.append(_row("Missing foreign key: image -> product", "image_metadata", miss_p, len(image_metadata), f"{miss_p} images reference unknown products"))
        if pids:
            have = set(image_metadata["product_id"]) if not image_metadata.empty else set()
            no_img = len(pids - have)
            out.append(_row("Products without image metadata", "products", no_img, len(pids), f"{no_img} products have no image metadata"))
    if not products.empty:
        dup_pid = int(products.duplicated("product_id").sum())
        out.append(_row("Duplicate records", "products", dup_pid, len(products), "duplicate product IDs"))
    return pd.DataFrame(out)


def quality_summary(report: pd.DataFrame) -> dict[str, Any]:
    """Overall score plus plain-language warnings about model-performance impact."""
    if report.empty:
        return {"score": 0.0, "n_fail": 0, "n_warn": 0, "warnings": ["No tables loaded"]}
    n_fail = int((report["status"] == "FAIL").sum())
    n_warn = int((report["status"] == "WARN").sum())
    score = float(100 * (1 - (n_fail + 0.3 * n_warn) / max(1, len(report))))
    warnings: list[str] = []
    for r in report[report["status"] != "PASS"].itertuples():
        warnings.append(f"{r.check} ({r.table}): {r.detail}")
    if n_fail:
        warnings.insert(0, "Failed checks can bias or break model training - fix or regenerate the data before trusting forecasts.")
    return {"score": max(0.0, score), "n_fail": n_fail, "n_warn": n_warn, "warnings": warnings}
