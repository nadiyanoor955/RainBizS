"""Data-access layer: all SQL lives here.

The repository exposes DataFrame readers for analytics, CRUD for user-created entities (brands, candidate
products, competitor records, assessments), validated CSV import and CSV export.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.data.validation import ValidationResult, validate_import
from src.database import db
from src.database.models import ALL_TABLES, DATASET_TABLES, IMAGE_TABLES, REQUIRED_COLUMNS
from src.utils.config import PATHS
from src.utils.helpers import to_jsonable

IMPORTABLE = ["products", "daily_sales", "weather_daily", "supplier_prices", "inventory_daily", "competitor_market",
              "customer_preferences", "financial_costs", "brand_launch_scenarios"]


class RepositoryError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Repository:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else PATHS.db_path

    # ------------------------------------------------------------------ lifecycle
    def init(self) -> None:
        db.init_db(self.db_path)

    def has_data(self) -> bool:
        return db.db_exists_with_data(self.db_path)

    def _conn(self) -> sqlite3.Connection:
        return db.connect(self.db_path)

    def clear_dataset(self, clear_user_data: bool = False) -> None:
        """Remove generated dataset tables (children first). User-created data is kept unless requested."""
        with db.transaction(self.db_path) as c:
            c.execute("PRAGMA foreign_keys = OFF")
            if clear_user_data:
                for t in ("feasibility_assessments", "forecast_results", "brand_candidate_products", "brand_launches"):
                    c.execute(f"DELETE FROM {t}")
            else:
                c.execute("DELETE FROM forecast_results")
                c.execute("UPDATE brand_candidate_products SET source_product_id = NULL")
                c.execute("UPDATE feasibility_assessments SET source_product_id = NULL")
            # foreign keys are OFF here, so cascades do not run: remove dependent image_metadata rows explicitly
            c.execute("DELETE FROM image_metadata WHERE image_id IN (SELECT image_id FROM images WHERE product_id IS NOT NULL)")
            c.execute("DELETE FROM images WHERE product_id IS NOT NULL")
            for t in reversed(DATASET_TABLES):
                c.execute(f"DELETE FROM {t}")
            c.execute("DELETE FROM sqlite_sequence WHERE name IN ('competitor_market','customer_preferences')")
            c.execute("PRAGMA foreign_keys = ON")

    def load_dataset(self, tables: dict[str, pd.DataFrame], image_meta: pd.DataFrame, dataset_version: str,
                     clear_user_data: bool = False) -> dict[str, int]:
        """(Re)load the full synthetic dataset atomically. Returns row counts."""
        self.init()
        self.clear_dataset(clear_user_data)
        counts: dict[str, int] = {}
        with db.transaction(self.db_path) as c:
            for name in DATASET_TABLES:
                df = tables.get(name)
                if name == "competitors":
                    cm = tables["competitor_market"]
                    df = cm[["competitor_id", "competitor_brand"]].drop_duplicates("competitor_id")
                if df is None:
                    continue
                df = self._coerce(name, df)
                self._insert_df(c, name, df)
                counts[name] = len(df)
            self._load_images(c, image_meta)
            counts["images"] = len(image_meta)
            self._set_meta(c, "dataset_version", dataset_version)
            self._set_meta(c, "loaded_at", _now())
        return counts

    def _load_images(self, c: sqlite3.Connection, im: pd.DataFrame) -> None:
        if im is None or im.empty:
            return
        imgs = im.assign(candidate_product_id=None)[["image_id", "product_id", "candidate_product_id", "image_path", "image_view", "sha256", "width", "height", "status"]]
        self._insert_df(c, "images", imgs)
        meta = im[["image_id", "primary_colour", "secondary_colour", "umbrella_type", "material", "handle_type", "design_style", "image_source", "synthetic_flag"]]
        self._insert_df(c, "image_metadata", meta)

    def replace_product_images(self, image_meta: pd.DataFrame) -> None:
        """Refresh images/image_metadata for catalogue products (after image folder sync)."""
        with db.transaction(self.db_path) as c:
            c.execute("DELETE FROM images WHERE product_id IS NOT NULL")  # cascades to image_metadata
            self._load_images(c, image_meta)

    @staticmethod
    def _coerce(name: str, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if name == "products":
            df["windproof"] = df["windproof"].astype(int)
        return df

    @staticmethod
    def _table_columns(c: sqlite3.Connection, table: str) -> list[str]:
        return [r[1] for r in c.execute(f"PRAGMA table_info({table})").fetchall()]

    def _insert_df(self, c: sqlite3.Connection, table: str, df: pd.DataFrame, replace: bool = False) -> None:
        cols = [x for x in self._table_columns(c, table) if x in df.columns]
        data = df[cols].astype(object).where(df[cols].notna(), None)
        sql = f"INSERT {'OR REPLACE ' if replace else ''}INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        c.executemany(sql, [tuple(self._py(v) for v in row) for row in data.itertuples(index=False, name=None)])

    @staticmethod
    def _py(v: Any) -> Any:
        if hasattr(v, "item"):
            try:
                return v.item()
            except (ValueError, AttributeError):
                return v
        return v

    # ------------------------------------------------------------------ meta
    @staticmethod
    def _set_meta(c: sqlite3.Connection, key: str, value: str) -> None:
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def set_meta(self, key: str, value: str) -> None:
        with db.transaction(self.db_path) as c:
            self._set_meta(c, key, value)

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        try:
            with db.transaction(self.db_path) as c:
                row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return row[0] if row else default
        except sqlite3.Error:
            return default

    def dataset_version(self) -> str:
        return self.get_meta("dataset_version", "none") or "none"

    # ------------------------------------------------------------------ readers
    def query(self, sql: str, params: Iterable[Any] = ()) -> pd.DataFrame:
        conn = self._conn()
        try:
            return pd.read_sql_query(sql, conn, params=list(params))
        finally:
            conn.close()

    def table(self, name: str) -> pd.DataFrame:
        if name not in ALL_TABLES:
            raise RepositoryError(f"Unknown table '{name}'")
        return self.query(f"SELECT * FROM {name}")

    def products(self, group: str | None = None) -> pd.DataFrame:
        if group:
            return self.query("SELECT * FROM products WHERE product_group=? ORDER BY product_id", [group])
        return self.query("SELECT * FROM products ORDER BY product_id")

    def sales(self, product_ids: list[str] | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, p = "SELECT * FROM daily_sales WHERE 1=1", []
        if product_ids:
            sql += f" AND product_id IN ({','.join('?' * len(product_ids))})"; p += list(product_ids)
        if start:
            sql += " AND date >= ?"; p.append(start)
        if end:
            sql += " AND date <= ?"; p.append(end)
        return self.query(sql + " ORDER BY date, product_id", p)

    def weather(self, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, p = "SELECT * FROM weather_daily WHERE 1=1", []
        if start:
            sql += " AND date >= ?"; p.append(start)
        if end:
            sql += " AND date <= ?"; p.append(end)
        return self.query(sql + " ORDER BY date", p)

    def supplier_prices(self, product_ids: list[str] | None = None) -> pd.DataFrame:
        sql, p = "SELECT sp.*, s.supplier_name FROM supplier_prices sp JOIN suppliers s USING(supplier_id)", []
        if product_ids:
            sql += f" WHERE product_id IN ({','.join('?' * len(product_ids))})"; p += list(product_ids)
        return self.query(sql + " ORDER BY date", p)

    def inventory(self, product_ids: list[str] | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, p = "SELECT * FROM inventory_daily WHERE 1=1", []
        if product_ids:
            sql += f" AND product_id IN ({','.join('?' * len(product_ids))})"; p += list(product_ids)
        if start:
            sql += " AND date >= ?"; p.append(start)
        if end:
            sql += " AND date <= ?"; p.append(end)
        return self.query(sql + " ORDER BY date, product_id", p)

    def competitor_market(self) -> pd.DataFrame:
        return self.query("SELECT * FROM competitor_market ORDER BY record_id")

    def preferences(self) -> pd.DataFrame:
        return self.query("SELECT * FROM customer_preferences ORDER BY pref_id")

    def financial_costs(self) -> pd.DataFrame:
        return self.query("SELECT * FROM financial_costs")

    def scenarios(self) -> pd.DataFrame:
        return self.query("SELECT * FROM brand_launch_scenarios ORDER BY candidate_id")

    def suppliers(self) -> pd.DataFrame:
        return self.query("SELECT * FROM suppliers")

    def images(self, product_id: str | None = None, candidate_product_id: str | None = None) -> pd.DataFrame:
        sql = ("SELECT i.*, m.primary_colour, m.secondary_colour, m.umbrella_type, m.material, m.handle_type, m.design_style, "
               "m.image_source, m.synthetic_flag FROM images i LEFT JOIN image_metadata m USING(image_id)")
        if product_id:
            return self.query(sql + " WHERE i.product_id=? ORDER BY i.image_view", [product_id])
        if candidate_product_id:
            return self.query(sql + " WHERE i.candidate_product_id=? ORDER BY i.image_id", [candidate_product_id])
        return self.query(sql + " WHERE i.product_id IS NOT NULL ORDER BY i.image_id")

    def all_tables(self) -> dict[str, pd.DataFrame]:
        out = {t: self.table(t) for t in DATASET_TABLES if t != "competitors"}
        return out

    # ------------------------------------------------------------------ brands & candidate products
    def create_brand(self, brand_name: str, description: str = "", target_segment: str = "", expected_launch_date: str | None = None,
                     sales_horizon_months: int = 12, marketing_budget: float = 0.0, initial_investment: float = 0.0,
                     other_fixed_opex_per_month: float = 0.0) -> int:
        if not brand_name.strip():
            raise RepositoryError("Brand name is required")
        with db.transaction(self.db_path) as c:
            cur = c.execute(
                "INSERT INTO brand_launches(brand_name, description, target_segment, expected_launch_date, sales_horizon_months, marketing_budget,"
                " initial_investment, other_fixed_opex_per_month, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (brand_name.strip(), description, target_segment, expected_launch_date, int(sales_horizon_months), float(marketing_budget),
                 float(initial_investment), float(other_fixed_opex_per_month), _now()))
            return int(cur.lastrowid)

    def update_brand(self, brand_id: int, **fields: Any) -> None:
        allowed = {"brand_name", "description", "target_segment", "expected_launch_date", "sales_horizon_months", "marketing_budget",
                   "initial_investment", "other_fixed_opex_per_month", "status"}
        f = {k: v for k, v in fields.items() if k in allowed}
        if not f:
            return
        with db.transaction(self.db_path) as c:
            c.execute(f"UPDATE brand_launches SET {','.join(k + '=?' for k in f)} WHERE brand_id=?", [*f.values(), brand_id])

    def delete_brand(self, brand_id: int) -> None:
        with db.transaction(self.db_path) as c:
            c.execute("DELETE FROM brand_launches WHERE brand_id=?", (brand_id,))

    def list_brands(self) -> pd.DataFrame:
        return self.query("SELECT * FROM brand_launches ORDER BY brand_id DESC")

    def add_candidate_product(self, brand_id: int, **f: Any) -> str:
        required = ["product_name", "product_type", "selling_price"]
        for k in required:
            if f.get(k) in (None, ""):
                raise RepositoryError(f"'{k}' is required")
        if float(f["selling_price"]) <= 0:
            raise RepositoryError("Selling price must be positive")
        with db.transaction(self.db_path) as c:
            n = c.execute("SELECT COUNT(*) FROM brand_candidate_products").fetchone()[0]
            pid = f"UC-{n + 1:04d}"
            while c.execute("SELECT 1 FROM brand_candidate_products WHERE candidate_product_id=?", (pid,)).fetchone():
                n += 1
                pid = f"UC-{n + 1:04d}"
            cols = [x for x in self._table_columns(c, "brand_candidate_products") if x in f]
            vals = [self._py(f[x]) for x in cols]
            c.execute(f"INSERT INTO brand_candidate_products(candidate_product_id, brand_id, created_at, {','.join(cols)}) VALUES (?,?,?,{','.join('?' * len(cols))})",
                      [pid, brand_id, _now(), *vals])
        return pid

    def update_candidate_product(self, candidate_product_id: str, **f: Any) -> None:
        with db.transaction(self.db_path) as c:
            cols = [x for x in self._table_columns(c, "brand_candidate_products") if x in f and x not in ("candidate_product_id", "brand_id", "created_at")]
            if cols:
                c.execute(f"UPDATE brand_candidate_products SET {','.join(k + '=?' for k in cols)} WHERE candidate_product_id=?",
                          [*[self._py(f[k]) for k in cols], candidate_product_id])

    def delete_candidate_product(self, candidate_product_id: str) -> None:
        with db.transaction(self.db_path) as c:
            c.execute("DELETE FROM brand_candidate_products WHERE candidate_product_id=?", (candidate_product_id,))

    def list_candidate_products(self, brand_id: int | None = None) -> pd.DataFrame:
        if brand_id is not None:
            return self.query("SELECT * FROM brand_candidate_products WHERE brand_id=? ORDER BY candidate_product_id", [brand_id])
        return self.query("SELECT * FROM brand_candidate_products ORDER BY candidate_product_id")

    def add_candidate_image(self, candidate_product_id: str, image_path: str, view: str, sha256: str, width: int, height: int,
                            primary_colour: str = "", secondary_colour: str = "", umbrella_type: str = "", material: str = "",
                            handle_type: str = "", design_style: str = "") -> str:
        with db.transaction(self.db_path) as c:
            n = c.execute("SELECT COUNT(*) FROM images WHERE candidate_product_id=?", (candidate_product_id,)).fetchone()[0]
            iid = f"{candidate_product_id}_{view}_{n + 1}"
            c.execute("INSERT INTO images(image_id, product_id, candidate_product_id, image_path, image_view, sha256, width, height, status)"
                      " VALUES (?,NULL,?,?,?,?,?,?, 'ok')", (iid, candidate_product_id, image_path, view, sha256, width, height))
            c.execute("INSERT INTO image_metadata VALUES (?,?,?,?,?,?,?,?,?)",
                      (iid, primary_colour, secondary_colour, umbrella_type, material, handle_type, design_style, "User upload", 0))
        return iid

    # ------------------------------------------------------------------ competitors
    def upsert_competitor_product(self, rec: dict[str, Any]) -> str:
        """Add a manually entered competitor product. Creates the brand and a ``products`` row when needed."""
        for k in ("competitor_brand", "product_name", "product_type", "retail_price"):
            if rec.get(k) in (None, ""):
                raise RepositoryError(f"'{k}' is required for a competitor record")
        if float(rec["retail_price"]) <= 0:
            raise RepositoryError("Retail price must be positive")
        with db.transaction(self.db_path) as c:
            brand = str(rec["competitor_brand"]).strip()
            row = c.execute("SELECT competitor_id FROM competitors WHERE competitor_brand=?", (brand,)).fetchone()
            if row:
                cid = row[0]
            else:
                n = c.execute("SELECT COUNT(*) FROM competitors").fetchone()[0]
                cid = rec.get("competitor_id") or f"C{n + 1:02d}"
                while c.execute("SELECT 1 FROM competitors WHERE competitor_id=?", (cid,)).fetchone():
                    n += 1
                    cid = f"C{n + 1:02d}"
                c.execute("INSERT INTO competitors VALUES (?,?)", (cid, brand))
            pid = rec.get("product_id")
            if not pid or not c.execute("SELECT 1 FROM products WHERE product_id=?", (pid,)).fetchone():
                n = c.execute("SELECT COUNT(*) FROM products WHERE product_id LIKE 'CMP-U%'").fetchone()[0]
                pid = pid or f"CMP-U{n + 1:03d}"
                while c.execute("SELECT 1 FROM products WHERE product_id=?", (pid,)).fetchone():
                    n += 1
                    pid = f"CMP-U{n + 1:03d}"
                c.execute(
                    "INSERT INTO products(product_id, product_name, brand_name, product_group, product_type, colour, material, canopy_size, fold_count,"
                    " opening_mechanism, handle_type, design_style, windproof, waterproof_rating, product_stage, image_directory, secondary_colour, list_price)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (pid, rec["product_name"], brand, "Competitor", rec["product_type"], rec.get("colour", "Black"), rec.get("material", "Polyester"),
                     rec.get("canopy_size", 23), rec.get("fold_count", 0), rec.get("opening_mechanism", "Manual"), rec.get("handle_type", "J-Hook"),
                     rec.get("design_style", "Solid Classic"), int(bool(rec.get("windproof", False))), rec.get("waterproof_rating", 3),
                     "Active - user entered", f"dataset/images/competitor/{pid}", rec.get("secondary_colour", "Grey"), float(rec["retail_price"])))
            cur = c.execute(
                "INSERT INTO competitor_market(competitor_id, competitor_brand, product_id, product_name, product_type, retail_price, estimated_monthly_sales,"
                " market_position, product_quality_score, customer_rating, availability, data_source, data_date, synthetic_flag) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (cid, brand, pid, rec["product_name"], rec["product_type"], float(rec["retail_price"]), rec.get("estimated_monthly_sales"),
                 rec.get("market_position", "Mid-range"), rec.get("product_quality_score"), rec.get("customer_rating"), rec.get("availability", "In stock"),
                 rec.get("data_source") or "Manual entry", rec.get("data_date") or datetime.now().strftime("%Y-%m-%d"), int(rec.get("synthetic_flag", 0))))
        return pid

    def delete_competitor_record(self, record_id: int) -> None:
        with db.transaction(self.db_path) as c:
            c.execute("DELETE FROM competitor_market WHERE record_id=?", (record_id,))

    # ------------------------------------------------------------------ forecasts & assessments
    def save_forecast(self, product_id: str, model_key: str, horizon: int, fc: pd.DataFrame, weather_source: str) -> int:
        with db.transaction(self.db_path) as c:
            ver = (c.execute("SELECT value FROM meta WHERE key='dataset_version'").fetchone() or ["none"])[0]
            rows = [(_now(), product_id, model_key, horizon, r.date, float(r.prediction), float(r.lower), float(r.upper), weather_source, ver)
                    for r in fc.itertuples(index=False)]
            c.executemany("INSERT INTO forecast_results(created_at, product_id, model_key, horizon_days, forecast_date, predicted_units, lower_bound,"
                          " upper_bound, weather_source, dataset_version) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def list_forecasts(self, limit: int = 500) -> pd.DataFrame:
        return self.query("SELECT * FROM forecast_results ORDER BY forecast_id DESC LIMIT ?", [limit])

    def save_assessment(self, result: dict[str, Any], brand_id: int | None = None, candidate_product_id: str | None = None,
                        source_product_id: str | None = None) -> int:
        fin = result.get("scenarios", {}).get("base", {})
        with db.transaction(self.db_path) as c:
            ver = (c.execute("SELECT value FROM meta WHERE key='dataset_version'").fetchone() or ["none"])[0]
            cur = c.execute(
                "INSERT INTO feasibility_assessments(created_at, brand_id, candidate_product_id, source_product_id, recommendation, overall_score,"
                " evidence_status, base_net_profit, base_roi_pct, break_even_units, result_json, dataset_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), brand_id, candidate_product_id, source_product_id, result["recommendation"], result.get("overall_score"),
                 result.get("evidence_status"), fin.get("net_profit"), fin.get("roi_pct"), fin.get("break_even_units"),
                 json.dumps(to_jsonable(result)), ver))
            return int(cur.lastrowid)

    def list_assessments(self) -> pd.DataFrame:
        return self.query("SELECT assessment_id, created_at, brand_id, candidate_product_id, source_product_id, recommendation, overall_score,"
                          " evidence_status, base_net_profit, base_roi_pct, break_even_units FROM feasibility_assessments ORDER BY assessment_id DESC")

    def get_assessment(self, assessment_id: int) -> dict[str, Any] | None:
        df = self.query("SELECT result_json FROM feasibility_assessments WHERE assessment_id=?", [assessment_id])
        return json.loads(df.iloc[0, 0]) if not df.empty else None

    # ------------------------------------------------------------------ real weather
    def save_real_weather(self, df: pd.DataFrame) -> int:
        with db.transaction(self.db_path) as c:
            self._insert_df(c, "weather_real", df, replace=True)
        return len(df)

    def real_weather(self, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, p = "SELECT * FROM weather_real WHERE 1=1", []
        if start:
            sql += " AND date >= ?"; p.append(start)
        if end:
            sql += " AND date <= ?"; p.append(end)
        return self.query(sql + " ORDER BY date", p)

    # ------------------------------------------------------------------ CSV import / export
    def known_ids(self) -> dict[str, set[str]]:
        try:
            return {
                "product_ids": set(self.query("SELECT product_id FROM products")["product_id"]),
                "supplier_ids": set(self.query("SELECT supplier_id FROM suppliers")["supplier_id"]),
                "dates": set(self.query("SELECT date FROM weather_daily")["date"]),
            }
        except Exception:
            return {}

    def import_csv(self, table: str, df: pd.DataFrame, validate_only: bool = False) -> tuple[ValidationResult, int]:
        """Validate then upsert an uploaded table. Nothing is written when validation has errors."""
        known = self.known_ids()
        if table == "products":
            known = {**known, "product_ids": None}  # type: ignore[dict-item]
            known = {k: v for k, v in known.items() if v is not None}
        res = validate_import(table, df, known)
        if not res.ok or validate_only:
            return res, 0
        df = df.copy()
        if table == "competitor_market":
            if "data_source" not in df.columns:
                df["data_source"] = "Imported (source unspecified)"
            if "data_date" not in df.columns:
                df["data_date"] = datetime.now().strftime("%Y-%m-%d")
            if "synthetic_flag" not in df.columns:
                df["synthetic_flag"] = 0
        n = 0
        with db.transaction(self.db_path) as c:
            if table == "competitor_market":
                for r in df.to_dict("records"):
                    # make sure referenced brand/product exist
                    if not c.execute("SELECT 1 FROM competitors WHERE competitor_id=?", (r["competitor_id"],)).fetchone():
                        c.execute("INSERT INTO competitors VALUES (?,?)", (r["competitor_id"], r["competitor_brand"]))
                    if not c.execute("SELECT 1 FROM products WHERE product_id=?", (r["product_id"],)).fetchone():
                        c.execute("INSERT INTO products(product_id, product_name, brand_name, product_group, product_type, colour, material, canopy_size,"
                                  " fold_count, opening_mechanism, handle_type, design_style, windproof, waterproof_rating, product_stage, image_directory,"
                                  " secondary_colour, list_price) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                  (r["product_id"], r["product_name"], r["competitor_brand"], "Competitor", r["product_type"], "Unknown", "Unknown", None, None,
                                   "Unknown", "Unknown", "Unknown", 0, None, "Active - imported", f"dataset/images/competitor/{r['product_id']}", "Unknown", float(r["retail_price"])))
                self._insert_df(c, table, df)
            else:
                self._insert_df(c, table, self._coerce(table, df), replace=table not in ("customer_preferences",))
            n = len(df)
        return res, n

    def export_table(self, table: str, path: Path) -> Path:
        df = self.table(table)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return path

    def export_all(self, folder: Path) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        return [self.export_table(t, folder / f"{t}.csv") for t in [x for x in ALL_TABLES if x != "meta"]]

    def row_counts(self) -> dict[str, int]:
        out = {}
        conn = self._conn()
        try:
            for t in ALL_TABLES:
                try:
                    out[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                except sqlite3.Error:
                    out[t] = 0
        finally:
            conn.close()
        return out
