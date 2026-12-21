"""SQLite schema (DDL) and table metadata for RainBiz.

Foreign keys are enforced (``PRAGMA foreign_keys=ON``). ``DATASET_TABLES`` are the tables rebuilt when the
synthetic dataset is regenerated; user-created tables (brand launches, assessments, forecasts, uploads of
candidate products) are preserved unless explicitly cleared.
"""
from __future__ import annotations

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT
);

CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id TEXT PRIMARY KEY,
    supplier_name TEXT NOT NULL,
    price_multiplier REAL, reliability REAL, lead_time_days INTEGER, moq INTEGER
);

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    brand_name TEXT NOT NULL,
    product_group TEXT NOT NULL CHECK (product_group IN ('Existing','Competitor','New-Brand Candidate')),
    product_type TEXT NOT NULL,
    colour TEXT, material TEXT, canopy_size REAL, fold_count INTEGER,
    opening_mechanism TEXT, handle_type TEXT, design_style TEXT,
    windproof INTEGER, waterproof_rating INTEGER,
    product_stage TEXT, image_directory TEXT,
    secondary_colour TEXT, list_price REAL
);

CREATE TABLE IF NOT EXISTS weather_daily (
    date TEXT PRIMARY KEY,
    rainfall_mm REAL NOT NULL CHECK (rainfall_mm >= 0),
    temperature_max REAL, temperature_min REAL, humidity REAL,
    weather_condition TEXT, rainfall_category TEXT
);

CREATE TABLE IF NOT EXISTS weather_real (
    date TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL, location_name TEXT,
    rainfall_mm REAL, temperature_max REAL, temperature_min REAL, humidity REAL,
    source TEXT NOT NULL, fetched_at TEXT NOT NULL, is_forecast INTEGER DEFAULT 0,
    PRIMARY KEY (date, latitude, longitude)
);

CREATE TABLE IF NOT EXISTS daily_sales (
    date TEXT NOT NULL REFERENCES weather_daily(date),
    product_id TEXT NOT NULL REFERENCES products(product_id),
    units_demanded INTEGER NOT NULL CHECK (units_demanded >= 0),
    units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
    selling_price REAL NOT NULL CHECK (selling_price > 0),
    revenue REAL NOT NULL,
    promotion_active INTEGER NOT NULL DEFAULT 0,
    stockout_indicator INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (date, product_id)
);
CREATE INDEX IF NOT EXISTS idx_sales_product ON daily_sales(product_id);

CREATE TABLE IF NOT EXISTS supplier_prices (
    date TEXT NOT NULL,
    supplier_id TEXT NOT NULL REFERENCES suppliers(supplier_id),
    product_id TEXT NOT NULL REFERENCES products(product_id),
    wholesale_price REAL NOT NULL CHECK (wholesale_price > 0),
    minimum_order_quantity INTEGER, delivery_lead_time INTEGER, supplier_reliability REAL,
    PRIMARY KEY (date, supplier_id, product_id)
);

CREATE TABLE IF NOT EXISTS inventory_daily (
    date TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES products(product_id),
    opening_stock INTEGER NOT NULL CHECK (opening_stock >= 0),
    purchased_quantity INTEGER NOT NULL CHECK (purchased_quantity >= 0),
    units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
    closing_stock INTEGER NOT NULL CHECK (closing_stock >= 0),
    reorder_level INTEGER, storage_capacity INTEGER,
    PRIMARY KEY (date, product_id)
);

CREATE TABLE IF NOT EXISTS competitors (
    competitor_id TEXT PRIMARY KEY,
    competitor_brand TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS competitor_market (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    competitor_id TEXT NOT NULL REFERENCES competitors(competitor_id),
    competitor_brand TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES products(product_id),
    product_name TEXT, product_type TEXT,
    retail_price REAL NOT NULL CHECK (retail_price > 0),
    estimated_monthly_sales REAL,
    market_position TEXT, product_quality_score REAL, customer_rating REAL, availability TEXT,
    data_source TEXT NOT NULL DEFAULT 'Unspecified', data_date TEXT, synthetic_flag INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS customer_preferences (
    pref_id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_segment TEXT NOT NULL, product_type TEXT NOT NULL,
    preferred_colour TEXT, preferred_style TEXT,
    price_sensitivity REAL, willingness_to_pay REAL, quality_preference REAL, design_preference REAL,
    preference_score REAL, segment_share REAL
);

CREATE TABLE IF NOT EXISTS financial_costs (
    product_id TEXT PRIMARY KEY REFERENCES products(product_id),
    procurement_or_production_cost REAL, packaging_cost REAL, transportation_cost REAL,
    marketing_cost_per_unit REAL, storage_cost_per_unit REAL, other_variable_cost REAL, fixed_launch_cost REAL
);

CREATE TABLE IF NOT EXISTS brand_launch_scenarios (
    candidate_id TEXT PRIMARY KEY,
    proposed_brand TEXT, product_id TEXT NOT NULL REFERENCES products(product_id),
    proposed_selling_price REAL, expected_marketing_budget REAL, initial_investment REAL,
    expected_launch_month TEXT, target_customer_segment TEXT, estimated_monthly_sales REAL, scenario_description TEXT
);

CREATE TABLE IF NOT EXISTS brand_launches (
    brand_id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_name TEXT NOT NULL, description TEXT, target_segment TEXT,
    expected_launch_date TEXT, sales_horizon_months INTEGER DEFAULT 12,
    marketing_budget REAL, initial_investment REAL, other_fixed_opex_per_month REAL DEFAULT 0,
    created_at TEXT NOT NULL, status TEXT DEFAULT 'Draft'
);

CREATE TABLE IF NOT EXISTS brand_candidate_products (
    candidate_product_id TEXT PRIMARY KEY,
    brand_id INTEGER NOT NULL REFERENCES brand_launches(brand_id) ON DELETE CASCADE,
    source_product_id TEXT REFERENCES products(product_id),
    product_name TEXT NOT NULL, product_type TEXT NOT NULL,
    colour TEXT, secondary_colour TEXT, material TEXT, design_style TEXT, canopy_size REAL, fold_count INTEGER,
    opening_mechanism TEXT, handle_type TEXT, windproof INTEGER, waterproof_rating INTEGER,
    selling_price REAL NOT NULL, production_cost REAL, packaging_cost REAL, transportation_cost REAL,
    marketing_cost_per_unit REAL, storage_cost_per_unit REAL, other_variable_cost REAL, fixed_launch_cost REAL,
    user_estimated_monthly_sales REAL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    product_id TEXT REFERENCES products(product_id),
    candidate_product_id TEXT REFERENCES brand_candidate_products(candidate_product_id) ON DELETE CASCADE,
    image_path TEXT NOT NULL, image_view TEXT, sha256 TEXT, width INTEGER, height INTEGER, status TEXT DEFAULT 'ok',
    CHECK ((product_id IS NULL) <> (candidate_product_id IS NULL))
);

CREATE TABLE IF NOT EXISTS image_metadata (
    image_id TEXT PRIMARY KEY REFERENCES images(image_id) ON DELETE CASCADE,
    primary_colour TEXT, secondary_colour TEXT, umbrella_type TEXT, material TEXT, handle_type TEXT, design_style TEXT,
    image_source TEXT, synthetic_flag INTEGER
);

CREATE TABLE IF NOT EXISTS forecast_results (
    forecast_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES products(product_id),
    model_key TEXT NOT NULL, horizon_days INTEGER NOT NULL, forecast_date TEXT NOT NULL,
    predicted_units REAL NOT NULL, lower_bound REAL, upper_bound REAL,
    weather_source TEXT, dataset_version TEXT
);

CREATE TABLE IF NOT EXISTS feasibility_assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    brand_id INTEGER REFERENCES brand_launches(brand_id) ON DELETE SET NULL,
    candidate_product_id TEXT REFERENCES brand_candidate_products(candidate_product_id) ON DELETE SET NULL,
    source_product_id TEXT REFERENCES products(product_id),
    recommendation TEXT NOT NULL, overall_score REAL, evidence_status TEXT,
    base_net_profit REAL, base_roi_pct REAL, break_even_units REAL,
    result_json TEXT NOT NULL, dataset_version TEXT
);
"""

# Order matters (parents first). Used for loading, clearing (reverse) and CSV export.
DATASET_TABLES = [
    "suppliers", "products", "weather_daily", "daily_sales", "supplier_prices", "inventory_daily",
    "competitors", "competitor_market", "customer_preferences", "financial_costs", "brand_launch_scenarios",
]
IMAGE_TABLES = ["images", "image_metadata"]
USER_TABLES = ["brand_launches", "brand_candidate_products", "forecast_results", "feasibility_assessments", "weather_real"]
ALL_TABLES = ["meta"] + DATASET_TABLES + IMAGE_TABLES + USER_TABLES

# Columns required in imported CSVs (spec fields). Extra columns are allowed.
REQUIRED_COLUMNS: dict[str, list[str]] = {
    "products": ["product_id", "product_name", "brand_name", "product_group", "product_type", "colour", "material", "canopy_size",
                 "fold_count", "opening_mechanism", "handle_type", "design_style", "windproof", "waterproof_rating", "product_stage", "image_directory"],
    "daily_sales": ["date", "product_id", "units_demanded", "units_sold", "selling_price", "revenue", "promotion_active", "stockout_indicator"],
    "weather_daily": ["date", "rainfall_mm", "temperature_max", "temperature_min", "humidity", "weather_condition", "rainfall_category"],
    "supplier_prices": ["date", "supplier_id", "product_id", "wholesale_price", "minimum_order_quantity", "delivery_lead_time", "supplier_reliability"],
    "inventory_daily": ["date", "product_id", "opening_stock", "purchased_quantity", "units_sold", "closing_stock", "reorder_level", "storage_capacity"],
    "competitor_market": ["competitor_id", "competitor_brand", "product_id", "product_name", "product_type", "retail_price",
                          "estimated_monthly_sales", "market_position", "product_quality_score", "customer_rating", "availability"],
    "customer_preferences": ["customer_segment", "product_type", "preferred_colour", "preferred_style", "price_sensitivity",
                             "willingness_to_pay", "quality_preference", "design_preference", "preference_score"],
    "financial_costs": ["product_id", "procurement_or_production_cost", "packaging_cost", "transportation_cost", "marketing_cost_per_unit",
                        "storage_cost_per_unit", "other_variable_cost", "fixed_launch_cost"],
    "brand_launch_scenarios": ["candidate_id", "proposed_brand", "product_id", "proposed_selling_price", "expected_marketing_budget",
                               "initial_investment", "expected_launch_month", "target_customer_segment", "estimated_monthly_sales", "scenario_description"],
    "image_metadata": ["image_id", "product_id", "image_path", "image_view", "primary_colour", "secondary_colour", "umbrella_type",
                       "material", "handle_type", "design_style", "image_source", "synthetic_flag"],
}
