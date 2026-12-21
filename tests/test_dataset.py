"""Dataset generation: structure, relationships, reproducibility and image handling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.data.generator import GeneratorConfig, SyntheticDatasetGenerator
from src.data.validation import quality_summary, run_quality_checks
from src.vision.image_processor import scan_image_directory


def test_catalogue_structure(bundle):
    p = bundle["products"]
    assert len(p) == 25 and p["product_id"].is_unique
    assert (p["product_group"] == "Existing").sum() == 10
    assert (p["product_group"] == "Competitor").sum() == 10
    assert (p["product_group"] == "New-Brand Candidate").sum() == 5
    assert set(bundle.tables) >= {"products", "daily_sales", "weather_daily", "supplier_prices", "inventory_daily", "competitor_market",
                                  "customer_preferences", "financial_costs", "brand_launch_scenarios", "suppliers"}


def test_sales_cover_730_days_for_each_existing_product(bundle):
    s = bundle["daily_sales"]
    assert s["date"].nunique() == 730
    assert len(s) == 10 * 730
    assert s.groupby("product_id")["date"].nunique().eq(730).all()
    assert set(s["product_id"]) == set(bundle["products"].query("product_group == 'Existing'")["product_id"])


def test_sales_are_consistent(bundle):
    s = bundle["daily_sales"]
    assert (s["units_sold"] <= s["units_demanded"]).all()
    assert (s["units_sold"] >= 0).all() and (s["selling_price"] > 0).all()
    np.testing.assert_allclose(s["revenue"], s["units_sold"] * s["selling_price"], rtol=0, atol=0.011)
    assert ((s["stockout_indicator"] == 1) == (s["units_demanded"] > s["units_sold"])).all()
    assert 0.01 < s["stockout_indicator"].mean() < 0.2


def test_rain_drives_demand(bundle):
    """Rainfall should be strongly and positively related to total daily sales (a built-in, documented effect)."""
    d = bundle["daily_sales"].groupby("date")["units_sold"].sum().reset_index().merge(bundle["weather_daily"], on="date")
    assert d["units_sold"].corr(d["rainfall_mm"], method="spearman") > 0.4
    assert d[d.rainfall_mm >= 10]["units_sold"].mean() > 1.5 * d[d.rainfall_mm < 1]["units_sold"].mean()


def test_weather_is_plausible(bundle):
    w = bundle["weather_daily"]
    assert w["date"].is_unique and len(w) == 730
    assert (w["rainfall_mm"] >= 0).all() and (w["temperature_max"] >= w["temperature_min"]).all()
    assert w["humidity"].between(0, 100).all()
    assert set(w["rainfall_category"]) <= {"No rain", "Light", "Moderate", "Heavy", "Very heavy"}


def test_inventory_balance(bundle):
    inv = bundle["inventory_daily"]
    expected = inv["opening_stock"] + inv["purchased_quantity"] - inv["units_sold"]
    assert (inv["closing_stock"] == expected).all()
    assert (inv["closing_stock"] >= 0).all()
    s = bundle["daily_sales"].set_index(["date", "product_id"])["units_sold"]
    j = inv.set_index(["date", "product_id"])["units_sold"]
    assert (s.reindex(j.index) == j).all()


def test_supplier_prices_and_foreign_keys(bundle):
    sp = bundle["supplier_prices"]
    assert (sp["wholesale_price"] > 0).all() and (sp["minimum_order_quantity"] > 0).all()
    assert set(sp["supplier_id"]) <= set(bundle["suppliers"]["supplier_id"])
    assert set(sp["product_id"]) <= set(bundle["products"]["product_id"])
    assert sp["supplier_reliability"].between(0, 1).all()


def test_competitors_and_candidates_have_no_sales_history(bundle):
    ids = set(bundle["daily_sales"]["product_id"])
    comp = bundle.tables["competitor_market"]
    assert len(comp) == 10 and comp["synthetic_flag"].eq(1).all()
    assert not (set(comp["product_id"]) & ids)
    cand = bundle["products"].query("product_group == 'New-Brand Candidate'")["product_id"]
    assert not (set(cand) & ids)


def test_ground_truth_is_separate_and_complete(bundle):
    gt = bundle.ground_truth
    assert {"product_id", "visual_appeal", "true_monthly_units"} <= set(gt.columns)
    assert len(gt) == 25
    for t in bundle.tables.values():
        assert "visual_appeal" not in t.columns and "true_monthly_units" not in t.columns


def test_generation_is_reproducible_and_seed_sensitive():
    cfg = dict(n_days=120, seed=5)
    a = SyntheticDatasetGenerator(GeneratorConfig(**cfg)).generate()
    b = SyntheticDatasetGenerator(GeneratorConfig(**cfg)).generate()
    c = SyntheticDatasetGenerator(GeneratorConfig(**{**cfg, "seed": 6})).generate()
    pd.testing.assert_frame_equal(a["daily_sales"], b["daily_sales"])
    assert not a["daily_sales"]["units_sold"].equals(c["daily_sales"]["units_sold"])


def test_quality_checks_pass_on_generated_data(bundle, scan):
    rep = run_quality_checks(bundle.tables, scan.metadata)
    assert quality_summary(rep)["n_fail"] == 0, rep[rep.status == "FAIL"]


def test_quality_checks_detect_corruption(bundle, scan):
    tables = {k: v.copy() for k, v in bundle.tables.items()}
    s = tables["daily_sales"]
    s.loc[0, "units_sold"] = -5
    s.loc[1, "product_id"] = "NOPE-99"
    s = pd.concat([s, s.iloc[[5]]], ignore_index=True)  # duplicate key
    tables["daily_sales"] = s
    rep = run_quality_checks(tables, scan.metadata)
    assert quality_summary(rep)["n_fail"] >= 2


# ------------------------------------------------------------------ images
def test_images_75_valid_pngs_with_metadata(image_root, bundle, scan):
    root, meta, hashes = image_root
    assert len(meta) == 75 and meta["image_id"].is_unique
    assert (scan.metadata["status"] == "ok").all() and (scan.metadata["synthetic_flag"] == 1).all()
    for r in meta.itertuples():
        p = root / r.image_path
        assert p.exists() and p.suffix == ".png"
        with Image.open(p) as im:
            assert im.size == (512, 512)
    assert set(meta["image_view"]) == {"open", "folded", "detail"}
    assert set(meta["product_id"]) == set(bundle["products"]["product_id"])
    assert len(hashes) == 75 and scan.problems == []


def test_replaced_images_are_detected_without_changing_ids(image_root, bundle):
    root, meta, hashes = image_root
    victim = meta.iloc[0]
    p = root / victim["image_path"]
    original = p.read_bytes()
    try:
        Image.new("RGB", (400, 400), (200, 30, 30)).save(p)  # a "real photo" replaces the illustration
        s2 = scan_image_directory(bundle["products"], meta, root=root, hashes=hashes)
        row = s2.metadata.set_index("image_id").loc[victim["image_id"]]
        assert int(row["synthetic_flag"]) == 0
        assert len(s2.metadata) == 75 and set(s2.metadata["image_id"]) == set(meta["image_id"])
    finally:
        p.write_bytes(original)


def test_corrupt_image_is_reported_not_crashing(image_root, bundle):
    root, meta, hashes = image_root
    victim = meta.iloc[1]
    p = root / victim["image_path"]
    original = p.read_bytes()
    try:
        p.write_bytes(b"not an image")
        s2 = scan_image_directory(bundle["products"], meta, root=root, hashes=hashes)
        row = s2.metadata.set_index("image_id").loc[victim["image_id"]]
        assert row["status"] != "ok"
    finally:
        p.write_bytes(original)
