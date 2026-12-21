"""SQLite layer: schema, foreign keys, CRUD, CSV import/export, validation of invalid records, backup/restore."""
from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from src.data.validation import validate_import
from src.database import db
from src.database.models import ALL_TABLES
from src.database.repository import Repository, RepositoryError


def test_schema_contains_all_tables(repo):
    counts = repo.row_counts()
    assert set(counts) >= set(ALL_TABLES)
    assert counts["products"] == 25 and counts["daily_sales"] == 7300 and counts["images"] == 75 and counts["image_metadata"] == 75
    assert repo.dataset_version() == "testversion"


def test_foreign_keys_are_enforced(repo):
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction(repo.db_path) as c:
            c.execute("INSERT INTO daily_sales(date, product_id, units_demanded, units_sold, selling_price, revenue, promotion_active, stockout_indicator)"
                      " VALUES ('2030-01-01','NOPE',1,1,1,1,0,0)")


def test_brand_and_candidate_crud_with_cascade(repo):
    bid = repo.create_brand("TestBrand", "desc", "Budget Shoppers", "2027-03-01", 12, 3000, 10000, 0)
    pid = repo.add_candidate_product(bid, product_name="Test Umbrella", product_type="Compact Folding", colour="Navy", selling_price=15.0, production_cost=6.0)
    assert pid.startswith("UC-")
    repo.update_candidate_product(pid, selling_price=16.5)
    assert float(repo.list_candidate_products(bid).iloc[0]["selling_price"]) == 16.5
    repo.add_candidate_image(pid, "uploads/x.png", "open", "abc", 100, 100, primary_colour="Navy")
    assert len(repo.images(candidate_product_id=pid)) == 1
    aid = repo.save_assessment({"recommendation": "Launch with Caution", "overall_score": 55.0, "evidence_status": "x", "scenarios": {"base": {"net_profit": 1.0, "roi_pct": 2.0, "break_even_units": 3.0}}},
                               brand_id=bid, candidate_product_id=pid)
    assert repo.get_assessment(aid)["recommendation"] == "Launch with Caution"
    repo.delete_brand(bid)
    assert repo.list_candidate_products().empty and repo.images(candidate_product_id=pid).empty


def test_brand_validation(repo):
    with pytest.raises(RepositoryError):
        repo.create_brand("   ")
    bid = repo.create_brand("B")
    with pytest.raises(RepositoryError):
        repo.add_candidate_product(bid, product_name="x", product_type="Kids", selling_price=-1)
    with pytest.raises(RepositoryError):
        repo.add_candidate_product(bid, product_type="Kids", selling_price=5)


def test_manual_competitor_entry(repo):
    n0 = len(repo.competitor_market())
    pid = repo.upsert_competitor_product({"competitor_brand": "NewCo", "product_name": "NewCo Mini", "product_type": "Compact Folding", "retail_price": 12.5,
                                          "data_source": "store visit", "data_date": "2026-12-01"})
    cm = repo.competitor_market()
    assert len(cm) == n0 + 1 and pid in set(repo.products()["product_id"])
    assert cm.iloc[-1]["data_source"] == "store visit"
    with pytest.raises(RepositoryError):
        repo.upsert_competitor_product({"competitor_brand": "X", "product_name": "Y", "product_type": "Kids", "retail_price": 0})


def test_csv_roundtrip_export_import(repo, tmp_path):
    out = repo.export_table("competitor_market", tmp_path / "cm.csv")
    df = pd.read_csv(out)
    assert len(df) == len(repo.competitor_market())
    df2 = df.drop(columns=["record_id"]).assign(data_source="Imported test")
    res, n = repo.import_csv("competitor_market", df2.head(2))
    assert res.ok and n == 2


def test_import_rejects_invalid_files(repo):
    good = repo.competitor_market().drop(columns=["record_id"]).head(1)
    bad_cols = good.drop(columns=["retail_price"])
    res, n = repo.import_csv("competitor_market", bad_cols)
    assert not res.ok and n == 0
    neg = good.assign(retail_price=-3.0)
    res, n = repo.import_csv("competitor_market", neg)
    assert not res.ok and n == 0
    sales = repo.sales().head(3).assign(product_id="UNKNOWN")
    res, n = repo.import_csv("daily_sales", sales)
    assert not res.ok and n == 0
    dup = pd.concat([repo.sales().head(1), repo.sales().head(1)])
    res, _ = repo.import_csv("daily_sales", dup, validate_only=True)
    assert not res.ok


def test_validate_import_unknown_table_and_empty():
    res = validate_import("daily_sales", pd.DataFrame())
    assert not res.ok


def test_backup_and_restore(repo, tmp_path):
    bak = db.backup_database(repo.db_path, tmp_path)
    assert bak.exists()
    repo.create_brand("ToBeLost")
    db.restore_database(bak, repo.db_path)
    assert repo.list_brands().empty
    assert repo.row_counts()["products"] == 25


def test_clear_and_reload_keeps_user_data_when_asked(repo, bundle, scan):
    repo.create_brand("Keep me")
    repo.load_dataset(bundle.tables, scan.metadata, "v2", clear_user_data=False)
    assert len(repo.list_brands()) == 1 and repo.dataset_version() == "v2"
    repo.load_dataset(bundle.tables, scan.metadata, "v3", clear_user_data=True)
    assert repo.list_brands().empty
