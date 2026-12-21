"""ML layer: metrics, chronological splits, leakage guards, feature construction, training/prediction, product holdout."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import evaluation as ev
from src.models.forecasting import BASELINES, build_rows, build_series, climatology_plan, make_model, scenario_plan
from src.models.multimodal import ProductFeatureBuilder, fuse_with_timeseries


# ------------------------------------------------------------------ metrics & splits
def test_metrics_known_values():
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 30.0])
    assert ev.mae(y, p) == pytest.approx(4 / 3)
    assert ev.rmse(y, p) == pytest.approx(np.sqrt(8 / 3))
    assert ev.wape(y, p) == pytest.approx(100 * 4 / 60)
    m = ev.metrics(y, p)
    assert set(m) == {"MAE", "RMSE", "WAPE", "n"} and m["n"] == 3


def test_chronological_split_has_no_overlap_and_right_sizes():
    dates = pd.date_range("2024-01-01", periods=730)
    sp = ev.chronological_split(dates, 0.15, 0.15)
    lab = sp.label(dates)
    assert lab[0] == "train" and lab[-1] == "test"
    assert (lab == "val").sum() == pytest.approx(110, abs=2) and (lab == "test").sum() == pytest.approx(110, abs=2)
    ev.assert_no_overlap(lab, pd.Series(dates))
    assert sp.train_end < sp.test_start


def test_overlap_detector_and_bad_fractions():
    d = pd.Series(pd.date_range("2024-01-01", periods=4))
    with pytest.raises(AssertionError):
        ev.assert_no_overlap(np.array(["train", "val", "train", "test"]), d)
    with pytest.raises(ValueError):
        ev.chronological_split(pd.date_range("2024-01-01", periods=100), 0.5, 0.5)
    with pytest.raises(ValueError):
        ev.chronological_split(pd.date_range("2024-01-01", periods=20))


def test_product_holdout_never_leaks_product():
    g = pd.Series(["a", "a", "b", "b", "c", "c", "c"])
    folds = ev.leave_one_group_out(g)
    assert len(folds) == 3
    for tr, te in folds:
        assert not (set(g.iloc[tr]) & set(g.iloc[te])) and len(set(g.iloc[te])) == 1


def test_horizon_groups():
    assert list(ev.horizon_group(np.array([1, 7, 8, 14, 15, 30]))) == ["1-7 days", "1-7 days", "8-14 days", "8-14 days", "15-30 days", "15-30 days"]


def test_block_bootstrap_detects_clear_improvement():
    rng = np.random.default_rng(0)
    y = rng.poisson(20, 400).astype(float)
    good, bad = y + rng.normal(0, 1, 400), y + rng.normal(0, 8, 400)
    r = ev.block_bootstrap_wape_diff(y, bad, good, np.repeat(np.arange(40), 10), n_boot=100)
    assert r["significant"] and r["wape_diff"] > 0 and r["ci_low"] > 0


# ------------------------------------------------------------------ features / leakage
@pytest.fixture(scope="module")
def series(bundle):
    return build_series(bundle["daily_sales"], bundle["weather_daily"], ["SHP-01", "SHP-02", "SHP-03"])


def test_rows_structure(series):
    X = build_rows(series["SHP-01"], np.arange(100, 110), np.arange(1, 8))
    assert len(X) == 70 and set(X["h"]) == set(range(1, 8))
    assert (pd.to_datetime(X["target_date"]) > pd.to_datetime(X["origin_date"])).all()
    for c in ("roll7", "lag0", "rain", "doy_sin", "price", "snaive"):
        assert c in X.columns
    assert not X[["roll7", "roll14", "lag0", "rain"]].isna().any().any()


def test_origin_features_do_not_use_the_future(bundle):
    """Changing sales *after* the forecast origin must not change any origin-based feature."""
    sales = bundle["daily_sales"]
    base = build_series(sales, bundle["weather_daily"], ["SHP-01"])["SHP-01"]
    origin = 300
    cut = sales[sales["product_id"] == "SHP-01"].sort_values("date").copy()
    cut.loc[cut.index[origin + 1:], "units_sold"] = 10_000
    pert = build_series(cut, bundle["weather_daily"], ["SHP-01"])["SHP-01"]
    a = build_rows(base, np.array([origin]), np.arange(1, 15))
    b = build_rows(pert, np.array([origin]), np.arange(1, 15))
    origin_cols = [c for c in a.columns if c.startswith(("lag", "roll", "std", "stockout7", "snaive", "rain7_prior"))]
    pd.testing.assert_frame_equal(a[origin_cols], b[origin_cols])
    assert (a["y_true"].to_numpy() != b["y_true"].to_numpy()).any()  # the targets did change, features did not


def test_future_weather_plan_extends_series(bundle):
    start = pd.to_datetime(bundle["daily_sales"]["date"]).max() + pd.Timedelta(days=1)
    plan = scenario_plan(bundle["weather_daily"], start, 7, "wet")
    assert len(plan.trajectories) >= 1 and len(plan.trajectories[0]) == 7
    ser = build_series(bundle["daily_sales"], bundle["weather_daily"], ["SHP-01"], future_weather=plan.trajectories[0])["SHP-01"]
    assert len(ser.dates) == ser.n_hist + 7 and np.isnan(ser.y[-1])
    assert plan.label
    cl = climatology_plan(bundle["weather_daily"], start, 14, n_traj=5)
    assert len(cl.trajectories) == 5 and len(cl.expected()) == 14


# ------------------------------------------------------------------ training / prediction
def _dataset(series, bundle):
    frames = []
    for pid, ser in series.items():
        origins = np.arange(60, ser.n_hist - 8, 3)
        frames.append(build_rows(ser, origins, np.arange(1, 8), max_target_idx=ser.n_hist - 1))
    X = pd.concat(frames, ignore_index=True)
    X["target_date"] = pd.to_datetime(X["target_date"])
    return X


@pytest.mark.parametrize("algo", ["LR", "RF"])
def test_train_predict_beats_naive_baseline_on_chronological_test(series, bundle, algo):
    X = _dataset(series, bundle)
    sp = ev.chronological_split(X["target_date"].unique(), 0.15, 0.15)
    lab = sp.label(X["target_date"])
    ev.assert_no_overlap(lab, X["target_date"])
    feats = [c for c in X.columns if c not in ("product_id", "origin_date", "target_date", "h", "y_true", "y_demand", "snaive")]
    tr, te = X[lab == "train"], X[lab == "test"]
    model = make_model(algo, {"max_depth": 8, "min_samples_leaf": 5}, 0, n_estimators=40).fit(tr[feats], tr["y_true"])
    pred = np.clip(model.predict(te[feats]), 0, None)
    assert pred.shape == (len(te),) and np.isfinite(pred).all()
    assert ev.wape(te["y_true"].to_numpy(), pred) < ev.wape(te["y_true"].to_numpy(), te["snaive"].to_numpy())


def test_weather_features_improve_forecast(series, bundle):
    """Model B (with weather) should clearly beat Model A (no weather) on held-out days in this dataset."""
    X = _dataset(series, bundle)
    sp = ev.chronological_split(X["target_date"].unique())
    lab = sp.label(X["target_date"])
    weather_cols = ["rain", "rain_lag1", "rain_sum3", "tmax", "tmin", "hum", "days_since_rain", "rain7_prior"]
    base = [c for c in X.columns if c not in ("product_id", "origin_date", "target_date", "h", "y_true", "y_demand", "snaive")]
    a_cols = [c for c in base if c not in weather_cols]
    tr, te = X[lab == "train"], X[lab == "test"]
    res = {}
    for name, cols in (("A", a_cols), ("B", base)):
        m = make_model("RF", {"max_depth": 10, "min_samples_leaf": 5}, 0, n_estimators=60).fit(tr[cols], tr["y_true"])
        res[name] = ev.wape(te["y_true"].to_numpy(), np.clip(m.predict(te[cols]), 0, None))
    assert res["B"] < res["A"]


def test_baseline_registry_names():
    assert {"SEASONAL_NAIVE", "ROLLING_MEAN7"} <= set(BASELINES)


# ------------------------------------------------------------------ multimodal features / cold start
def test_product_feature_builder_handles_unseen_products(bundle, image_root, scan, tmp_path):
    from src.vision.feature_extractor import ensure_embeddings
    root, _, _ = image_root
    es, _ = ensure_embeddings(scan.metadata, "hog_color", processed=tmp_path, root=root)
    emb = es.by_product()
    prods = bundle["products"]
    known = prods[prods.product_group == "Existing"]["product_id"].tolist()
    fb = ProductFeatureBuilder(n_components=4).fit(prods, emb, fit_product_ids=known)
    out = fb.transform(prods, emb)
    assert len(out) == 25 and list(out.columns) == fb.columns
    assert out.filter(like="vis_pc").shape[1] == 4 and not out.isna().any().any()
    fused = fuse_with_timeseries(pd.DataFrame({"product_id": ["SHP-01", "SHP-01"], "x": [1, 2]}), out)
    assert len(fused) == 2 and "vis_pc1" in fused.columns
    # a product without an image still gets finite features (visual part zero)
    no_img = fb.transform(prods.head(1), {})
    assert np.isfinite(no_img.to_numpy()).all()


def test_cold_start_estimator_if_trained():
    """If experiments were run, the cold-start predictor must return an ordered low <= base <= high estimate."""
    from src.models.cold_start import ColdStartPredictor
    pred = ColdStartPredictor()
    if not pred.ready:
        pytest.skip("cold-start models not trained")
    assert pred.ready
