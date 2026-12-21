"""New-product (cold-start) demand estimation with product-level holdout.

Question: can product attributes, numerical market information and image embeddings help estimate the
monthly demand of a design that has **no sales history**?

Labelled pool (product level): the shop's 10 products (observed monthly units sold) and the 10 competitor
products (``estimated_monthly_sales`` from the market table). Entire products - never random rows - are held out:

* ``leave_one_product_out`` (LOPO): hold out each product once,
* ``leave_one_type_out`` (LOTO): hold out every product of a type (a harder, "new design family" test).

Feature sets: ``metadata`` -> ``market`` (metadata + numerical market information) -> ``image`` (market + visual PCA).
Image PCA, scaling and model fitting happen **inside each training fold**.

The pool is tiny (20 products) and synthetic; results are a methodological demonstration, not evidence that
real-world sales of unseen products can be predicted.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import preference_alignment
from src.models.evaluation import leave_one_group_out, metrics
from src.models.multimodal import ProductFeatureBuilder
from src.utils.config import PATHS
from src.utils.helpers import get_logger, to_jsonable

log = get_logger("coldstart")
FEATURE_SETS = ["metadata", "market", "image"]
MARKET_COLS = ["mk_price", "mk_price_ratio_type", "mk_same_type_count", "mk_mean_price_type", "mk_pref_alignment", "mk_wtp_gap"]
DAYS_PER_MONTH = 30.4375


# --------------------------------------------------------------------------------------
# Market (numerical) features - label free, computable for any product spec
# --------------------------------------------------------------------------------------
def market_features(spec: dict[str, Any], catalogue: pd.DataFrame, prefs: pd.DataFrame) -> dict[str, float]:
    """Numerical market information for one product.

    ``catalogue`` has columns ``product_id, product_type, price`` for the products the shop competes with
    (own + competitor products). The product itself (same ``product_id``) is excluded.
    """
    cat = catalogue[catalogue["product_id"] != spec.get("product_id")]
    same = cat[cat["product_type"] == spec["product_type"]]
    overall_med = float(cat["price"].median()) if len(cat) else float(spec["price"])
    type_med = float(same["price"].median()) if len(same) else overall_med
    price = float(spec["price"])
    al = preference_alignment(spec["product_type"], spec["colour"], spec["design_style"], price, prefs)
    rows = prefs[prefs["product_type"] == spec["product_type"]]
    if len(rows):
        w = rows["segment_share"] * rows["preference_score"] if "segment_share" in rows else rows["preference_score"]
        wtp = float((rows["willingness_to_pay"] * w).sum() / max(w.sum(), 1e-9))
    else:
        wtp = price
    return {
        "mk_price": price, "mk_price_ratio_type": price / type_med if type_med > 0 else 1.0,
        "mk_same_type_count": float(len(same)), "mk_mean_price_type": type_med,
        "mk_pref_alignment": al.score, "mk_wtp_gap": (wtp - price) / price if price > 0 else 0.0,
    }


def build_pool(products: pd.DataFrame, sales: pd.DataFrame, comp: pd.DataFrame, prefs: pd.DataFrame,
               truth: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (labelled products, candidate products, market catalogue)."""
    prod = products.set_index("product_id")
    shop_units = sales.groupby("product_id")["units_sold"].mean() * DAYS_PER_MONTH
    rows = []
    for pid, v in shop_units.items():
        rows.append({"product_id": pid, "group": "Existing", "monthly_units": float(v), "is_competitor": 0.0})
    cm = comp.groupby("product_id")["estimated_monthly_sales"].mean()
    for pid, v in cm.items():
        if pid in prod.index and pd.notna(v):
            rows.append({"product_id": pid, "group": "Competitor", "monthly_units": float(v), "is_competitor": 1.0})
    lab = pd.DataFrame(rows).merge(products, on="product_id", how="left")
    lab["price"] = lab["list_price"]
    cat = lab[["product_id", "product_type", "price"]].copy()
    cand = products[products["product_group"] == "New-Brand Candidate"].copy()
    cand["price"], cand["is_competitor"] = cand["list_price"], 0.0
    if truth is not None and not truth.empty:
        cand = cand.merge(truth[["product_id", "true_monthly_units"]], on="product_id", how="left")
    lab = lab[lab["monthly_units"] > 0].reset_index(drop=True)
    return lab, cand.reset_index(drop=True), cat


def attach_market_features(df: pd.DataFrame, catalogue: pd.DataFrame, prefs: pd.DataFrame) -> pd.DataFrame:
    feats = [market_features(r, catalogue, prefs) for r in df.to_dict("records")]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


# --------------------------------------------------------------------------------------
@dataclass
class FittedColdStart:
    feature_set: str
    algo: str
    columns: list[str]
    scaler: StandardScaler
    model: Any
    pfb: ProductFeatureBuilder
    pca: PCA | None
    log_resid_q: tuple[float, float]
    n_train: int

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X[self.columns].fillna(0.0)))


def _make(algo: str, seed: int):
    if algo == "ridge":
        return RidgeCV(alphas=np.logspace(-1, 3, 25))
    return RandomForestRegressor(n_estimators=300, max_features=0.5, min_samples_leaf=1, random_state=seed, n_jobs=-1)


class ColdStartLab:
    def __init__(self, labelled: pd.DataFrame, candidates: pd.DataFrame, products_all: pd.DataFrame,
                 embeddings: dict[str, np.ndarray] | None, settings: dict, encoder: str = "none",
                 dataset_version: str = "unknown", models_dir: Path | None = None, results_dir: Path | None = None):
        self.lab, self.cand, self.products = labelled.reset_index(drop=True), candidates.reset_index(drop=True), products_all
        self.emb = embeddings or {}
        self.seed = int(settings["generator"]["seed"])
        self.ncomp = int(settings["forecasting"]["n_visual_components"])
        self.encoder, self.dataset_version = encoder, dataset_version
        self.models_dir = models_dir or PATHS.models
        self.results_dir = results_dir or PATHS.research_results
        self.has_images = bool(self.emb) and all(p in self.emb for p in self.lab["product_id"])
        self.sets = FEATURE_SETS if self.has_images else [s for s in FEATURE_SETS if s != "image"]
        self.meta_builder = ProductFeatureBuilder(self.ncomp, True, False).fit(products_all)

    # ---- design matrices -------------------------------------------------------
    def _meta(self, df: pd.DataFrame) -> pd.DataFrame:
        m = self.meta_builder.transform(df)
        m.index = df["product_id"].tolist()
        return m

    def _frame(self, fs: str, df: pd.DataFrame) -> pd.DataFrame:
        X = self._meta(df)
        X["is_competitor"] = df["is_competitor"].to_numpy()
        if fs in ("market", "image"):
            for c in MARKET_COLS:
                X[c] = df[c].to_numpy()
        return X

    def design(self, fs: str, train: pd.DataFrame, test: pd.DataFrame):
        Xtr, Xte = self._frame(fs, train), self._frame(fs, test)
        pca = None
        if fs == "image":
            ids = train["product_id"].tolist()
            M = np.stack([self.emb[p] for p in ids])
            pca = PCA(n_components=int(max(1, min(self.ncomp, len(ids) - 1))), random_state=0).fit(M)
            cols = [f"vis_pc{i + 1}" for i in range(pca.n_components_)]
            Xtr = Xtr.join(pd.DataFrame(pca.transform(M), index=ids, columns=cols))
            Xte = Xte.join(pd.DataFrame(pca.transform(np.stack([self.emb[p] for p in test["product_id"]])), index=test["product_id"].tolist(), columns=cols))
        scaler = StandardScaler().fit(Xtr.fillna(0.0))
        return Xtr, Xte, scaler, pca

    def fit_predict(self, fs: str, algo: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, FittedColdStart]:
        Xtr, Xte, scaler, pca = self.design(fs, train, test)
        model = _make(algo, self.seed).fit(scaler.transform(Xtr.fillna(0.0)), np.log(train["monthly_units"].to_numpy()))
        fc = FittedColdStart(fs, algo, list(Xtr.columns), scaler, model, self.meta_builder, pca, (0.0, 0.0), len(train))
        return np.exp(fc.predict_log(Xte)), fc

    # ---- experiment ----------------------------------------------------------------
    def run(self, progress: Callable[[float, str], None] | None = None, save: bool = True) -> dict[str, Any]:
        t0 = time.time()
        prog = progress or (lambda p, m: None)
        lab = self.lab
        schemes = {"leave_one_product_out": lab["product_id"], "leave_one_type_out": lab["product_type"]}
        pred_rows = []
        for si, (scheme, groups) in enumerate(schemes.items()):
            folds = leave_one_group_out(groups)
            for fi, (tr, te) in enumerate(folds):
                prog((si + fi / len(folds)) / len(schemes) * 0.8, f"{scheme}: fold {fi + 1}/{len(folds)}")
                train, test = lab.iloc[tr], lab.iloc[te]
                logm = np.log(train["monthly_units"]).mean()
                tm = train.groupby("product_type")["monthly_units"].apply(lambda s: np.exp(np.log(s).mean()))
                for r, (_, row) in zip(range(len(test)), test.iterrows()):
                    pred_rows.append((scheme, "baseline", "global_mean", row["product_id"], row["monthly_units"], float(np.exp(logm))))
                    pred_rows.append((scheme, "baseline", "type_mean", row["product_id"], row["monthly_units"], float(tm.get(row["product_type"], np.exp(logm)))))
                for fs in self.sets:
                    for algo in ("ridge", "rf"):
                        p, _ = self.fit_predict(fs, algo, train, test)
                        for (_, row), v in zip(test.iterrows(), p):
                            pred_rows.append((scheme, fs, algo, row["product_id"], row["monthly_units"], float(v)))
        preds = pd.DataFrame(pred_rows, columns=["scheme", "feature_set", "model", "product_id", "actual", "predicted"])
        preds = preds.merge(lab[["product_id", "group", "product_type"]], on="product_id", how="left")
        res = self._summarise(preds)
        prog(0.85, "Candidate evaluation")
        cand_pred = self._candidates()
        out: dict[str, Any] = {"results": res, "predictions": preds, "candidates": cand_pred, "n_labelled": len(lab), "feature_sets": self.sets,
                               "config": {"encoder": self.encoder, "seed": self.seed, "dataset_version": self.dataset_version, "n_visual_components": self.ncomp}}
        production = self._production(preds)
        out["production"] = production["summary"]
        if save:
            self._save(out, production["artifacts"])
        out["seconds"] = round(time.time() - t0, 1)
        prog(1.0, "Done")
        return out

    def _summarise(self, preds: pd.DataFrame) -> pd.DataFrame:
        rows = []
        rng = np.random.default_rng(self.seed)
        for (scheme, fs, model), g in preds.groupby(["scheme", "feature_set", "model"]):
            m = metrics(g["actual"].to_numpy(), g["predicted"].to_numpy())
            rho = stats.spearmanr(g["actual"], g["predicted"])[0] if g["predicted"].nunique() > 1 else float("nan")
            ssr = np.sum((np.log(g["actual"]) - np.log(g["predicted"])) ** 2)
            sst = np.sum((np.log(g["actual"]) - np.log(g["actual"]).mean()) ** 2)
            ys, ps = g["actual"].to_numpy(), g["predicted"].to_numpy()
            boots = []
            for _ in range(500):
                idx = rng.integers(0, len(g), len(g))
                boots.append(100 * np.abs(ys[idx] - ps[idx]).sum() / ys[idx].sum())
            rows.append({"scheme": scheme, "feature_set": fs, "model": model, **m, "spearman": float(rho),
                         "R2_log": float(1 - ssr / sst) if sst > 0 else float("nan"),
                         "WAPE_ci_low": float(np.percentile(boots, 2.5)), "WAPE_ci_high": float(np.percentile(boots, 97.5))})
        return pd.DataFrame(rows).sort_values(["scheme", "WAPE"]).reset_index(drop=True)

    def _candidates(self) -> pd.DataFrame:
        if self.cand.empty:
            return pd.DataFrame()
        cand = self.cand.copy()
        rows = []
        for fs in self.sets:
            for algo in ("ridge", "rf"):
                if fs == "image" and not all(p in self.emb for p in cand["product_id"]):
                    continue
                p, _ = self.fit_predict(fs, algo, self.lab, cand)
                for (_, r), v in zip(cand.iterrows(), p):
                    rows.append({"product_id": r["product_id"], "product_name": r["product_name"], "feature_set": fs, "model": algo, "predicted": float(v),
                                 "synthetic_truth": float(r["true_monthly_units"]) if "true_monthly_units" in r and pd.notna(r.get("true_monthly_units")) else np.nan})
        out = pd.DataFrame(rows)
        if "synthetic_truth" in out and out["synthetic_truth"].notna().any():
            out["abs_error"] = (out["predicted"] - out["synthetic_truth"]).abs()
        return out

    def _production(self, preds: pd.DataFrame) -> dict[str, Any]:
        """Pick the best algorithm per feature set by LOPO WAPE and fit it on every labelled product."""
        lopo = self._summarise(preds[preds["scheme"] == "leave_one_product_out"])
        arts, summary = {}, {}
        for fs in self.sets:
            sub = lopo[(lopo["feature_set"] == fs)]
            best = sub.sort_values("WAPE").iloc[0]
            algo = str(best["model"])
            g = preds[(preds["scheme"] == "leave_one_product_out") & (preds["feature_set"] == fs) & (preds["model"] == algo)]
            lr = np.log(g["actual"] / g["predicted"])
            q = (float(np.quantile(lr, 0.2)), float(np.quantile(lr, 0.8)))
            _, fitted = self.fit_predict(fs, algo, self.lab, self.lab.head(1))
            fitted.log_resid_q = q
            arts[fs] = fitted
            summary[fs] = {"algo": algo, "lopo_wape": float(best["WAPE"]), "lopo_mae": float(best["MAE"]), "log_resid_q20": q[0], "log_resid_q80": q[1]}
        return {"artifacts": arts, "summary": summary}

    def _save(self, out: dict[str, Any], arts: dict[str, FittedColdStart]) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": arts, "encoder": self.encoder, "dataset_version": self.dataset_version, "summary": out["production"]},
                    self.models_dir / "cold_start_models.joblib", compress=3)
        out["results"].to_csv(self.results_dir / "coldstart_metrics.csv", index=False)
        out["predictions"].to_csv(self.results_dir / "coldstart_predictions.csv", index=False)
        out["candidates"].to_csv(self.results_dir / "coldstart_candidates.csv", index=False)
        (self.results_dir / "coldstart_summary.json").write_text(json.dumps(to_jsonable({"production": out["production"], "config": out["config"],
                                                                                         "n_labelled": out["n_labelled"]}), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------------------
class ColdStartPredictor:
    """Wraps the persisted cold-start models for use by the market engine."""

    def __init__(self, models_dir: Path | None = None):
        p = (models_dir or PATHS.models) / "cold_start_models.joblib"
        self.bundle = joblib.load(p) if p.exists() else None

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    @property
    def encoder(self) -> str:
        return self.bundle["encoder"] if self.bundle else "none"

    def estimate(self, spec: dict[str, Any], catalogue: pd.DataFrame, prefs: pd.DataFrame,
                 embedding: np.ndarray | None = None) -> dict[str, Any]:
        """Return base/low/high monthly units for a product spec (uses images when an embedding is supplied)."""
        if not self.bundle:
            raise RuntimeError("Cold-start model not trained yet.")
        models: dict[str, FittedColdStart] = self.bundle["models"]
        fs = "image" if (embedding is not None and "image" in models) else "market"
        fc = models[fs]
        row = {**spec, "is_competitor": 0.0, **market_features(spec, catalogue, prefs)}
        df = pd.DataFrame([row])
        X = fc.pfb.transform(df)
        X["is_competitor"] = 0.0
        for c in MARKET_COLS:
            X[c] = row[c]
        if fs == "image":
            comp = fc.pca.transform(embedding.reshape(1, -1))
            for i in range(comp.shape[1]):
                X[f"vis_pc{i + 1}"] = comp[0, i]
        base = float(np.exp(fc.predict_log(X)[0]))
        lo_q, hi_q = fc.log_resid_q
        return {"feature_set": fs, "algo": fc.algo, "base": base, "low": base * float(np.exp(lo_q)), "high": base * float(np.exp(hi_q)),
                "market_features": {c: row[c] for c in MARKET_COLS}, "used_image": fs == "image",
                "lopo_wape": self.bundle["summary"][fs]["lopo_wape"], "n_train": fc.n_train}
