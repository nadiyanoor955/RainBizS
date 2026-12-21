"""Evaluation metrics, chronological splitting, product-level holdout and uncertainty helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def mae(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def wape(y: np.ndarray, p: np.ndarray) -> float:
    """Weighted absolute percentage error = sum|y - p| / sum|y| (as a percentage). NaN when sum|y| == 0."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.sum(np.abs(y))
    return float(100.0 * np.sum(np.abs(y - p)) / denom) if len(y) and denom > 0 else float("nan")


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "WAPE": wape(y, p), "n": int(len(y))}


@dataclass(frozen=True)
class ChronoSplit:
    train_end: pd.Timestamp  # last training date (inclusive)
    val_end: pd.Timestamp    # last validation date (inclusive)
    test_start: pd.Timestamp
    last_date: pd.Timestamp

    def label(self, target_dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        d = pd.to_datetime(target_dates)
        out = np.where(d <= self.train_end, "train", np.where(d <= self.val_end, "val", "test"))
        return out


def chronological_split(dates: Iterable, val_frac: float = 0.15, test_frac: float = 0.15) -> ChronoSplit:
    """Split sorted unique dates into train / validation / test blocks (no shuffling)."""
    if val_frac <= 0 or test_frac <= 0 or val_frac + test_frac >= 0.8:
        raise ValueError("val_frac and test_frac must be > 0 and sum to < 0.8")
    u = np.array(sorted(pd.to_datetime(pd.Series(list(dates))).unique()))
    n = len(u)
    if n < 60:
        raise ValueError("Need at least 60 distinct dates for a chronological split")
    n_test, n_val = int(round(n * test_frac)), int(round(n * val_frac))
    n_train = n - n_val - n_test
    return ChronoSplit(pd.Timestamp(u[n_train - 1]), pd.Timestamp(u[n_train + n_val - 1]), pd.Timestamp(u[n_train + n_val]), pd.Timestamp(u[-1]))


def assert_no_overlap(split_labels: np.ndarray, target_dates: pd.Series) -> None:
    """Sanity check used in tests: every training target date precedes every validation/test target date."""
    d = pd.to_datetime(target_dates).to_numpy()
    tr, va, te = d[split_labels == "train"], d[split_labels == "val"], d[split_labels == "test"]
    if len(tr) and len(va) and tr.max() >= va.min():
        raise AssertionError("train/validation overlap")
    if len(va) and len(te) and va.max() >= te.min():
        raise AssertionError("validation/test overlap")


def leave_one_group_out(groups: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Index pairs (train_idx, test_idx) holding out every row of one group at a time (product-level holdout)."""
    g = groups.reset_index(drop=True)
    out = []
    for val in g.unique():
        test = np.where(g == val)[0]
        train = np.where(g != val)[0]
        out.append((train, test))
    return out


def horizon_group(h: np.ndarray) -> np.ndarray:
    return np.where(h <= 7, "1-7 days", np.where(h <= 14, "8-14 days", "15-30 days"))


def block_bootstrap_wape_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, block_ids: np.ndarray,
                              n_boot: int = 400, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap (resampling whole blocks, e.g. target weeks) of WAPE(A) - WAPE(B).

    Positive values mean B is better than A. Returns the point estimate and a 95% percentile interval.
    """
    rng = np.random.default_rng(seed)
    blocks = pd.Series(np.arange(len(y))).groupby(block_ids).apply(lambda s: s.to_numpy())
    keys = list(blocks.index)
    base = wape(y, p_a) - wape(y, p_b)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([blocks.iloc[k] for k in pick])
        diffs.append(wape(y[idx], p_a[idx]) - wape(y[idx], p_b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"wape_diff": float(base), "ci_low": float(lo), "ci_high": float(hi), "significant": bool(lo > 0 or hi < 0)}


def standardized_residual_quantiles(y: np.ndarray, p: np.ndarray, coverage: float) -> tuple[float, float]:
    """Quantiles of (y - p) / sqrt(p + 1); used to build count-aware prediction intervals."""
    z = (np.asarray(y, float) - np.asarray(p, float)) / np.sqrt(np.clip(p, 0, None) + 1.0)
    a = (1 - coverage) / 2
    return float(np.quantile(z, a)), float(np.quantile(z, 1 - a))
