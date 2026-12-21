"""Multimodal feature fusion: product metadata + visual embeddings -> a single product-level feature table.

Fusion strategy (early fusion at product level):

1. Extract image embeddings (one per view) and mean-pool them into one vector per product.
2. Reduce the pooled vectors with PCA (fitted only on the products allowed by the caller - e.g. training
   products inside a cold-start fold) to ``n_components`` visual features ``vis_pc1..k``.
3. One-hot encode categorical product metadata with a vocabulary fixed on the catalogue.
4. Join the resulting product-level vector to the time-dependent (sales, weather, price) features.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

CATEGORICAL = ["product_type", "colour", "design_style", "material", "handle_type", "opening_mechanism"]
NUMERIC = ["canopy_size", "fold_count", "windproof", "waterproof_rating"]


@dataclass
class ProductFeatureBuilder:
    """Fit once, then ``transform`` any product table (including unseen / user-created products)."""

    n_components: int = 6
    use_meta: bool = True
    use_visual: bool = True
    vocab_: dict[str, list[str]] = field(default_factory=dict)
    pca_: PCA | None = None
    pca_mean_: np.ndarray | None = None
    meta_columns_: list[str] = field(default_factory=list)
    visual_columns_: list[str] = field(default_factory=list)
    explained_variance_: list[float] = field(default_factory=list)

    def fit(self, products: pd.DataFrame, embeddings: dict[str, np.ndarray] | None = None,
            fit_product_ids: list[str] | None = None, vocab_products: pd.DataFrame | None = None) -> "ProductFeatureBuilder":
        vp = vocab_products if vocab_products is not None else products
        self.vocab_ = {c: sorted(vp[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL if c in vp.columns}
        self.meta_columns_ = ([f"meta_{c}={v}" for c, vals in self.vocab_.items() for v in vals] + [f"meta_{n}" for n in NUMERIC]) if self.use_meta else []
        self.visual_columns_ = []
        self.pca_ = None
        if self.use_visual and embeddings:
            ids = [p for p in (fit_product_ids or list(embeddings)) if p in embeddings]
            X = np.stack([embeddings[p] for p in ids])
            k = int(max(1, min(self.n_components, len(ids) - 1, X.shape[1])))
            self.pca_ = PCA(n_components=k, random_state=0).fit(X)
            self.visual_columns_ = [f"vis_pc{i + 1}" for i in range(k)]
            self.explained_variance_ = [float(v) for v in self.pca_.explained_variance_ratio_]
        return self

    def transform(self, products: pd.DataFrame, embeddings: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
        idx = products["product_id"].tolist()
        out = pd.DataFrame(index=idx)
        if self.use_meta:
            for c, vals in self.vocab_.items():
                col = products[c].astype(str).to_numpy()
                for v in vals:
                    out[f"meta_{c}={v}"] = (col == v).astype(float)
            for n in NUMERIC:
                out[f"meta_{n}"] = pd.to_numeric(products[n], errors="coerce").fillna(0).astype(float).to_numpy()
        if self.use_visual and self.pca_ is not None and embeddings is not None:
            have = [p for p in idx if p in embeddings]
            comp = pd.DataFrame(self.pca_.transform(np.stack([embeddings[p] for p in have])) if have else np.zeros((0, len(self.visual_columns_))),
                                index=have, columns=self.visual_columns_)
            out = out.join(comp)
            out[self.visual_columns_] = out[self.visual_columns_].fillna(0.0)
        out.index.name = "product_id"
        return out

    @property
    def columns(self) -> list[str]:
        return self.meta_columns_ + self.visual_columns_


def fuse_with_timeseries(ts_features: pd.DataFrame, product_features: pd.DataFrame, key: str = "product_id") -> pd.DataFrame:
    """Join product-level (static) features onto time-varying rows (step 4 of the fusion strategy)."""
    pf = product_features.reset_index().rename(columns={"index": key}) if product_features.index.name != key else product_features.reset_index()
    return ts_features.merge(pf, on=key, how="left", validate="many_to_one")
