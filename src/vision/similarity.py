"""Embedding-based and descriptor-based product comparison.

Visual similarity is **not** evidence of market demand or commercial success; it only quantifies how alike
two images look to the chosen encoder.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.vision.feature_extractor import EmbeddingSet
from src.vision.image_processor import delta_e, visual_descriptors

DISCLAIMER = ("Visual similarity only measures how alike two images look to the chosen encoder. "
              "It does not establish market demand, customer preference or commercial success.")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    bn = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return an @ bn.T


def catalogue_mean(es: EmbeddingSet) -> np.ndarray:
    return es.matrix.mean(axis=0)


def compare_to_catalogue(query_vec: np.ndarray, es: EmbeddingSet, products: pd.DataFrame, group: str | None = None,
                         exclude: set[str] | None = None) -> pd.DataFrame:
    """Rank catalogue products by similarity to ``query_vec``.

    ``cosine_max``/``cosine_mean`` are raw cosine similarities over a product's image views.
    ``relative_similarity`` is the cosine after subtracting the catalogue-mean embedding (mean-centred), which
    spreads values out when all vectors share a large common component.
    """
    mu = catalogue_mean(es)
    q_c = query_vec - mu
    rows = []
    prod = products.set_index("product_id")
    for pid in sorted(set(es.product_ids)):
        if pid not in prod.index or (exclude and pid in exclude):
            continue
        if group and prod.loc[pid, "product_group"] != group:
            continue
        idx = [i for i, p in enumerate(es.product_ids) if p == pid]
        raw = [cosine(query_vec, es.matrix[i]) for i in idx]
        cen = [cosine(q_c, es.matrix[i] - mu) for i in idx]
        best = int(np.argmax(raw))
        rows.append(dict(product_id=pid, product_name=prod.loc[pid, "product_name"], brand_name=prod.loc[pid, "brand_name"],
                         product_type=prod.loc[pid, "product_type"], best_matching_view=es.views[idx[best]],
                         cosine_max=max(raw), cosine_mean=float(np.mean(raw)), relative_similarity=float(np.mean(cen))))
    df = pd.DataFrame(rows)
    return df.sort_values("cosine_max", ascending=False).reset_index(drop=True) if not df.empty else df


def compare_descriptors(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Human-readable similarities/differences in colour, shape, texture between two descriptor dicts."""
    colour_de = delta_e(tuple(a["dominant_colours"][0]["rgb"]), tuple(b["dominant_colours"][0]["rgb"]))
    notes_same, notes_diff = [], []

    def cmp(label: str, x: float, y: float, tol: float) -> None:
        (notes_same if abs(x - y) <= tol else notes_diff).append(
            f"{label}: {x:.2f} vs {y:.2f}")

    if colour_de < 15:
        notes_same.append(f"Primary colour is very close ({a['primary_colour_name']} vs {b['primary_colour_name']}, ΔE {colour_de:.0f})")
    else:
        notes_diff.append(f"Primary colour differs ({a['primary_colour_name']} vs {b['primary_colour_name']}, ΔE {colour_de:.0f})")
    cmp("Pattern complexity", a["pattern_complexity"], b["pattern_complexity"], 6)
    cmp("Edge density", a["edge_density"], b["edge_density"], 0.03)
    cmp("Silhouette aspect ratio (w/h)", a["aspect_ratio"], b["aspect_ratio"], 0.15)
    cmp("Foreground fill ratio", a["foreground_fill_ratio"], b["foreground_fill_ratio"], 0.08)
    cmp("Saturation", a["saturation"], b["saturation"], 0.12)
    cmp("Brightness", a["brightness"], b["brightness"], 0.12)
    return {"colour_delta_e": colour_de, "similar": notes_same, "different": notes_diff}


def visual_comparison(img_a: Image.Image, img_b: Image.Image) -> dict[str, Any]:
    da, db = visual_descriptors(img_a), visual_descriptors(img_b)
    return {"descriptors_a": da, "descriptors_b": db, **compare_descriptors(da, db), "disclaimer": DISCLAIMER}


def product_similarity_matrix(es: EmbeddingSet, centered: bool = False) -> pd.DataFrame:
    pids, m = es.product_matrix()
    if centered:
        m = m - m.mean(axis=0)
    return pd.DataFrame(cosine_matrix(m, m), index=pids, columns=pids)


def differentiation_score(product_id_or_vec: str | np.ndarray, es: EmbeddingSet, products: pd.DataFrame,
                          group: str = "Competitor") -> dict[str, float]:
    """Visual differentiation = 1 - mean(top-3 relative similarities) mapped to 0-100 (higher = more distinct)."""
    if isinstance(product_id_or_vec, str):
        byp = es.by_product()
        if product_id_or_vec not in byp:
            return {"score": float("nan"), "nearest_similarity": float("nan")}
        q = byp[product_id_or_vec]
        excl = {product_id_or_vec}
    else:
        q, excl = product_id_or_vec, set()
    comp = compare_to_catalogue(q, es, products, group=group, exclude=excl)
    if comp.empty:
        return {"score": float("nan"), "nearest_similarity": float("nan")}
    top = comp["cosine_max"].head(3).mean()
    # raw cosine of normalised non-negative features sits high; stretch [0.6, 1.0] -> [100, 0]
    score = float(np.clip((1.0 - (top - 0.6) / 0.4) * 100, 0, 100))
    return {"score": score, "nearest_similarity": float(comp["cosine_max"].iloc[0]), "top3_mean": float(top)}
