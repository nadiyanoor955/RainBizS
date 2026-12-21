"""Image encoders and the persistent embedding store.

Encoders (recorded with every vector):

* ``hog_color`` – deterministic fallback: HSV colour histograms + dominant colours + HOG + shape descriptors.
  Always available, no downloads.
* ``resnet18`` – torchvision ResNet-18 (ImageNet) 512-d global-pool features. Used only when the weights are
  already cached locally, or when downloading is explicitly allowed in Settings / ``.env``.

Embeddings are cached on disk (``dataset/processed/embeddings_<encoder>.npz`` + a JSON index) and are only
recomputed for images whose SHA-256 changed – never on a dashboard refresh.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog

from src.utils.config import PATHS, resolve
from src.utils.helpers import get_logger
from src.vision.image_processor import (ImageValidationError, dominant_colours, foreground_mask, load_for_encoding,
                                        resize_normalise)

log = get_logger("vision")
RESNET_WEIGHTS_FILE = "resnet18-f37072fd.pth"


class EncoderUnavailable(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
class BaseEncoder:
    name = "base"
    dim = 0
    description = ""

    def encode(self, images: list[Image.Image]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class HogColourEncoder(BaseEncoder):
    """Classical, deterministic visual descriptor (no model weights)."""

    name = "hog_color"
    description = "HSV colour histograms + dominant colours + HOG + shape/texture descriptors (classical fallback)"
    SIZE = 128

    def __init__(self) -> None:
        self.dim = len(self._single(Image.new("RGB", (128, 128), (200, 200, 200))))

    @staticmethod
    def _l2(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    def _single(self, img: Image.Image) -> np.ndarray:
        arr = resize_normalise(img, self.SIZE)
        mask = foreground_mask(arr)
        px = arr[mask] if mask.sum() > 30 else arr.reshape(-1, 3)
        hsv = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv_px = hsv[mask] if mask.sum() > 30 else hsv.reshape(-1, 3)
        h_hist = np.histogram(hsv_px[:, 0], bins=24, range=(0, 180))[0].astype(np.float32)
        s_hist = np.histogram(hsv_px[:, 1], bins=8, range=(0, 256))[0].astype(np.float32)
        v_hist = np.histogram(hsv_px[:, 2], bins=8, range=(0, 256))[0].astype(np.float32)
        hs = np.histogram2d(hsv_px[:, 0], hsv_px[:, 1], bins=(8, 4), range=((0, 180), (0, 256)))[0].ravel().astype(np.float32)
        hist = np.concatenate([h_hist, s_hist, v_hist, hs])
        hist = hist / max(hist.sum(), 1.0)
        stats = np.concatenate([px.mean(axis=0), px.std(axis=0)])
        doms = dominant_colours(arr, mask, 3)
        dom = np.zeros(12, dtype=np.float32)
        for i, d in enumerate(doms[:3]):
            dom[i * 4: i * 4 + 3] = np.array(d["rgb"]) / 255.0
            dom[i * 4 + 3] = d["share"]
        gray = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        hg = hog(gray, orientations=8, pixels_per_cell=(32, 32), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True).astype(np.float32)
        ys, xs = np.where(mask)
        if len(xs):
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            fill, aspect = mask.sum() / (bw * bh), bw / bh
            fl = mask[:, ::-1]
            sym = (mask & fl).sum() / max(1, (mask | fl).sum())
        else:
            fill = aspect = sym = 0.0
        edges = (cv2.Canny(gray, 60, 160) > 0)
        edge_d = edges[mask].mean() if mask.any() else 0.0
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        comp = lap[mask].std() / 100.0 if mask.any() else 0.0
        desc = np.array([fill, aspect / 2.0, sym, edge_d * 3.0, comp], dtype=np.float32)
        parts = [(self._l2(hist), 1.0), (self._l2(stats), 0.5), (dom, 0.6), (self._l2(hg), 0.8), (desc, 0.6)]
        return self._l2(np.concatenate([p * w for p, w in parts])).astype(np.float32)

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        return np.stack([self._single(i) for i in images]).astype(np.float32)


class ResNet18Encoder(BaseEncoder):
    name = "resnet18"
    dim = 512
    description = "torchvision ResNet-18 (ImageNet pretrained) global-average-pooled features"

    def __init__(self, allow_download: bool = False) -> None:
        try:
            import torch
            import torchvision
        except ImportError as exc:  # pragma: no cover
            raise EncoderUnavailable("PyTorch/torchvision not installed") from exc
        self.torch = torch
        weights_path = Path(torch.hub.get_dir()) / "checkpoints" / RESNET_WEIGHTS_FILE
        model = torchvision.models.resnet18(weights=None)
        if weights_path.exists():
            model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        elif allow_download:
            try:
                from torchvision.models import ResNet18_Weights
                model = torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)
            except Exception as exc:
                raise EncoderUnavailable(f"Could not download ResNet-18 weights: {exc}") from exc
        else:
            raise EncoderUnavailable("ResNet-18 weights are not cached locally and downloading is disabled")
        model.fc = torch.nn.Identity()
        self.model = model.eval()
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @staticmethod
    def weights_cached() -> bool:
        try:
            import torch
            return (Path(torch.hub.get_dir()) / "checkpoints" / RESNET_WEIGHTS_FILE).exists()
        except Exception:
            return False

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        batch = np.stack([(resize_normalise(i, 224) - self.mean) / self.std for i in images]).transpose(0, 3, 1, 2)
        with torch.no_grad():
            out = self.model(torch.from_numpy(batch.astype(np.float32))).numpy()
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.clip(norm, 1e-9, None)).astype(np.float32)


_ENCODER_CACHE: dict[str, BaseEncoder] = {}


def available_encoders(allow_download: bool = False) -> dict[str, dict[str, Any]]:
    """Status of every encoder (used by the Multimodal Lab 'extraction status' panel)."""
    status = {"hog_color": {"available": True, "reason": "always available", "description": HogColourEncoder.description}}
    cached = ResNet18Encoder.weights_cached()
    try:
        import torch  # noqa: F401
        torch_ok = True
    except ImportError:
        torch_ok = False
    status["resnet18"] = {
        "available": torch_ok and (cached or allow_download),
        "reason": "weights cached" if cached else ("download allowed (first use downloads ~45 MB)" if allow_download else "weights not cached; downloading disabled"),
        "description": ResNet18Encoder.description,
    }
    return status


def resolve_encoder_name(preferred: str = "auto", allow_download: bool = False) -> str:
    if preferred == "hog_color":
        return "hog_color"
    if preferred in ("resnet18", "auto"):
        if ResNet18Encoder.weights_cached() or (preferred == "resnet18" and allow_download):
            return "resnet18"
        if preferred == "resnet18":
            log.warning("ResNet-18 requested but unavailable; falling back to hog_color")
    return "hog_color"


def get_encoder(name: str, allow_download: bool = False) -> BaseEncoder:
    if name not in _ENCODER_CACHE:
        if name == "hog_color":
            _ENCODER_CACHE[name] = HogColourEncoder()
        elif name == "resnet18":
            _ENCODER_CACHE[name] = ResNet18Encoder(allow_download)
        else:
            raise EncoderUnavailable(f"Unknown encoder '{name}'")
    return _ENCODER_CACHE[name]


# --------------------------------------------------------------------------------------
# Embedding store
# --------------------------------------------------------------------------------------
@dataclass
class EmbeddingSet:
    encoder: str
    image_ids: list[str]
    product_ids: list[str]
    views: list[str]
    matrix: np.ndarray
    sha256: list[str] = field(default_factory=list)
    created_at: str = ""

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1]) if self.matrix.size else 0

    def product_matrix(self) -> tuple[list[str], np.ndarray]:
        """Aggregate view-level embeddings into one L2-normalised vector per product (mean pooling)."""
        pids = sorted(set(self.product_ids))
        out = []
        for pid in pids:
            idx = [i for i, p in enumerate(self.product_ids) if p == pid]
            v = self.matrix[idx].mean(axis=0)
            out.append(v / max(np.linalg.norm(v), 1e-9))
        return pids, np.stack(out) if out else np.zeros((0, self.dim))

    def by_product(self) -> dict[str, np.ndarray]:
        pids, m = self.product_matrix()
        return dict(zip(pids, m))

    def subset(self, product_ids: set[str] | list[str]) -> "EmbeddingSet":
        keep = [i for i, p in enumerate(self.product_ids) if p in set(product_ids)]
        return EmbeddingSet(self.encoder, [self.image_ids[i] for i in keep], [self.product_ids[i] for i in keep],
                            [self.views[i] for i in keep], self.matrix[keep], [self.sha256[i] for i in keep] if self.sha256 else [], self.created_at)


def _paths(encoder: str, processed: Path | None = None) -> tuple[Path, Path]:
    processed = processed or PATHS.processed
    return processed / f"embeddings_{encoder}.npz", processed / f"embedding_index_{encoder}.json"


def load_embeddings(encoder: str, processed: Path | None = None) -> EmbeddingSet | None:
    npz_path, idx_path = _paths(encoder, processed)
    if not npz_path.exists() or not idx_path.exists():
        return None
    try:
        z = np.load(npz_path, allow_pickle=False)
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        ids = [str(x) for x in z["image_ids"]]
        meta = idx["images"]
        return EmbeddingSet(encoder, ids, [meta[i]["product_id"] for i in ids], [meta[i]["view"] for i in ids], z["embeddings"],
                            [meta[i]["sha256"] for i in ids], idx.get("created_at", ""))
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        log.warning("Embedding cache unreadable (%s); it will be rebuilt", exc)
        return None


def save_embeddings(es: EmbeddingSet, processed: Path | None = None) -> None:
    npz_path, idx_path = _paths(es.encoder, processed)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, image_ids=np.array(es.image_ids), embeddings=es.matrix.astype(np.float32))
    idx = {
        "encoder": es.encoder, "dim": es.dim, "created_at": es.created_at, "n_images": len(es.image_ids),
        "images": {i: {"row": r, "product_id": p, "view": v, "sha256": s, "encoder": es.encoder}
                   for r, (i, p, v, s) in enumerate(zip(es.image_ids, es.product_ids, es.views, es.sha256))},
        "product_to_rows": {p: [r for r, q in enumerate(es.product_ids) if q == p] for p in sorted(set(es.product_ids))},
    }
    idx_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")


def ensure_embeddings(metadata: pd.DataFrame, encoder_name: str, allow_download: bool = False, force: bool = False,
                      processed: Path | None = None, root: Path | None = None, progress=None) -> tuple[EmbeddingSet, dict[str, int]]:
    """Compute (or incrementally update) embeddings for all valid images. Returns (set, stats)."""
    enc = get_encoder(encoder_name, allow_download)
    existing = None if force else load_embeddings(encoder_name, processed)
    cache = {}
    if existing is not None:
        for i, iid in enumerate(existing.image_ids):
            cache[iid] = (existing.sha256[i], existing.matrix[i])
    ids, pids, views, shas, vecs = [], [], [], [], []
    stats = {"reused": 0, "computed": 0, "skipped_invalid": 0}
    todo = []
    for r in metadata.to_dict("records"):
        if r.get("status", "ok") != "ok":
            stats["skipped_invalid"] += 1
            continue
        sha = r.get("sha256", "")
        if r["image_id"] in cache and cache[r["image_id"]][0] == sha and sha:
            ids.append(r["image_id"]); pids.append(r["product_id"]); views.append(r["image_view"]); shas.append(sha)
            vecs.append(cache[r["image_id"]][1]); stats["reused"] += 1
        else:
            todo.append(r)
    for n, r in enumerate(todo):
        try:
            path = (root / r["image_path"]) if root else resolve(r["image_path"])
            img = load_for_encoding(path, bool(r.get("synthetic_flag", 1)))
            v = enc.encode([img])[0]
        except ImageValidationError as exc:
            log.warning("Skipping %s: %s", r["image_id"], exc)
            stats["skipped_invalid"] += 1
            continue
        ids.append(r["image_id"]); pids.append(r["product_id"]); views.append(r["image_view"]); shas.append(r.get("sha256", "")); vecs.append(v)
        stats["computed"] += 1
        if progress:
            progress((n + 1) / max(1, len(todo)))
    order = np.argsort(ids)
    es = EmbeddingSet(encoder_name, [ids[i] for i in order], [pids[i] for i in order], [views[i] for i in order],
                      np.stack([vecs[i] for i in order]).astype(np.float32) if vecs else np.zeros((0, enc.dim), np.float32),
                      [shas[i] for i in order], datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if stats["computed"] or existing is None or force:
        save_embeddings(es, processed)
    return es, stats


def encode_uploaded(img: Image.Image, encoder_name: str, allow_download: bool = False) -> np.ndarray:
    """Embed a single uploaded image (not synthetic, so no caption cropping)."""
    return get_encoder(encoder_name, allow_download).encode([img])[0]
