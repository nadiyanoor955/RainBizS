"""Image loading, validation, normalisation, colour analysis and image-folder synchronisation.

``scan_image_directory`` is what lets externally generated photos replace the demonstration
illustrations without changing product IDs: files are matched by ``{product_id}_{view}.<ext>`` and an
image is treated as *external* when its extension is not the generated ``.png`` or when its SHA-256 differs
from the hash recorded at generation time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from skimage.color import rgb2lab

from src.utils.config import PATHS, ROOT, resolve
from src.utils.helpers import sha256_file

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
MIN_SIDE = 64
VIEWS = ["open", "folded", "detail"]
EXTERNAL_SOURCE = "External image (user-supplied)"
SYNTHETIC_SOURCE = "RainBiz synthetic illustration (Pillow)"

NAMED_COLOURS = {
    "Black": (30, 30, 36), "Navy": (26, 44, 96), "Royal Blue": (40, 92, 205), "Sky Blue": (112, 172, 232),
    "Grey": (128, 134, 144), "Red": (200, 40, 52), "Burgundy": (124, 28, 48), "Pink": (236, 128, 172),
    "Yellow": (246, 200, 42), "Green": (44, 142, 92), "Orange": (236, 122, 42), "Purple": (112, 62, 164),
    "Teal": (30, 140, 152), "White": (244, 244, 246), "Beige": (216, 196, 160), "Clear": (206, 228, 242),
}


class ImageValidationError(ValueError):
    """Raised when an image cannot be used (missing, corrupt, too small)."""


# --------------------------------------------------------------------------------------
def load_image(path: str | Path) -> Image.Image:
    """Load an image as RGB, raising :class:`ImageValidationError` with a readable reason."""
    p = Path(path)
    if not p.exists():
        raise ImageValidationError(f"Image file not found: {p.name}")
    try:
        with Image.open(p) as im:
            im.load()
            img = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(f"Cannot read image {p.name}: {exc}") from exc
    if min(img.size) < MIN_SIDE:
        raise ImageValidationError(f"Image {p.name} is too small ({img.size[0]}x{img.size[1]}; need >= {MIN_SIDE}px)")
    return img


def validate_image(path: str | Path) -> tuple[bool, str]:
    try:
        load_image(path)
        return True, "ok"
    except ImageValidationError as exc:
        return False, str(exc)


def load_for_encoding(path: str | Path, synthetic: bool) -> Image.Image:
    """Load an image; for RainBiz illustrations remove the caption band / badge so features describe the product."""
    img = load_image(path)
    if synthetic:
        w, h = img.size
        img = img.crop((0, 0, w, int(h * (1 - 58 / 512))))
        arr = np.array(img)
        bg = arr[5, 5].copy()
        arr[: int(34 * w / 512), int(w * 0.62):] = bg
        img = Image.fromarray(arr)
    return img


def resize_normalise(img: Image.Image, size: int = 224) -> np.ndarray:
    """Resize to ``size``x``size`` (letterboxed, aspect preserved) and scale to float32 [0, 1] HWC."""
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.LANCZOS)
    bg = np.array(img)[:2, :2].reshape(-1, 3).mean(axis=0).astype(np.uint8)
    canvas = Image.new("RGB", (size, size), tuple(int(v) for v in bg))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def foreground_mask(arr01: np.ndarray, thresh: float = 0.10) -> np.ndarray:
    """Boolean mask of pixels that differ from the border-estimated background colour."""
    h, w, _ = arr01.shape
    border = np.concatenate([arr01[0], arr01[-1], arr01[:, 0], arr01[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr01 - bg, axis=2)
    mask = dist > thresh
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return mask


def nearest_colour_name(rgb: tuple[float, float, float]) -> str:
    names = list(NAMED_COLOURS)
    pal = np.array([NAMED_COLOURS[n] for n in names], dtype=np.float32)[None] / 255.0
    lab_pal = rgb2lab(pal)[0]
    lab = rgb2lab(np.array(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0)[0, 0]
    return names[int(np.argmin(np.linalg.norm(lab_pal - lab, axis=1)))]


def delta_e(rgb_a: tuple[float, float, float], rgb_b: tuple[float, float, float]) -> float:
    la = rgb2lab(np.array(rgb_a, dtype=np.float32).reshape(1, 1, 3) / 255.0)[0, 0]
    lb = rgb2lab(np.array(rgb_b, dtype=np.float32).reshape(1, 1, 3) / 255.0)[0, 0]
    return float(np.linalg.norm(la - lb))


def dominant_colours(arr01: np.ndarray, mask: np.ndarray, k: int = 3, seed: int = 0) -> list[dict[str, Any]]:
    """K-means dominant colours on foreground pixels -> [{rgb, share, name}] sorted by share."""
    px = arr01[mask] if mask.sum() > 50 else arr01.reshape(-1, 3)
    if len(px) > 6000:
        idx = np.random.default_rng(seed).choice(len(px), 6000, replace=False)
        px = px[idx]
    k = max(1, min(k, len(np.unique(px.round(2), axis=0))))
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(px.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=k) / len(labels)
    out = []
    for i in np.argsort(-shares):
        rgb = tuple(int(v) for v in np.clip(centers[i] * 255, 0, 255))
        out.append({"rgb": rgb, "share": float(shares[i]), "name": nearest_colour_name(rgb)})
    return out


def visual_descriptors(img: Image.Image, size: int = 224) -> dict[str, Any]:
    """Interpretable image descriptors (colour, shape, texture) for the Multimodal Lab and comparisons."""
    arr = resize_normalise(img, size)
    mask = foreground_mask(arr)
    fg = arr[mask] if mask.any() else arr.reshape(-1, 3)
    hsv = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(mask)
    if len(xs):
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        aspect = float(bw / bh)
        fill = float(mask.sum() / (bw * bh))
        flipped = mask[:, ::-1]
        symmetry = float((mask & flipped).sum() / max(1, (mask | flipped).sum()))
    else:
        aspect, fill, symmetry = 1.0, 0.0, 0.0
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float((edges > 0)[mask].mean()) if mask.any() else 0.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    complexity = float(lap[mask].std()) if mask.any() else 0.0
    doms = dominant_colours(arr, mask, 3)
    return {
        "dominant_colours": doms,
        "primary_colour_name": doms[0]["name"],
        "mean_rgb": [float(v) for v in (fg.mean(axis=0) * 255)],
        "brightness": float(gray[mask].mean() / 255) if mask.any() else float(gray.mean() / 255),
        "saturation": float(hsv[..., 1][mask].mean() / 255) if mask.any() else 0.0,
        "contrast": float(gray[mask].std() / 255) if mask.any() else 0.0,
        "edge_density": edge_density,
        "pattern_complexity": complexity,
        "foreground_fill_ratio": fill,
        "aspect_ratio": aspect,
        "symmetry": symmetry,
        "foreground_share": float(mask.mean()),
    }


# --------------------------------------------------------------------------------------
# Image folder synchronisation
# --------------------------------------------------------------------------------------
@dataclass
class ImageScan:
    metadata: pd.DataFrame
    problems: list[str]


def _load_hash_manifest() -> dict[str, str]:
    if PATHS.image_manifest.exists():
        try:
            return json.loads(PATHS.image_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def save_hash_manifest(hashes: dict[str, str]) -> None:
    PATHS.image_manifest.parent.mkdir(parents=True, exist_ok=True)
    PATHS.image_manifest.write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def scan_image_directory(products: pd.DataFrame, base_metadata: pd.DataFrame | None = None, root: Path | None = None,
                         hashes: dict[str, str] | None = None, views: list[str] | None = None) -> ImageScan:
    """Match files on disk to ``(product_id, view)`` and classify each as synthetic or external.

    * Any non-PNG file named ``{product_id}_{view}.<ext>`` takes precedence (user replacement).
    * A PNG whose SHA-256 differs from the recorded generated hash is treated as external as well.
    * Product attributes in the metadata always come from ``products`` so IDs stay consistent.
    """
    root = Path(root) if root else ROOT
    hashes = hashes if hashes is not None else _load_hash_manifest()
    views = views or VIEWS
    base = base_metadata.set_index("image_id") if base_metadata is not None and not base_metadata.empty else None
    rows, problems = [], []
    for p in products.to_dict("records"):
        pdir = root / p["image_directory"]
        for v in views:
            stem = f'{p["product_id"]}_{v}'
            cands = [pdir / f"{stem}{e}" for e in IMAGE_EXTS if (pdir / f"{stem}{e}").exists()]
            if base is not None and f"{stem}" not in base.index and not cands:
                continue  # view not part of this dataset
            if not cands:
                if base is None and not hashes:
                    continue
                problems.append(f"Missing image for {stem}")
                path = pdir / f"{stem}.png"
                rows.append(_row(p, v, path, root, None, True, "missing", 0, 0))
                continue
            non_png = [c for c in cands if c.suffix.lower() != ".png"]
            path = non_png[0] if non_png else cands[0]
            rp = path.relative_to(root).as_posix()
            sha = sha256_file(path)
            external = bool(non_png) or (rp in hashes and hashes[rp] != sha) or (rp not in hashes and bool(hashes))
            ok, msg = validate_image(path)
            w = h = 0
            if ok:
                with Image.open(path) as im:
                    w, h = im.size
            else:
                problems.append(msg)
            rows.append(_row(p, v, path, root, sha, not external, "ok" if ok else "invalid", w, h))
    return ImageScan(pd.DataFrame(rows), problems)


def _row(p: dict[str, Any], view: str, path: Path, root: Path, sha: str | None, synthetic: bool, status: str, w: int, h: int) -> dict[str, Any]:
    try:
        rp = path.relative_to(root).as_posix()
    except ValueError:
        rp = path.as_posix()
    return dict(
        image_id=f'{p["product_id"]}_{view}', product_id=p["product_id"], image_path=rp, image_view=view,
        primary_colour=p["colour"], secondary_colour=p["secondary_colour"], umbrella_type=p["product_type"],
        material=p["material"], handle_type=p["handle_type"], design_style=p["design_style"],
        image_source=SYNTHETIC_SOURCE if synthetic else EXTERNAL_SOURCE, synthetic_flag=int(synthetic),
        sha256=sha or "", width=w, height=h, status=status,
    )


def abs_path(image_path: str) -> Path:
    return resolve(image_path)
