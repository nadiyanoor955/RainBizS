"""Local synthetic product-illustration generator (Pillow).

These are **clearly labelled synthetic vector-style illustrations**, not photographs. They exist so the
multimodal pipeline runs end-to-end without any external service. To use realistic photos, follow
``docs/IMAGE_GENERATION_PROMPTS.md`` and drop the files into the product's image folder; the pipeline
detects replaced files via SHA-256 and re-extracts embeddings automatically (product IDs do not change).

Each product gets up to three views: ``open`` (canopy open), ``folded`` (closed/furled) and ``detail``
(close-up of canopy pattern, handle and opening mechanism).
"""
from __future__ import annotations

import colorsys
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from src.utils.config import PATHS
from src.utils.helpers import sha256_file

VIEWS = ["open", "folded", "detail"]
OUT = 512
SS = 2  # supersampling factor
S = OUT * SS

COLOURS: dict[str, tuple[int, int, int]] = {
    "Black": (30, 30, 36), "Navy": (26, 44, 96), "Royal Blue": (40, 92, 205), "Sky Blue": (112, 172, 232),
    "Grey": (128, 134, 144), "Red": (200, 40, 52), "Burgundy": (124, 28, 48), "Pink": (236, 128, 172),
    "Yellow": (246, 200, 42), "Green": (44, 142, 92), "Orange": (236, 122, 42), "Purple": (112, 62, 164),
    "Teal": (30, 140, 152), "White": (244, 244, 246), "Clear": (206, 228, 242), "Beige": (216, 196, 160),
}
BG_TOP, BG_BOTTOM = (246, 248, 252), (226, 232, 242)
METAL = (150, 156, 166)
INK = (24, 30, 46)


# ----------------------------------------------------------------------------- colour helpers
def _c(name: str) -> tuple[int, int, int]:
    return COLOURS.get(name, (128, 128, 128))


def _shade(c: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(v * f, 0, 255)) for v in c)  # type: ignore[return-value]


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))  # type: ignore[return-value]


def _saturate(c: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    h, s, v = colorsys.rgb_to_hsv(*(x / 255 for x in c))
    r, g, b = colorsys.hsv_to_rgb(h, float(np.clip(s * f, 0, 1)), v)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _background() -> Image.Image:
    arr = np.zeros((S, S, 3), dtype=np.uint8)
    t = np.linspace(0, 1, S)[:, None]
    for i in range(3):
        arr[:, :, i] = (BG_TOP[i] * (1 - t) + BG_BOTTOM[i] * t).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def _floor_shadow(img: Image.Image, cx: int, y: int, w: int) -> None:
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(sh)
    d.ellipse([cx - w // 2, y - 14 * SS, cx + w // 2, y + 14 * SS], fill=(40, 50, 80, 70))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10 * SS)))


# ----------------------------------------------------------------------------- canopy geometry
def _canopy(cx: float, ytop: float, width: float, n_panels: int, tilt: float = 0.10, height_ratio: float = 0.46):
    """Return (panel_polygons, rib_polylines, base_points) for the visible front half of a dome."""
    R, H = width / 2, width * height_ratio
    n_vis = max(2, n_panels // 2)
    beta = 1.38
    phis = [-math.pi / 2 + k * math.pi / n_vis for k in range(n_vis + 1)]
    ts = np.linspace(0, 1, 28)

    def rib(phi: float, tt: np.ndarray = ts):
        th = beta * tt
        rho = np.sin(th) / math.sin(beta)
        x = cx + R * rho * math.sin(phi)
        y = ytop + H * (1 - np.cos(th)) / (1 - math.cos(beta)) + tilt * width * rho * math.cos(phi)
        return list(zip(x.tolist(), y.tolist()))

    ribs = [rib(p) for p in phis]
    panels = []
    for k in range(n_vis):
        edge = []
        for u in np.linspace(0, 1, 14):
            phi = phis[k] + u * (phis[k + 1] - phis[k])
            x = cx + R * math.sin(phi)
            y = ytop + H + tilt * width * math.cos(phi) - 0.035 * width * math.sin(math.pi * u)  # scallop
            edge.append((x, y))
        panels.append(ribs[k] + edge + ribs[k + 1][::-1])
    base = [r[-1] for r in ribs]
    return panels, ribs, base


# ----------------------------------------------------------------------------- patterns
def _pattern(layer: Image.Image, style: str, c1, c2, rng: np.random.Generator, bbox, density: float) -> None:
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = [int(v) for v in bbox]
    step = int((46 / density) * SS / 2)
    if style == "Checked":
        for x in range(x0, x1, step):
            d.line([(x, y0), (x, y1)], fill=(*c2, 150), width=int(5 * SS / 2))
        for y in range(y0, y1, step):
            d.line([(x0, y), (x1, y)], fill=(*c2, 150), width=int(5 * SS / 2))
    elif style == "Polka Dot":
        r = int(step * 0.24)
        for j, y in enumerate(range(y0, y1, step)):
            for x in range(x0 + (step // 2 if j % 2 else 0), x1, step):
                d.ellipse([x - r, y - r, x + r, y + r], fill=(*c2, 255))
    elif style == "Geometric":
        for j, y in enumerate(range(y0, y1, step)):
            for x in range(x0, x1, step):
                o = step // 2 if j % 2 else 0
                d.polygon([(x + o, y), (x + o + step // 2, y + step), (x + o - step // 2, y + step)], fill=(*c2, 215))
    elif style == "Floral":
        n = int(26 * density) + 10
        for _ in range(n):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            r = rng.uniform(0.9, 1.5) * step * 0.34
            for a in range(5):
                ang = a * 2 * math.pi / 5 + rng.uniform(0, 0.3)
                px, py = x + math.cos(ang) * r, y + math.sin(ang) * r
                d.ellipse([px - r * 0.55, py - r * 0.55, px + r * 0.55, py + r * 0.55], fill=(*c2, 235))
            d.ellipse([x - r * 0.35, y - r * 0.35, x + r * 0.35, y + r * 0.35], fill=(246, 200, 60, 255))
            lx, ly = x + r * 1.5, y + r * 1.1
            d.ellipse([lx - r * 0.5, ly - r * 0.25, lx + r * 0.5, ly + r * 0.25], fill=(60, 140, 90, 200))
    elif style == "Camouflage":
        tones = [_shade(c1, 0.7), _mix(c1, c2, 0.5), _shade(c2, 0.8)]
        for _ in range(int(40 * density) + 20):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            rx, ry = rng.uniform(40, 110) * SS / 2, rng.uniform(25, 70) * SS / 2
            d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(*tones[int(rng.integers(0, 3))], 255))
    elif style == "Kids Print":
        cols = [c2, (255, 255, 255), _c("Red"), _c("Sky Blue"), _c("Yellow")]
        for _ in range(int(34 * density) + 14):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            r = rng.uniform(14, 30) * SS / 2
            col = cols[int(rng.integers(0, len(cols)))]
            pts = []
            for k in range(10):
                rr = r if k % 2 == 0 else r * 0.45
                a = -math.pi / 2 + k * math.pi / 5
                pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
            d.polygon(pts, fill=(*col, 255))
    elif style == "Ombre Gradient":
        arr = np.zeros((layer.height, layer.width, 4), dtype=np.uint8)
        t = np.clip((np.arange(layer.height) - y0) / max(1, y1 - y0), 0, 1)[:, None]
        for i in range(3):
            arr[:, :, i] = (c1[i] * (1 - t) + c2[i] * t).astype(np.uint8)
        arr[:, :, 3] = 255
        layer.paste(Image.fromarray(arr, "RGBA"))
    elif style == "Minimalist":
        w = int(y1 - y0)
        d.rectangle([x0, y1 - int(w * 0.07), x1, y1 + 40], fill=(*c2, 255))


# ----------------------------------------------------------------------------- handles
def _handle(img: Image.Image, kind: str, cx: float, y: float, c_accent, scale: float = 1.0) -> float:
    """Draw a handle whose shaft end is at (cx, y). Returns the lowest y used."""
    d = ImageDraw.Draw(img)
    u = SS * scale
    dark = (34, 36, 44)
    if kind == "J-Hook":
        r = 44 * u
        d.rectangle([cx - 8 * u, y, cx + 8 * u, y + 70 * u], fill=dark)
        d.arc([cx - 2 * r + 8 * u, y + 70 * u - r, cx + 8 * u, y + 70 * u + r], 0, 190, fill=dark, width=int(16 * u))
        return y + 70 * u + r + 8 * u
    if kind == "Straight Grip":
        d.rounded_rectangle([cx - 15 * u, y, cx + 15 * u, y + 118 * u], radius=int(14 * u), fill=dark)
        d.rectangle([cx - 17 * u, y + 4 * u, cx + 17 * u, y + 16 * u], fill=METAL)
        d.rounded_rectangle([cx - 15 * u, y + 100 * u, cx + 15 * u, y + 118 * u], radius=int(8 * u), fill=c_accent)
        return y + 118 * u
    if kind == "Ergonomic Rubber":
        d.rounded_rectangle([cx - 24 * u, y, cx + 24 * u, y + 135 * u], radius=int(22 * u), fill=(52, 54, 62))
        for k in range(4):
            yy = y + (30 + k * 24) * u
            d.line([(cx - 22 * u, yy), (cx + 22 * u, yy + 5 * u)], fill=_shade((52, 54, 62), 0.6), width=int(4 * u))
        d.rounded_rectangle([cx - 24 * u, y, cx + 24 * u, y + 20 * u], radius=int(8 * u), fill=c_accent)
        d.ellipse([cx - 6 * u, y + 118 * u, cx + 6 * u, y + 130 * u], fill=METAL)
        return y + 135 * u
    if kind == "Wrist-Loop":
        d.rounded_rectangle([cx - 14 * u, y, cx + 14 * u, y + 100 * u], radius=int(12 * u), fill=dark)
        d.ellipse([cx - 11 * u, y + 82 * u, cx + 11 * u, y + 104 * u], outline=c_accent, width=int(5 * u))
        d.arc([cx - 30 * u, y + 90 * u, cx + 30 * u, y + 170 * u], 0, 180, fill=c_accent, width=int(6 * u))
        d.arc([cx - 30 * u, y + 90 * u, cx + 30 * u, y + 170 * u], 180, 360, fill=c_accent, width=int(6 * u))
        return y + 170 * u
    # Wooden Crook
    wood, wood_d = (150, 100, 58), (112, 74, 40)
    r = 46 * u
    d.rectangle([cx - 9 * u, y, cx + 9 * u, y + 84 * u], fill=wood)
    d.rectangle([cx - 11 * u, y, cx + 11 * u, y + 12 * u], fill=METAL)
    d.arc([cx - 2 * r + 9 * u, y + 84 * u - r, cx + 9 * u, y + 84 * u + r], 0, 190, fill=wood, width=int(19 * u))
    d.arc([cx - 2 * r + 9 * u, y + 84 * u - r, cx + 9 * u, y + 84 * u + r], 0, 190, fill=wood_d, width=int(5 * u))
    d.line([(cx - 4 * u, y + 14 * u), (cx - 4 * u, y + 80 * u)], fill=wood_d, width=int(3 * u))
    return y + 84 * u + r + 10 * u


# ----------------------------------------------------------------------------- views
def _rich(appeal: float) -> float:
    return float(np.clip(0.5 + appeal * 1.1, 0.0, 1.0))


def _render_open(p: dict[str, Any], appeal: float, rng: np.random.Generator) -> Image.Image:
    img = _background()
    rich = _rich(appeal)
    c1 = _saturate(_c(p["colour"]), 0.85 + 0.3 * rich)
    c2 = _c(p["secondary_colour"])
    style = p["design_style"]
    transparent = style == "Transparent Clear" or p["colour"] == "Clear"
    size_frac = 0.40 + (float(np.clip(p["canopy_size"], 16, 64)) - 16) / (64 - 16) * 0.50
    width = size_frac * S * 0.92
    cx = S / 2
    ytop = S * 0.10 + (1 - size_frac) * S * 0.10
    n_panels = 12 if p["product_type"] in ("Golf", "Windproof Vented") else (6 if p["canopy_size"] < 22 else 8)
    panels, ribs, base = _canopy(cx, ytop, width, n_panels)
    base_y = max(pt[1] for pt in base) + 0.05 * width
    floor_y = S * 0.855
    _floor_shadow(img, int(cx), int(floor_y), int(S * 0.34))

    # shaft + handle (behind canopy)
    d = ImageDraw.Draw(img)
    shaft_top = ytop + width * 0.18
    handle_y = floor_y - 165 * SS
    handle_y = max(handle_y, base_y + 20 * SS)
    d.rectangle([cx - 6 * SS, shaft_top, cx + 6 * SS, handle_y + 4 * SS], fill=_shade(METAL, 0.9))
    d.line([(cx - 2 * SS, shaft_top), (cx - 2 * SS, handle_y)], fill=(210, 214, 222), width=2 * SS)
    handle_col = c2 if p["product_type"] in ("Kids",) else _shade(c1, 0.85)
    _handle(img, p["handle_type"], cx, handle_y, handle_col)

    # canopy
    can = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(can)
    mask = Image.new("L", img.size, 0)
    md = ImageDraw.Draw(mask)
    for k, poly in enumerate(panels):
        phi_mid = -math.pi / 2 + (k + 0.5) * math.pi / len(panels)
        bright = 0.74 + 0.26 * math.cos(phi_mid) ** 0.8
        col = c1
        if style == "Striped" and k % 2 == 1:
            col = c2
        if transparent:
            fill = (*_mix(c1, (235, 245, 252), 0.55), 92)
        else:
            fill = (*_shade(col, bright), 255)
        cd.polygon(poly, fill=fill)
        md.polygon(poly, fill=255)
    img_can = can
    if not transparent and style not in ("Solid Classic", "Striped"):
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        _pattern(layer, style, c1, c2, rng, (cx - width / 2, ytop, cx + width / 2, base_y), 0.8 + 0.8 * rich)
        layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
        # shading over the pattern as well
        img_can.alpha_composite(layer)
        shade_ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shade_ov)
        for k, poly in enumerate(panels):
            phi_mid = -math.pi / 2 + (k + 0.5) * math.pi / len(panels)
            a = int(110 * (1 - (0.74 + 0.26 * math.cos(phi_mid) ** 0.8)) / 0.26 * 0.7)
            sd.polygon(poly, fill=(10, 14, 30, np.clip(a, 0, 120)))
        shade_ov.putalpha(ImageChops.multiply(shade_ov.getchannel("A"), mask))
        img_can.alpha_composite(shade_ov)
    img.alpha_composite(img_can)

    # gloss highlight (stronger for high visual appeal)
    gl = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    hx = cx - width * 0.16
    gd.polygon([(hx - 0.05 * width, ytop + 0.04 * width), (hx + 0.03 * width, ytop + 0.04 * width),
                (hx + 0.10 * width, ytop + 0.40 * width), (hx - 0.05 * width, ytop + 0.40 * width)],
               fill=(255, 255, 255, int(30 + 90 * rich)))
    gl = gl.filter(ImageFilter.GaussianBlur(14 * SS))
    gl.putalpha(ImageChops.multiply(gl.getchannel("A"), mask))
    img.alpha_composite(gl)

    # ribs, tips, finial
    d = ImageDraw.Draw(img)
    rib_col = (30, 34, 46, 255) if not transparent else (70, 80, 100, 255)
    for r in ribs:
        d.line(r, fill=rib_col, width=int(2.6 * SS))
    for (bx, by) in base:
        d.ellipse([bx - 5 * SS, by - 5 * SS, bx + 5 * SS, by + 5 * SS], fill=METAL)
    if rich > 0.55 and not transparent:  # decorative trim on higher-appeal designs
        for k in range(len(panels)):
            pts = panels[k]
            edge = pts[len(ribs[0]):len(ribs[0]) + 14]
            d.line(edge, fill=(*c2, 255), width=int(5 * SS))
    d.ellipse([cx - 9 * SS, ytop - 10 * SS, cx + 9 * SS, ytop + 8 * SS], fill=METAL)
    d.polygon([(cx - 5 * SS, ytop - 8 * SS), (cx + 5 * SS, ytop - 8 * SS), (cx, ytop - 34 * SS)], fill=_shade(METAL, 0.85))
    return img


def _render_folded(p: dict[str, Any], appeal: float, rng: np.random.Generator) -> Image.Image:
    img = _background()
    rich = _rich(appeal)
    c1 = _saturate(_c(p["colour"]), 0.85 + 0.3 * rich)
    c2 = _c(p["secondary_colour"])
    style = p["design_style"]
    transparent = style == "Transparent Clear" or p["colour"] == "Clear"
    folds = int(p["fold_count"])
    length = {0: 0.76, 2: 0.62, 3: 0.55, 5: 0.44}.get(folds, 0.55) * S
    if p["product_type"] == "Golf":
        length = 0.82 * S
    thick = (0.085 + (0.03 if folds >= 3 else 0.0) + (0.015 if folds == 5 else 0)) * S
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = S / 2
    top, bottom = S * 0.455 - length / 2, S * 0.455 + length / 2
    handle_len = 150 * SS if p["handle_type"] != "Wrist-Loop" else 170 * SS
    can_top, can_bot = top, bottom - handle_len - (0.05 * S if folds == 0 else 0.0)
    # furled canopy silhouette
    ys = np.linspace(can_top, can_bot, 60)
    u = (ys - can_top) / (can_bot - can_top)
    prof = (np.sin(np.pi * np.clip(u, 0, 1)) ** 0.55) * 0.5 + 0.5 * np.clip(u * 2.2, 0, 1) * (1 - np.clip((u - 0.8) * 5, 0, 1))
    wid = thick * (0.28 + 0.72 * np.clip(prof, 0, 1))
    left = [(cx - w / 2, y) for w, y in zip(wid, ys)]
    right = [(cx + w / 2, y) for w, y in zip(wid, ys)]
    poly = left + right[::-1]
    fill = (*_mix(c1, (235, 245, 252), 0.5), 150) if transparent else (*c1, 255)
    d.polygon(poly, fill=fill)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    pat = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pd_ = ImageDraw.Draw(pat)
    # diagonal wrap folds
    n_f = 11 + int(6 * rich)
    for k in range(n_f):
        yy = can_top + (k + 0.5) * (can_bot - can_top) / n_f
        shade_col = (*_shade(c1, 0.62), 170)
        pd_.line([(cx - thick, yy + thick * 0.35), (cx + thick, yy - thick * 0.15)], fill=shade_col, width=int(5 * SS))
    if style == "Striped":
        for k in range(0, n_f, 2):
            yy = can_top + (k + 0.5) * (can_bot - can_top) / n_f
            pd_.line([(cx - thick, yy + thick * 0.35), (cx + thick, yy - thick * 0.15)], fill=(*c2, 255), width=int(15 * SS))
    elif style in ("Polka Dot", "Floral", "Geometric", "Kids Print", "Checked", "Camouflage"):
        _pattern(pat, style, c1, c2, rng, (cx - thick, can_top, cx + thick, can_bot), 0.7 + 0.6 * rich)
    elif style == "Ombre Gradient":
        _pattern(pat, style, c1, c2, rng, (cx - thick, can_top, cx + thick, can_bot), 1.0)
    pat.putalpha(ImageChops.multiply(pat.getchannel("A"), mask))
    layer.alpha_composite(pat)
    # cylinder shading
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.polygon([(x + wid[i] * 0.18, y) for i, (x, y) in enumerate(left)] + [(x - wid[i] * 0.05, y) for i, (x, y) in list(enumerate(right))[::-1]],
               fill=(0, 0, 0, 0))
    for i in range(len(ys) - 1):
        w = wid[i]
        sd.polygon([(cx + w * 0.12, ys[i]), (cx + w * 0.5, ys[i]), (cx + w * 0.5, ys[i + 1]), (cx + w * 0.12, ys[i + 1])], fill=(0, 0, 0, 55))
        sd.polygon([(cx - w * 0.30, ys[i]), (cx - w * 0.14, ys[i]), (cx - w * 0.14, ys[i + 1]), (cx - w * 0.30, ys[i + 1])], fill=(255, 255, 255, int(40 + 70 * rich)))
    sh.putalpha(ImageChops.multiply(sh.getchannel("A"), mask))
    layer.alpha_composite(sh)
    d = ImageDraw.Draw(layer)
    d.line(left, fill=(20, 24, 36, 255), width=int(2.4 * SS))
    d.line(right, fill=(20, 24, 36, 255), width=int(2.4 * SS))
    # strap + snap
    sy = can_top + (can_bot - can_top) * 0.58
    sw = float(np.interp(0.58, u, wid))
    d.rounded_rectangle([cx - sw / 2 - 4 * SS, sy - 16 * SS, cx + sw / 2 + 4 * SS, sy + 16 * SS], radius=int(6 * SS), fill=c2 if style != "Solid Classic" else _shade(c1, 0.55))
    d.ellipse([cx - 9 * SS, sy - 9 * SS, cx + 9 * SS, sy + 9 * SS], fill=METAL)
    # tip ferrule
    d.polygon([(cx - 6 * SS, can_top + 4 * SS), (cx + 6 * SS, can_top + 4 * SS), (cx, can_top - 40 * SS)], fill=METAL)
    # telescopic joints for folding umbrellas
    if folds:
        seg_y = can_bot
        for k in range(folds):
            sw_ = 11 * SS - k * 1.2 * SS
            d.rectangle([cx - sw_ / 2, seg_y + k * (bottom - can_bot - handle_len + 50 * SS) / max(folds, 1) * 0.0, cx + sw_ / 2, can_bot + (k + 1) * 14 * SS], fill=METAL)
            d.rectangle([cx - sw_ / 2 - 3 * SS, can_bot + (k + 1) * 14 * SS - 4 * SS, cx + sw_ / 2 + 3 * SS, can_bot + (k + 1) * 14 * SS + 2 * SS], fill=_shade(METAL, 0.7))
        y_h = can_bot + folds * 14 * SS
    else:
        d.rectangle([cx - 6 * SS, can_bot, cx + 6 * SS, can_bot + 0.05 * S + 6 * SS], fill=METAL)
        y_h = can_bot + 0.05 * S
    handle_col = c2 if p["product_type"] in ("Kids",) else _shade(c1, 0.85)
    _handle(layer, p["handle_type"], cx, y_h, handle_col, scale=0.95)
    angle = -22 if folds else -12
    layer = layer.rotate(angle, resample=Image.BICUBIC, center=(S / 2, S / 2))
    _floor_shadow(img, int(S / 2 + math.sin(math.radians(-angle)) * length * 0.28), int(S * 0.86), int(S * 0.4))
    img.alpha_composite(layer)
    return img


def _render_detail(p: dict[str, Any], appeal: float, rng: np.random.Generator) -> Image.Image:
    img = _background()
    rich = _rich(appeal)
    c1 = _saturate(_c(p["colour"]), 0.85 + 0.3 * rich)
    c2 = _c(p["secondary_colour"])
    style = p["design_style"]
    transparent = style == "Transparent Clear" or p["colour"] == "Clear"
    d = ImageDraw.Draw(img)
    pad = 36 * SS
    # (1) canopy close-up on the left
    box = (pad, pad, int(S * 0.62), S - 150 * SS)
    sw_img = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), (*c1, 255))
    swd = ImageDraw.Draw(sw_img)
    W, H = sw_img.size
    n_p = 3
    for k in range(n_p):
        x0, x1 = k * W / n_p, (k + 1) * W / n_p
        col = c2 if (style == "Striped" and k % 2 == 1) else c1
        if transparent:
            col = _mix(c1, (240, 248, 252), 0.6)
        shade = 0.82 + 0.18 * math.cos((k - 1) * 0.9)
        swd.rectangle([x0, 0, x1, H], fill=(*_shade(col, shade), 255))
    if not transparent and style not in ("Solid Classic", "Striped"):
        lay = Image.new("RGBA", sw_img.size, (0, 0, 0, 0))
        _pattern(lay, style, c1, c2, rng, (0, 0, W, H), 1.0 + 0.8 * rich)
        if style == "Ombre Gradient":
            sw_img.alpha_composite(lay)
        else:
            sw_img.alpha_composite(lay)
    swd = ImageDraw.Draw(sw_img)
    for k in range(1, n_p):  # seams with stitching
        x = k * W / n_p
        swd.line([(x, 0), (x, H)], fill=(24, 28, 40, 255), width=int(5 * SS))
        for yy in range(0, int(H), 24 * SS):
            swd.line([(x + 9 * SS, yy), (x + 9 * SS, yy + 12 * SS)], fill=(255, 255, 255, 190), width=2 * SS)
    if transparent:
        swd.rectangle([0, 0, W, H], outline=(255, 255, 255, 255), width=3 * SS)
        swd.polygon([(W * 0.1, 0), (W * 0.2, 0), (W * 0.45, H), (W * 0.35, H)], fill=(255, 255, 255, 70))
    elif rich > 0.55:
        swd.rectangle([0, H - 26 * SS, W, H], fill=(*c2, 255))
    m = Image.new("L", sw_img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, W, H], radius=22 * SS, fill=255)
    img.paste(sw_img, (box[0], box[1]), m)
    d.rounded_rectangle(box, radius=22 * SS, outline=INK, width=2 * SS)
    # (2) handle close-up
    hb = (int(S * 0.66), pad, S - pad, pad + int(S * 0.34))
    d.rounded_rectangle(hb, radius=22 * SS, fill=(255, 255, 255), outline=INK, width=2 * SS)
    hl = Image.new("RGBA", img.size, (0, 0, 0, 0))
    hcx = (hb[0] + hb[2]) // 2
    ytop_h = hb[1] + 36 * SS
    _handle(hl, p["handle_type"], hcx, ytop_h, c2 if p["product_type"] == "Kids" else _shade(c1, 0.85), scale=1.05)
    ImageDraw.Draw(hl).rectangle([hcx - 7 * SS, hb[1] + 8 * SS, hcx + 7 * SS, ytop_h + 2 * SS], fill=_shade(METAL, 0.9))
    hm = Image.new("L", img.size, 0)
    ImageDraw.Draw(hm).rounded_rectangle(hb, radius=22 * SS, fill=255)
    hl.putalpha(ImageChops.multiply(hl.getchannel("A"), hm))
    img.alpha_composite(hl)
    # (3) opening mechanism
    mb = (int(S * 0.66), hb[3] + 22 * SS, S - pad, S - 150 * SS)
    d.rounded_rectangle(mb, radius=22 * SS, fill=(255, 255, 255), outline=INK, width=2 * SS)
    mcx, mcy = (mb[0] + mb[2]) // 2, (mb[1] + mb[3]) // 2 - 12 * SS
    mech = p["opening_mechanism"]
    if mech == "Manual":
        d.rounded_rectangle([mcx - 14 * SS, mcy - 70 * SS, mcx + 14 * SS, mcy + 70 * SS], radius=10 * SS, fill=METAL)
        d.rounded_rectangle([mcx - 30 * SS, mcy - 20 * SS, mcx + 30 * SS, mcy + 14 * SS], radius=10 * SS, fill=_shade(c1, 0.8))
        d.polygon([(mcx, mcy - 62 * SS), (mcx - 12 * SS, mcy - 42 * SS), (mcx + 12 * SS, mcy - 42 * SS)], fill=INK)
    else:
        d.rounded_rectangle([mcx - 14 * SS, mcy - 70 * SS, mcx + 14 * SS, mcy + 70 * SS], radius=10 * SS, fill=(50, 54, 64))
        d.ellipse([mcx - 30 * SS, mcy - 30 * SS, mcx + 30 * SS, mcy + 30 * SS], fill=(40, 140, 100) if mech == "Auto Open" else (28, 100, 200), outline=INK, width=3 * SS)
        d.polygon([(mcx - 10 * SS, mcy - 12 * SS), (mcx + 14 * SS, mcy), (mcx - 10 * SS, mcy + 12 * SS)], fill=(255, 255, 255))
        if mech == "Auto Open/Close":
            d.polygon([(mcx + 10 * SS, mcy - 52 * SS), (mcx + 24 * SS, mcy - 40 * SS), (mcx - 4 * SS, mcy - 40 * SS)], fill=(28, 100, 200))
    return img


_RENDER = {"open": _render_open, "folded": _render_folded, "detail": _render_detail}


def _caption(img: Image.Image, text: str, sub: str) -> Image.Image:
    """Bottom caption band + 'SYNTHETIC ILLUSTRATION' watermark, drawn at output resolution."""
    d = ImageDraw.Draw(img)
    w, h = img.size
    d.rectangle([0, h - 58, w, h], fill=(20, 32, 64))
    d.text((14, h - 54), text, fill=(255, 255, 255), font=_font(17))
    d.text((14, h - 30), sub, fill=(170, 200, 235), font=_font(13))
    badge = "SYNTHETIC ILLUSTRATION"
    f = _font(11)
    tw = d.textlength(badge, font=f)
    d.rounded_rectangle([w - tw - 22, 10, w - 8, 30], radius=5, fill=(255, 255, 255), outline=(200, 80, 60))
    d.text((w - tw - 15, 13), badge, fill=(200, 60, 40), font=f)
    return img


def render_view(product: dict[str, Any], view: str, appeal: float, seed: int) -> Image.Image:
    """Render one RGB illustration (512x512) of a product view."""
    rng = np.random.default_rng([seed, abs(hash_str(product["product_id"] + view))])
    big = _RENDER[view](product, appeal, rng)
    out = big.convert("RGB").resize((OUT, OUT), Image.LANCZOS)
    if view == "detail":
        d = ImageDraw.Draw(out)
        lines = [f'Canopy {product["canopy_size"]}" | {product["material"]}',
                 f'{product["fold_count"]}-fold | {product["opening_mechanism"]} | Windproof: {"yes" if product["windproof"] else "no"}',
                 f'Handle: {product["handle_type"]} | Waterproof {product["waterproof_rating"]}/5 | Style: {product["design_style"]}']
        for i, t in enumerate(lines):
            d.text((18, 366 + i * 20), t, fill=(40, 52, 80), font=_font(14))
    sub = f'{product["product_type"]} | {product["canopy_size"]}" | {view.upper()}'
    return _caption(out, f'{product["product_id"]}  {product["product_name"]}', sub)


def hash_str(s: str) -> int:
    h = 2166136261
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def image_path_for(product_dir: Path, product_id: str, view: str, ext: str = "png") -> Path:
    return product_dir / f"{product_id}_{view}.{ext}"


def generate_images(products: pd.DataFrame, ground_truth: pd.DataFrame | None, seed: int = 42,
                    views_per_product: int = 3, root: Path | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Render all demonstration images and return (image_metadata DataFrame, {rel_path: sha256}).

    ``root`` is the directory that ``products.image_directory`` is relative to (defaults to the project root).
    """
    root = Path(root) if root else PATHS.root
    appeal_map = {}
    if ground_truth is not None and not ground_truth.empty:
        appeal_map = ground_truth.set_index("product_id")["visual_appeal"].to_dict()
    views = VIEWS[: max(1, min(views_per_product, 3))]
    rows, hashes = [], {}
    for p in products.to_dict("records"):
        pdir = root / p["image_directory"]
        pdir.mkdir(parents=True, exist_ok=True)
        for v in views:
            path = image_path_for(pdir, p["product_id"], v)
            img = render_view(p, v, float(appeal_map.get(p["product_id"], 0.0)), seed)
            img.save(path, format="PNG", optimize=True)
            rp = path.relative_to(root).as_posix()
            hashes[rp] = sha256_file(path)
            rows.append(dict(
                image_id=f'{p["product_id"]}_{v}', product_id=p["product_id"], image_path=rp, image_view=v,
                primary_colour=p["colour"], secondary_colour=p["secondary_colour"], umbrella_type=p["product_type"],
                material=p["material"], handle_type=p["handle_type"], design_style=p["design_style"],
                image_source="RainBiz synthetic illustration (Pillow)", synthetic_flag=1))
    return pd.DataFrame(rows), hashes


def contact_sheet(paths: list[Path], cols: int = 6, thumb: int = 200) -> Image.Image:
    rows = math.ceil(len(paths) / cols)
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (255, 255, 255))
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((thumb, thumb))
        sheet.paste(im, ((i % cols) * thumb, (i // cols) * thumb))
    return sheet
