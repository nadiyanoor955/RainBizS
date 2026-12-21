"""Small shared helpers (formatting, hashing, logging)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"rainbiz.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def safe_div(a: float, b: float, default: float = float("nan")) -> float:
    try:
        if b is None or a is None or b == 0 or (isinstance(b, float) and math.isnan(b)):
            return default
        return float(a) / float(b)
    except (TypeError, ZeroDivisionError):
        return default


def fmt_money(x: float | None, symbol: str = "$", decimals: int = 0) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    sign = "-" if x < 0 else ""
    return f"{sign}{symbol}{abs(x):,.{decimals}f}"


def fmt_num(x: float | None, decimals: int = 0) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:,.{decimals}f}"


def fmt_pct(x: float | None, decimals: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:.{decimals}f}%"


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_dataframe(df: pd.DataFrame) -> str:
    """Stable content hash of a DataFrame (used for dataset versioning)."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas objects to JSON-serialisable Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def json_dumps(obj: Any, **kw: Any) -> str:
    return json.dumps(to_jsonable(obj), **kw)


def chunks(seq: Iterable, n: int):
    buf = []
    for x in seq:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def slugify(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "item"


def rainfall_category(mm: float) -> str:
    """Daily rainfall category used throughout the app."""
    if mm is None or (isinstance(mm, float) and math.isnan(mm)):
        return "Unknown"
    if mm < 0.1:
        return "No rain"
    if mm < 2.5:
        return "Light"
    if mm < 10:
        return "Moderate"
    if mm < 35:
        return "Heavy"
    return "Very heavy"


RAIN_CATEGORY_ORDER = ["No rain", "Light", "Moderate", "Heavy", "Very heavy"]
