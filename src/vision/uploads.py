"""Safe handling of user-uploaded product images (validation, normalised PNG copy on disk, DB record)."""
from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.database.repository import Repository
from src.utils.config import PATHS, rel
from src.utils.helpers import sha256_bytes
from src.vision.image_processor import ImageValidationError, visual_descriptors

MAX_BYTES = 15 * 1024 * 1024
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIEWS = ("open", "folded", "detail", "other")


def open_upload(data: bytes, filename: str = "upload") -> Image.Image:
    """Validate raw uploaded bytes and return an RGB image. Raises :class:`ImageValidationError` with a friendly message."""
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXT:
        raise ImageValidationError(f"Unsupported file type '{ext}'. Use PNG, JPG, WEBP or BMP.")
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise ImageValidationError(f"Image is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("The file is not a readable image.") from exc
    if min(img.size) < 64:
        raise ImageValidationError(f"Image is too small ({img.size[0]}x{img.size[1]}px); minimum is 64px per side.")
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    return img.convert("RGB")


def save_candidate_image(repo: Repository, candidate_product_id: str, data: bytes, filename: str, view: str = "open") -> dict:
    """Store an uploaded image for a candidate product (PNG under ``uploads/``) and register it in the database."""
    img = open_upload(data, filename)
    if view not in VIEWS:
        view = "other"
    safe = re.sub(r"[^A-Za-z0-9_-]", "", candidate_product_id)
    folder = PATHS.uploads / safe
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob(f"{safe}_{view}_*.png"))) + 1
    path = folder / f"{safe}_{view}_{n}.png"
    img.thumbnail((1024, 1024))
    img.save(path, format="PNG")
    desc = visual_descriptors(img)
    iid = repo.add_candidate_image(candidate_product_id, rel(path), view, sha256_bytes(path.read_bytes()), img.size[0], img.size[1],
                                   primary_colour=desc["primary_colour_name"])
    return {"image_id": iid, "path": rel(path), "descriptors": desc}
