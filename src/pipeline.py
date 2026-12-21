"""End-to-end orchestration shared by the CLI scripts and the Streamlit UI.

Typical order::

    build_dataset()      -> synthetic CSVs + images + SQLite + embeddings
    train_models()       -> forecasting experiments, cold-start experiment, production models, reports
    build_all()          -> both
"""
from __future__ import annotations

import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from src.data.generator import GeneratorConfig, SyntheticDatasetGenerator, load_manifest, write_bundle
from src.database import db
from src.database.repository import Repository
from src.utils.config import PATHS, load_settings
from src.utils.helpers import get_logger
from src.vision.feature_extractor import ensure_embeddings, resolve_encoder_name
from src.vision.image_generator import generate_images
from src.vision.image_processor import save_hash_manifest, scan_image_directory

log = get_logger("pipeline")
Progress = Callable[[float, str], None]


def _noop(p: float, m: str) -> None:
    pass


def backup_existing(tag: str = "pre_regeneration") -> Path | None:
    """Backup DB, numerical CSVs and images before they are replaced. Returns the backup folder (or None)."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = PATHS.backups / f"{tag}_{stamp}"
    did = False
    if PATHS.db_path.exists():
        dest.mkdir(parents=True, exist_ok=True)
        try:
            db.backup_database(PATHS.db_path, dest)
            did = True
        except Exception as exc:  # backup must never block the user, but must be reported
            log.warning("DB backup failed: %s", exc)
    for src, name in ((PATHS.numerical, "numerical"), (PATHS.annotations, "annotations"), (PATHS.images, "images")):
        if src.exists() and any(src.rglob("*")):
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dest / name, dirs_exist_ok=True)
            did = True
    return dest if did else None


def build_dataset(settings: dict | None = None, progress: Progress = _noop, backup: bool = True,
                  clear_user_data: bool = False) -> dict:
    """Generate (or regenerate) the complete synthetic multimodal dataset and load it into SQLite."""
    t0 = time.time()
    settings = settings or load_settings()
    PATHS.ensure()
    cfg = GeneratorConfig.from_settings(settings)
    backup_dir = None
    if backup:
        progress(0.02, "Backing up existing data")
        backup_dir = backup_existing()
    progress(0.08, "Generating numerical tables")
    bundle = SyntheticDatasetGenerator(cfg).generate()
    # remove stale generated images (they were just backed up) so folders match the new catalogue
    for sub in ("existing", "competitor", "candidate"):
        shutil.rmtree(PATHS.images / sub, ignore_errors=True)
    manifest = write_bundle(bundle)
    progress(0.25, "Rendering product illustrations")
    meta0, hashes = generate_images(bundle["products"], bundle.ground_truth, seed=cfg.seed, views_per_product=cfg.images_per_product)
    save_hash_manifest(hashes)
    scan = scan_image_directory(bundle["products"], meta0, hashes=hashes)
    scan.metadata.to_csv(PATHS.image_metadata, index=False)
    progress(0.55, "Loading SQLite database")
    repo = Repository()
    counts = repo.load_dataset(bundle.tables, scan.metadata, manifest["dataset_version"], clear_user_data=clear_user_data)
    progress(0.7, "Extracting image embeddings")
    emb = refresh_embeddings(settings, scan.metadata, progress=lambda p: progress(0.7 + 0.25 * p, "Extracting image embeddings"))
    progress(1.0, "Dataset ready")
    return {"manifest": manifest, "row_counts": counts, "embedding": emb, "backup_dir": str(backup_dir) if backup_dir else None,
            "seconds": round(time.time() - t0, 1), "image_problems": scan.problems}


def refresh_embeddings(settings: dict | None = None, metadata: pd.DataFrame | None = None, force: bool = False,
                       progress: Callable[[float], None] | None = None) -> dict:
    """Sync the image folders with the DB and (incrementally) compute embeddings for the active encoder."""
    settings = settings or load_settings()
    repo = Repository()
    products = repo.products()
    if metadata is None:
        scan = scan_image_directory(products, repo.images().assign(sha256=lambda d: d["sha256"]) if repo.has_data() else None)
        metadata = scan.metadata
        repo.replace_product_images(metadata)
        metadata.to_csv(PATHS.image_metadata, index=False)
    vis = settings["vision"]
    enc = resolve_encoder_name(vis.get("encoder", "auto"), bool(vis.get("allow_model_download")))
    es, stats = ensure_embeddings(metadata, enc, bool(vis.get("allow_model_download")), force=force, progress=progress)
    return {"encoder": enc, "dim": es.dim, "n_images": len(es.image_ids), **stats}


def dataset_ready() -> bool:
    return Repository().has_data() and load_manifest() is not None


def models_ready() -> bool:
    return (PATHS.models / "forecast_registry.json").exists()


# --------------------------------------------------------------------------------------
# Model training / experiments
# --------------------------------------------------------------------------------------
def active_encoder(settings: dict) -> str:
    vis = settings["vision"]
    return resolve_encoder_name(vis.get("encoder", "auto"), bool(vis.get("allow_model_download")))


def train_models(settings: dict | None = None, progress: Progress = _noop, write_report: bool = True) -> dict:
    """Run forecasting + cold-start experiments, persist models/results, and regenerate ``research/research_results.md``."""
    from src.models.cold_start import ColdStartLab, attach_market_features, build_pool
    from src.models.forecasting import ForecastLab
    from src.models.reporting import build_report
    from src.vision.feature_extractor import load_embeddings

    t0 = time.time()
    settings = settings or load_settings()
    repo = Repository()
    if not repo.has_data():
        raise RuntimeError("No dataset found. Generate the dataset first (Dataset Studio or scripts/build_all.py).")
    enc = active_encoder(settings)
    es = load_embeddings(enc)
    if es is None:
        refresh_embeddings(settings)
        es = load_embeddings(enc)
    emb = es.by_product() if es is not None else None
    products, sales, weather, prefs = repo.products(), repo.sales(), repo.weather(), repo.preferences()
    version = repo.dataset_version()
    lab = ForecastLab(sales, weather, products, emb, settings, version, enc)
    fc = lab.run(progress=lambda p, m: progress(0.02 + 0.68 * p, m))
    progress(0.72, "Cold-start experiment")
    truth = pd.read_csv(PATHS.ground_truth) if PATHS.ground_truth.exists() else None
    pool, cand, catalogue = build_pool(products, sales, repo.competitor_market(), prefs, truth)
    pool, cand = attach_market_features(pool, catalogue, prefs), attach_market_features(cand, catalogue, prefs)
    cs = ColdStartLab(pool, cand, products, emb, settings, enc, version).run(progress=lambda p, m: progress(0.72 + 0.24 * p, m))
    meta = {"dataset_version": version, "seed": settings["generator"]["seed"], "encoder": enc}
    if write_report:
        progress(0.97, "Writing research report")
        (PATHS.research / "research_results.md").write_text(build_report(fc, cs, meta), encoding="utf-8")
    progress(1.0, "Models ready")
    return {"forecast": fc, "coldstart": cs, "meta": meta, "seconds": round(time.time() - t0, 1)}


def build_all(settings: dict | None = None, progress: Progress = _noop) -> dict:
    settings = settings or load_settings()
    d = build_dataset(settings, progress=lambda p, m: progress(0.4 * p, m))
    t = train_models(settings, progress=lambda p, m: progress(0.4 + 0.6 * p, m))
    return {"dataset": d, "models": t}
