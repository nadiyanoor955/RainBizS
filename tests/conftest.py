"""Shared fixtures. Tests never touch the live ``rainbiz.db``/dataset: everything is generated in memory or in tmp folders."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.generator import GeneratorConfig, SyntheticDatasetGenerator  # noqa: E402
from src.database.repository import Repository  # noqa: E402
from src.utils.config import DEFAULT_SETTINGS  # noqa: E402
from src.vision.image_generator import generate_images  # noqa: E402
from src.vision.image_processor import scan_image_directory  # noqa: E402


@pytest.fixture(scope="session")
def bundle():
    """Full-size synthetic dataset (730 days, 25 products) generated once per test session."""
    return SyntheticDatasetGenerator(GeneratorConfig(seed=11)).generate()


@pytest.fixture(scope="session")
def image_root(tmp_path_factory, bundle):
    """75 synthetic illustrations rendered into a temporary project root."""
    root = tmp_path_factory.mktemp("proj")
    meta, hashes = generate_images(bundle["products"], bundle.ground_truth, seed=11, views_per_product=3, root=root)
    return root, meta, hashes


@pytest.fixture(scope="session")
def scan(image_root, bundle):
    root, meta, hashes = image_root
    return scan_image_directory(bundle["products"], meta, root=root, hashes=hashes)


@pytest.fixture()
def repo(tmp_path, bundle, scan):
    """A fresh SQLite database loaded with the dataset."""
    r = Repository(tmp_path / "test.db")
    r.init()
    r.load_dataset(bundle.tables, scan.metadata, "testversion")
    return r


@pytest.fixture()
def settings():
    import copy
    return copy.deepcopy(DEFAULT_SETTINGS)
