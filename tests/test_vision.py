"""Vision pipeline: descriptors, encoders, embedding cache, similarity, uploads."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.vision import similarity as sim
from src.vision.feature_extractor import (HogColourEncoder, ensure_embeddings, get_encoder, load_embeddings, encode_uploaded)
from src.vision.image_processor import ImageValidationError, load_image, validate_image, visual_descriptors
from src.vision.uploads import open_upload, save_candidate_image


def _img(r, g, b, size=256):
    return Image.new("RGB", (size, size), (r, g, b))


def test_descriptors_detect_colour_and_ranges():
    d = visual_descriptors(_img(200, 20, 20))
    assert d["primary_colour_name"] in {"Red", "Maroon", "Pink", "Orange"}
    assert 0 <= d["brightness"] <= 1 and 0 <= d["saturation"] <= 1
    assert d["dominant_colours"][0]["share"] > 0.5


def test_hog_encoder_shape_norm_determinism():
    enc = HogColourEncoder()
    a = enc.encode([_img(10, 20, 200), _img(200, 20, 10)])
    assert a.shape == (2, enc.dim) and a.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(a, enc.encode([_img(10, 20, 200), _img(200, 20, 10)]))
    assert sim.cosine(a[0], a[1]) < 0.999


def test_cosine_properties():
    v = np.random.default_rng(0).normal(size=50)
    assert sim.cosine(v, v) == pytest.approx(1.0)
    assert sim.cosine(v, -v) == pytest.approx(-1.0)
    assert sim.cosine(v, np.zeros(50)) == 0.0
    M = sim.cosine_matrix(np.stack([v, -v]), np.stack([v]))
    assert M.shape == (2, 1)


def test_embeddings_cached_and_incremental(image_root, scan, tmp_path):
    root, _, _ = image_root
    meta = scan.metadata
    es, st = ensure_embeddings(meta, "hog_color", processed=tmp_path, root=root)
    assert st["computed"] == 75 and st["reused"] == 0
    assert es.matrix.shape == (75, 383) and len(es.by_product()) == 25
    assert load_embeddings("hog_color", tmp_path) is not None
    es2, st2 = ensure_embeddings(meta, "hog_color", processed=tmp_path, root=root)
    assert st2["computed"] == 0 and st2["reused"] == 75
    np.testing.assert_allclose(es.matrix, es2.matrix)
    changed = meta.copy()
    changed.loc[0, "sha256"] = "different"
    _, st3 = ensure_embeddings(changed, "hog_color", processed=tmp_path, root=root)
    assert st3["computed"] == 1


def test_catalogue_comparison_ranks_self_first_and_excludes(image_root, scan, tmp_path, bundle):
    root, _, _ = image_root
    es, _ = ensure_embeddings(scan.metadata, "hog_color", processed=tmp_path, root=root)
    q = es.by_product()["NEW-01"]
    res = sim.compare_to_catalogue(q, es, bundle["products"])
    assert res.iloc[0]["product_id"] == "NEW-01" and res.iloc[0]["cosine_max"] > 0.9
    res2 = sim.compare_to_catalogue(q, es, bundle["products"], group="Competitor", exclude={"NEW-01"})
    assert "NEW-01" not in set(res2["product_id"]) and set(res2["product_id"]) <= set(bundle["products"].query("product_group=='Competitor'")["product_id"])
    assert res2["cosine_max"].is_monotonic_decreasing
    assert 0 <= sim.differentiation_score("NEW-01", es, bundle["products"])["score"] <= 100


def test_resnet_encoder_path_with_random_weights(tmp_path, monkeypatch):
    """The deep encoder is exercised with randomly initialised weights placed in a temp TORCH_HOME (no download)."""
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    import src.vision.feature_extractor as fe
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    torch.hub.set_dir(str(tmp_path))
    ck = tmp_path / "checkpoints"
    ck.mkdir(parents=True)
    torch.save(tv.models.resnet18(weights=None).state_dict(), ck / fe.RESNET_WEIGHTS_FILE)
    monkeypatch.setattr(fe, "_ENCODER_CACHE", {})
    assert fe.resolve_encoder_name("auto") == "resnet18"
    enc = fe.get_encoder("resnet18")
    out = enc.encode([_img(10, 120, 200), _img(200, 120, 10)])
    assert out.shape == (2, 512)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)


def test_resnet_unavailable_falls_back(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import src.vision.feature_extractor as fe
    torch.hub.set_dir(str(tmp_path / "empty"))
    assert fe.resolve_encoder_name("auto", allow_download=False) == "hog_color"
    assert fe.available_encoders(False)["resnet18"]["available"] is False


# ------------------------------------------------------------------ uploads
def _png_bytes(size=(200, 200), color=(10, 100, 200), fmt="PNG"):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, format=fmt)
    return b.getvalue()


def test_upload_validation_errors():
    with pytest.raises(ImageValidationError):
        open_upload(b"", "a.png")
    with pytest.raises(ImageValidationError):
        open_upload(b"definitely not an image", "a.png")
    with pytest.raises(ImageValidationError):
        open_upload(_png_bytes(), "a.exe")
    with pytest.raises(ImageValidationError):
        open_upload(_png_bytes((20, 20)), "tiny.png")
    assert open_upload(_png_bytes(fmt="JPEG"), "ok.jpg").size == (200, 200)


def test_save_candidate_image_records_and_embeds(repo, tmp_path, monkeypatch):
    import src.vision.uploads as up
    bid = repo.create_brand("B")
    pid = repo.add_candidate_product(bid, product_name="P", product_type="Kids", selling_price=9)
    monkeypatch.setattr(up, "PATHS", type("P", (), {"uploads": tmp_path / "uploads"})())
    monkeypatch.setattr(up, "rel", lambda p: str(p))
    info = save_candidate_image(repo, pid, _png_bytes(), "x.png", "open")
    assert (tmp_path / "uploads" / pid).exists() and info["descriptors"]["primary_colour_name"]
    assert len(repo.images(candidate_product_id=pid)) == 1
    vec = encode_uploaded(load_image(info["path"]), "hog_color")
    assert vec.shape == (383,)
    ok, _ = validate_image(info["path"])
    assert ok
