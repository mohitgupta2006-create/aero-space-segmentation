"""Regression tests that run without datasets or downloaded model weights."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from rasterio.transform import from_origin

from src.gis_export import mask_to_geojson, mask_to_geodataframe, export_geojson
from src.model import get_model, load_checkpoint
from src.predict import generate_overlay, predict_image


@pytest.fixture
def config():
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def test_overlay_filter_and_opacity():
    image = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.array([[0, 1], [255, 1]])
    colors = [[255, 0, 0], [0, 255, 0]]
    overlay = generate_overlay(image, mask, colors, 1, [1])
    np.testing.assert_array_equal(overlay[0, 0], image[0, 0])
    np.testing.assert_array_equal(overlay[0, 1], colors[1])
    np.testing.assert_array_equal(overlay[1, 0], image[1, 0])
    np.testing.assert_array_equal(generate_overlay(image, mask, colors, 0), image)
    np.testing.assert_array_equal(generate_overlay(image, mask, colors, 1, []), image)
    with pytest.raises(ValueError):
        generate_overlay(image, mask, colors, 1.1)


def test_prediction_preserves_dimensions_and_counts(config):
    class ConstantModel(torch.nn.Module):
        def forward(self, image):
            scores = torch.zeros((1, 6, *image.shape[2:]), device=image.device)
            scores[:, 4] = 1
            return scores

    config["data"]["img_size"] = 32
    model = ConstantModel()
    result = predict_image(np.zeros((17, 29, 3), dtype=np.uint8), model, config, "cpu")
    assert result["predicted_mask"].shape == (17, 29)
    assert result["class_pixel_counts"]["Water"] == 17 * 29
    assert result["class_area_pct"]["Water"] == 100
    with pytest.raises(ValueError, match="uint8"):
        predict_image(np.zeros((2, 2, 3), dtype=float), model, config, "cpu")


def test_local_export_does_not_invent_geographic_crs(config):
    mask = np.zeros((10, 10), dtype=np.uint8)
    gdf = mask_to_geodataframe(mask, config)
    assert gdf.crs is None
    assert gdf.iloc[0].area_m2 == 25
    collection = json.loads(mask_to_geojson(mask, config))
    assert collection["coordinate_space"] == "local_meters"
    assert collection["area_is_estimated"] is True
    assert "crs" not in collection


def test_projected_area_and_pixel_filter(config):
    mask = np.zeros((10, 10), dtype=np.uint8)
    transform = from_origin(500000, 2000000, 2, 2)
    gdf = mask_to_geodataframe(mask, config, transform, "EPSG:32643")
    assert gdf.iloc[0].area_m2 == 400
    assert gdf.crs.to_epsg() == 32643
    config["inference"]["min_polygon_area_px"] = 101
    assert mask_to_geodataframe(mask, config, transform, "EPSG:32643").empty


def test_geographic_area_and_wgs84_export(config):
    mask = np.zeros((10, 10), dtype=np.uint8)
    transform = from_origin(77, 28, 0.00001, 0.00001)
    gdf = mask_to_geodataframe(mask, config, transform, "EPSG:4326")
    assert 100 < gdf.iloc[0].area_m2 < 120
    projected = from_origin(500000, 2000000, 2, 2)
    collection = json.loads(mask_to_geojson(mask, config, projected, "EPSG:32643"))
    x, y = collection["features"][0]["geometry"]["coordinates"][0][0]
    assert 72 < x < 78 and 0 < y < 90


def test_empty_export_and_validation(config, tmp_path):
    mask = np.full((3, 3), 255, dtype=np.uint8)
    gdf = mask_to_geodataframe(mask, config)
    assert gdf.empty
    assert json.loads(mask_to_geojson(mask, config))["features"] == []
    export_geojson(gdf, tmp_path / "empty.geojson")
    assert json.loads((tmp_path / "empty.geojson").read_text())["features"] == []
    with pytest.raises(ValueError, match="both"):
        mask_to_geojson(mask, config, crs="EPSG:4326")
    config["gis"]["default_resolution_m"] = -1
    with pytest.raises(ValueError, match="resolution"):
        mask_to_geojson(mask, config)


@pytest.mark.parametrize("wrapped", [False, True])
def test_checkpoint_formats(tmp_path, wrapped):
    model = torch.nn.Conv2d(3, 6, 1)
    state = model.state_dict()
    path = tmp_path / "weights.pth"
    torch.save({"model_state_dict": state, "epoch": 1} if wrapped else state, path)
    loaded = load_checkpoint(torch.nn.Conv2d(3, 6, 1), str(path), "cpu")
    assert not loaded.training
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, state[key])


def test_model_creation_does_not_download_weights(config, monkeypatch):
    import src.model as model_module
    calls = {}
    def factory(**kwargs):
        calls.update(kwargs)
        return torch.nn.Identity()
    monkeypatch.setattr(model_module.smp, "Unet", factory)
    get_model(config, pretrained=False)
    assert calls["encoder_weights"] is None
    assert config["model"]["encoder_weights"] == "imagenet"


def test_small_training_dataset_keeps_partial_batch(config, tmp_path):
    from src.dataset import get_dataloaders
    config["data"]["processed_dir"] = str(tmp_path)
    config["training"]["num_workers"] = 0
    for split in ("train", "val", "test"):
        for directory in ("images", "masks"):
            (tmp_path / split / directory).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / split / "images/one_sat.png"), np.zeros((32, 32, 3), np.uint8))
        cv2.imwrite(str(tmp_path / split / "masks/one_mask.png"), np.zeros((32, 32, 3), np.uint8))
    train, _, _ = get_dataloaders(config)
    assert len(train) == 1
    assert next(iter(train))["image"].shape == (1, 3, 32, 32)
