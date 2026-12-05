"""Dataset errors should identify broken pairs before training starts."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.dataset import DeepGlobeDataset, rgb_mask_to_class_indices


@pytest.fixture
def config(tmp_path):
    config = yaml.safe_load(Path("config.yaml").read_text())
    config["data"]["processed_dir"] = str(tmp_path)
    (tmp_path / "train/images").mkdir(parents=True)
    (tmp_path / "train/masks").mkdir(parents=True)
    return config


def write_image(config, folder, filename, size=8):
    path = Path(config["data"]["processed_dir"]) / "train" / folder / filename
    cv2.imwrite(str(path), np.zeros((size, size, 3), dtype=np.uint8))


def test_missing_mask_is_reported_during_initialization(config):
    write_image(config, "images", "one_sat.png")
    with pytest.raises(FileNotFoundError, match="Missing mask for one_sat.png"):
        DeepGlobeDataset("train", config)


def test_pairing_replaces_only_the_satellite_suffix(config):
    write_image(config, "images", "a_satellite_sat.png")
    write_image(config, "masks", "a_satellite_mask.png")
    sample = DeepGlobeDataset("train", config)[0]
    assert sample["image"].shape == (3, 8, 8)
    assert sample["mask"].shape == (8, 8)


def test_mismatched_pair_dimensions_identify_sample(config):
    write_image(config, "images", "one_sat.png")
    write_image(config, "masks", "one_mask.png", size=4)
    with pytest.raises(RuntimeError, match="one_sat.png.*dimensions must match"):
        DeepGlobeDataset("train", config)[0]


def test_invalid_split_and_mask_shape(config):
    with pytest.raises(ValueError, match="Unknown dataset split"):
        DeepGlobeDataset("validation", config)
    with pytest.raises(ValueError, match="RGB array"):
        rgb_mask_to_class_indices(np.zeros((8, 8), dtype=np.uint8))


def test_rgb_palette_and_unknown_pixels():
    colors = np.array([[(0, 255, 255), (255, 255, 0), (255, 0, 255),
                        (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)]], np.uint8)
    np.testing.assert_array_equal(rgb_mask_to_class_indices(colors),
                                  [[0, 1, 2, 3, 4, 5, 255]])
