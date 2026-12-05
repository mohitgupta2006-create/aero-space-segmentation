"""Guard against silent dataset corruption during preparation."""
import random
from pathlib import Path

import cv2
import numpy as np
import pytest

from data_prep import (collect_image_mask_pairs, process_and_save, resize_pair,
                       split_data, validate_output_directory)


def make_pair(directory, sample_id="one", shape=(8, 8)):
    directory.mkdir(parents=True, exist_ok=True)
    image = directory / f"{sample_id}_sat.jpg"
    mask = directory / f"{sample_id}_mask.png"
    cv2.imwrite(str(image), np.zeros((*shape, 3), dtype=np.uint8))
    cv2.imwrite(str(mask), np.full((*shape, 3), 255, dtype=np.uint8))
    return image, mask


def test_nested_dataset_discovery_and_duplicate_rejection(tmp_path):
    first = make_pair(tmp_path / "archive/train", "first")
    second = make_pair(tmp_path, "second")
    assert set(collect_image_mask_pairs(tmp_path)) == {first, second}
    make_pair(tmp_path / "archive/valid", "first")
    with pytest.raises(ValueError, match="Duplicate sample"):
        collect_image_mask_pairs(tmp_path)


def test_splits_are_reproducible_disjoint_and_preserve_random_state():
    pairs = [(Path(f"{i}_sat.jpg"), Path(f"{i}_mask.png")) for i in range(20)]
    state = random.getstate()
    splits = split_data(pairs, 0.8, 0.1, 42)
    assert random.getstate() == state
    assert splits == split_data(pairs, 0.8, 0.1, 42)
    assert [len(splits[key]) for key in ("train", "val", "test")] == [16, 2, 2]
    combined = sum(splits.values(), [])
    assert len(set(combined)) == len(pairs)
    assert pairs[0][0] == Path("0_sat.jpg")


@pytest.mark.parametrize("train,val", [(0.8, 0.3), (-0.1, 0.2), (0.8, 0),
                                       (float("nan"), 0.1), (0.8, float("inf"))])
def test_invalid_split_fractions(train, val):
    with pytest.raises(ValueError, match="fractions"):
        split_data([], train, val, 42)


def test_insufficient_samples_and_existing_outputs(tmp_path):
    with pytest.raises(ValueError, match="Not enough samples"):
        split_data([(Path("a"), Path("b"))], 0.8, 0.1, 42)
    validate_output_directory(tmp_path)
    directory = tmp_path / "val/masks"
    directory.mkdir(parents=True)
    (directory / "old_mask.png").write_bytes(b"old data")
    with pytest.raises(FileExistsError, match="Processed data already exists"):
        validate_output_directory(tmp_path)


def test_resize_preserves_mask_labels_and_rejects_misalignment(tmp_path):
    image, mask = make_pair(tmp_path)
    _, resized = resize_pair(image, mask, 4)
    assert resized.shape == (4, 4, 3)
    assert np.all(resized == 255)
    cv2.imwrite(str(mask), np.zeros((4, 8, 3), np.uint8))
    with pytest.raises(RuntimeError, match="dimensions must match"):
        resize_pair(image, mask, 4)


def test_failed_writes_are_not_counted_as_prepared(tmp_path, monkeypatch):
    pair = make_pair(tmp_path / "raw")
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    assert process_and_save([pair], tmp_path / "processed", "train", 4) == 0
