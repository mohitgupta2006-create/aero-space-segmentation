"""Evaluation matches whole-dataset metrics while processing one batch at a time."""
import pytest
import torch

from src.evaluate import compute_metrics, evaluate_dataset


def test_known_metrics_ignore_unknown_pixels():
    prediction = torch.tensor([0, 1, 0, 0, 1])
    target = torch.tensor([0, 1, 1, 255, 255])
    metrics = compute_metrics(prediction, target, 2, 255)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["per_class_iou"] == pytest.approx([0.5, 0.5])
    assert metrics["miou"] == pytest.approx(0.5)
    assert metrics["per_class_dice"] == pytest.approx([2 / 3, 2 / 3])
    assert metrics["macro_f1"] == metrics["mean_dice"]


def test_streaming_matches_whole_dataset_for_uneven_batches(monkeypatch):
    class IdentityModel(torch.nn.Module):
        def forward(self, image):
            return image

    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(5, 3, 4, 7, generator=generator)
    targets = torch.randint(0, 3, (5, 4, 7), generator=generator)
    targets[0, :2] = 255
    expected = compute_metrics(logits.argmax(1), targets, 3, 255)
    batches = [{"image": logits[:2], "mask": targets[:2]},
               {"image": logits[2:], "mask": targets[2:]}]
    # The previous implementation concatenated every predicted and target mask.
    def no_concatenation(*args, **kwargs):
        raise AssertionError("Evaluation must not retain and concatenate masks")
    monkeypatch.setattr(torch, "cat", no_concatenation)
    config = {"data": {"num_classes": 3, "ignore_index": 255},
              "class_names": ["urban", "forest", "water"]}
    actual = evaluate_dataset(IdentityModel(), iter(batches), config, "cpu")
    for key in expected:
        assert actual[key] == pytest.approx(expected[key])


def test_evaluation_rejects_empty_and_unlabeled_inputs():
    with pytest.raises(ValueError, match="shapes"):
        compute_metrics(torch.tensor([0]), torch.tensor([0, 1]), 2, 255)
    with pytest.raises(ValueError, match="No labeled pixels"):
        compute_metrics(torch.tensor([0]), torch.tensor([255]), 2, 255)
    config = {"data": {"num_classes": 2, "ignore_index": 255},
              "class_names": ["urban", "water"]}
    with pytest.raises(ValueError, match="No labeled pixels"):
        evaluate_dataset(torch.nn.Identity(), [], config, "cpu")
