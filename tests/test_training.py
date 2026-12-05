"""Unknown-only batches must not produce NaN loss or optimizer updates."""
import copy
import math

import pytest
import segmentation_models_pytorch as smp
import torch

from src.train import train_one_epoch, validate


def batch(label):
    return {"image": torch.ones(1, 3, 4, 4),
            "mask": torch.full((1, 4, 4), label, dtype=torch.long)}


def losses():
    return (torch.nn.CrossEntropyLoss(ignore_index=255),
            smp.losses.DiceLoss(mode="multiclass", ignore_index=255))


def run_training(model, batches):
    return train_one_epoch(model, batches, *losses(),
                           torch.optim.SGD(model.parameters(), lr=0.01),
                           "cpu", None, 1.0, False)


def test_unknown_batches_do_not_change_training_updates():
    model = torch.nn.Conv2d(3, 2, 1)
    reference = copy.deepcopy(model)
    actual = run_training(model, [batch(255), batch(1), batch(255)])
    expected = run_training(reference, [batch(1)])
    assert math.isfinite(actual)
    assert actual == pytest.approx(expected)
    for left, right in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(left, right)


def test_validation_skips_unknown_batches():
    model = torch.nn.Conv2d(3, 2, 1)
    expected = validate(model, [batch(1)], *losses(), "cpu", 2, 255)
    actual = validate(model, [batch(255), batch(1)], *losses(), "cpu", 2, 255)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("batches", [[], [batch(255)]])
def test_unlabeled_epochs_fail_clearly(batches):
    model = torch.nn.Conv2d(3, 2, 1)
    with pytest.raises(ValueError, match="no labeled pixels"):
        run_training(model, batches)
    with pytest.raises(ValueError, match="no labeled pixels"):
        validate(model, batches, *losses(), "cpu", 2, 255)


def test_nonfinite_loss_stops_before_optimizer_update():
    model = torch.nn.Conv2d(3, 2, 1)
    initial = copy.deepcopy(model.state_dict())
    invalid = batch(1)
    invalid["image"].fill_(float("nan"))
    with pytest.raises(ValueError, match="not finite"):
        run_training(model, [invalid])
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, initial[name])
    with pytest.raises(ValueError, match="not finite"):
        validate(model, [invalid], *losses(), "cpu", 2, 255)
