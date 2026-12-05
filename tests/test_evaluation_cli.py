"""Evaluation reports retain run context and failures return a nonzero status."""
import json
import sys

import pytest
import torch
import yaml

import src.evaluate as evaluation


def test_cli_writes_metrics_report(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"data": {"num_classes": 2, "ignore_index": 255},
                                      "training": {"batch_size": 1},
                                      "class_names": ["urban", "water"]}))
    batch = {"image": torch.tensor([[[[2., 0.]], [[0., 2.]]]]),
             "mask": torch.tensor([[[0, 1]]])}
    monkeypatch.setattr(evaluation, "DeepGlobeDataset", lambda **kwargs: [batch])
    monkeypatch.setattr(evaluation, "DataLoader", lambda dataset, **kwargs: dataset)
    monkeypatch.setattr(evaluation, "get_device", lambda: "cpu")
    monkeypatch.setattr(evaluation, "get_model", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(evaluation, "load_checkpoint", lambda model, *args: model)
    report_path = tmp_path / "reports/test.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--config", str(config),
                                      "--checkpoint", "test.pth", "--output", str(report_path)])
    evaluation.main()
    report = json.loads(report_path.read_text())
    assert report["metrics"]["accuracy"] == 1
    assert report["metrics"]["miou"] == 1
    assert report["class_names"] == ["urban", "water"]
    assert report["split"] == "test"
    assert report["checkpoint"] == "test.pth"
    assert report["sample_count"] == 1


def test_missing_config_returns_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--config", str(tmp_path / "missing.yaml")])
    with pytest.raises(SystemExit) as error:
        evaluation.main()
    assert error.value.code == 1
