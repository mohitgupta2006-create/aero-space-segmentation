#!/usr/bin/env python3
"""
src/evaluate.py — Evaluation module for AeroSeg.

Computes per-class and aggregate metrics (IoU, Dice, F1, Accuracy)
on a given dataset split using a trained model checkpoint.

Usage:
    python src/evaluate.py --config config.yaml --split test --checkpoint checkpoints/best.pth
"""

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassFBetaScore,
    MulticlassJaccardIndex,
)
from tqdm import tqdm
import yaml
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import DeepGlobeDataset
from src.model import get_model, load_checkpoint
from torch.utils.data import DataLoader


def get_device() -> str:
    """Auto-detect the best available device.

    Returns:
        Device string: 'cuda', 'mps', or 'cpu'.
    """
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _create_metrics(num_classes: int, ignore_index: int, device: str) -> MetricCollection:
    """Keep only confusion-matrix statistics, independent of dataset size."""
    options = {"num_classes": num_classes, "ignore_index": ignore_index}
    return MetricCollection({
        "per_class_iou": MulticlassJaccardIndex(**options, average="none"),
        "miou": MulticlassJaccardIndex(**options, average="macro"),
        "per_class_dice": MulticlassFBetaScore(**options, beta=1.0, average="none"),
        "mean_dice": MulticlassFBetaScore(**options, beta=1.0, average="macro"),
        "accuracy": MulticlassAccuracy(**options, average="micro"),
    }).to(device)


def _metric_results(metrics: MetricCollection) -> Dict:
    results = {name: value.cpu().tolist() for name, value in metrics.compute().items()}
    results["per_class_f1"] = results["per_class_dice"].copy()
    results["macro_f1"] = results["mean_dice"]
    return results


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> Dict:
    """Compute IoU, Dice/F1 and accuracy, excluding unknown target pixels."""
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes must match")
    if not torch.any(target != ignore_index):
        raise ValueError("No labeled pixels available for evaluation")
    metrics = _create_metrics(num_classes, ignore_index, pred.device)
    metrics.update(pred, target)
    return _metric_results(metrics)


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    config: Dict,
    device: str,
) -> Dict:
    """Evaluate the model on a full dataset split.

    Updates fixed-size metric statistics per batch without retaining masks.

    Args:
        model: The trained segmentation model (in eval mode).
        dataloader: DataLoader for the evaluation split.
        config: Configuration dictionary.
        device: Device to run on.

    Returns:
        Dictionary with per-class and aggregate metrics.
    """
    model.eval()
    num_classes = config["data"]["num_classes"]
    ignore_index = config["data"]["ignore_index"]
    class_names = config["class_names"]

    accumulator = _create_metrics(num_classes, ignore_index, device)
    labeled_pixels = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        labeled_pixels += int((masks != ignore_index).sum().item())
        accumulator.update(preds, masks)

    if labeled_pixels == 0:
        raise ValueError("No labeled pixels available for evaluation; check the dataset split")
    metrics = _metric_results(accumulator)

    # Print formatted table
    print("\n" + "=" * 55)
    print(f"{'Class':<22} {'IoU':>7} {'Dice':>7} {'F1':>7}")
    print("-" * 55)
    for i, name in enumerate(class_names):
        iou = metrics["per_class_iou"][i]
        dice = metrics["per_class_dice"][i]
        f1 = metrics["per_class_f1"][i]
        print(f"{name:<22} {iou:>7.3f} {dice:>7.3f} {f1:>7.3f}")
    print("-" * 55)
    print(
        f"{'Mean (mIoU)':<22} {metrics['miou']:>7.3f} "
        f"{metrics['mean_dice']:>7.3f} {metrics['macro_f1']:>7.3f}"
    )
    print(f"{'Accuracy:':<22} {metrics['accuracy']:>7.3f}")
    print("=" * 55)

    return metrics


def main() -> None:
    """Main evaluation entry point."""
    parser = argparse.ArgumentParser(description="Evaluate AeroSeg model.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pth",
        help="Path to model checkpoint (default: checkpoints/best.pth)",
    )
    parser.add_argument("--output", type=Path, help="Optional path for a JSON evaluation report.")
    args = parser.parse_args()

    # Load config
    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        raise SystemExit(1)

    device = get_device()
    print(f"Using device: {device}")
    print(f"Evaluating on: {args.split} split")
    print(f"Checkpoint: {args.checkpoint}")

    # Create dataset and loader
    try:
        dataset = DeepGlobeDataset(split=args.split, config=config, augment=False)
        dataloader = DataLoader(
            dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=config["training"].get("num_workers", 0),
            pin_memory=True,
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise SystemExit(1)

    if len(dataset) == 0:
        print(f"Error: {args.split} dataset is empty.")
        raise SystemExit(1)

    print(f"Dataset size: {len(dataset)} samples")

    # Load model
    try:
        model = get_model(config, pretrained=False)
        model = load_checkpoint(model, args.checkpoint, device)
    except Exception as e:
        print(f"Error loading model: {e}")
        raise SystemExit(1)

    # Evaluate
    metrics = evaluate_dataset(model, dataloader, config, device)
    if args.output is not None:
        report = {
            "checkpoint": args.checkpoint,
            "split": args.split,
            "sample_count": len(dataset),
            "class_names": config["class_names"],
            "metrics": metrics,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved evaluation report: {args.output}")


if __name__ == "__main__":
    main()
