#!/usr/bin/env python3
"""
src/model.py — Model factory for AeroSeg.

Provides functions to create, configure, and load the segmentation model
using segmentation-models-pytorch (smp).
"""

from pathlib import Path
from typing import Callable, Dict

import segmentation_models_pytorch as smp
import numpy as np
import torch
import torch.nn as nn


def get_model(config: Dict, pretrained: bool = True) -> nn.Module:
    """Create the segmentation model from config.

    Args:
        config: Configuration dictionary with 'model' and 'data' sections.
        pretrained: Initialize the encoder with pretrained weights for training.
            Set False when loading a complete checkpoint to avoid downloads.

    Returns:
        A segmentation model (smp.Unet) ready for training or inference.
    """
    model = smp.Unet(
        encoder_name=config["model"]["encoder"],
        encoder_weights=config["model"]["encoder_weights"] if pretrained else None,
        in_channels=config["model"]["in_channels"],
        classes=config["data"]["num_classes"],
        activation=None,
    )
    return model


def get_preprocessing_fn(config: Dict) -> Callable:
    """Get the locally configured RGB normalization function.

    Accepts float images in [0, 1]. Defaults to ImageNet mean/std for
    ResNet34; other training schemes can set model.mean and model.std.

    Args:
        config: Configuration dictionary with 'model' section.

    Returns:
        Preprocessing function that accepts and returns numpy arrays.
    """
    # Keep normalization local: recent SMP versions fetch preprocessing metadata
    # from the model hub, even when a complete checkpoint is already available.
    mean = np.asarray(config["model"].get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(config["model"].get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    if (mean.shape != (3,) or std.shape != (3,)
            or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std))
            or np.any(std <= 0)):
        raise ValueError("Model mean/std must contain three finite RGB values with positive std")

    def normalize(image):
        return (image - mean) / std

    return normalize


def load_checkpoint(
    model: nn.Module, checkpoint_path: str, device: str
) -> nn.Module:
    """Load model weights from a checkpoint file.

    Args:
        model: The model to load weights into.
        checkpoint_path: Path to the .pth checkpoint file.
        device: Device to map the checkpoint to ('cuda', 'mps', or 'cpu').

    Returns:
        The model with loaded weights, set to eval mode.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            str(checkpoint_path), map_location=device, weights_only=True
        )

        # Handle both raw state_dict and wrapped checkpoint formats
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        model = model.to(device)
        model.eval()
        return model

    except Exception as e:
        raise RuntimeError(f"Error loading checkpoint {checkpoint_path}: {e}")
