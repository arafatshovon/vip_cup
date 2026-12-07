"""Model definitions and checkpoint loading helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

from vip_cup.constants import BIOMARKERS


class BiomarkerResNet(nn.Module):
    """ResNet-50 adapted for one-channel OCT images and six binary outputs."""

    def __init__(self, num_outputs: int = len(BIOMARKERS)):
        super().__init__()
        backbone = models.resnet50(weights=None, zero_init_residual=True)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_outputs)
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)


def _extract_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            value = payload.get(key)
            if isinstance(value, dict):
                payload = value
                break
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Checkpoint does not contain a model state dictionary")
    result: dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not torch.is_tensor(value):
            continue
        name = str(key)
        for prefix in ("module.",):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        result[name] = value
    return result


def load_compatible_checkpoint(model: nn.Module, checkpoint: str | Path) -> None:
    """Load only a complete, shape-compatible ResNet checkpoint."""
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    raw_weights = _extract_state_dict(payload)
    expected = model.state_dict()
    weights = {}
    for key, value in raw_weights.items():
        normalized = key
        if normalized not in expected and f"backbone.{normalized}" in expected:
            normalized = f"backbone.{normalized}"
        weights[normalized] = value
    mismatched = [
        f"{key}: checkpoint {tuple(value.shape)}, model {tuple(expected[key].shape)}"
        for key, value in weights.items()
        if key in expected and value.shape != expected[key].shape
    ]
    if mismatched:
        raise ValueError("Checkpoint has incompatible tensor shapes: " + "; ".join(mismatched[:5]))
    compatible = {key: value for key, value in weights.items() if key in expected}
    missing = set(expected) - set(compatible)
    if missing:
        raise ValueError(
            "Checkpoint is not compatible with this six-output grayscale ResNet-50; "
            f"missing keys include: {', '.join(sorted(missing)[:5])}"
        )
    model.load_state_dict(compatible, strict=True)


def load_model_checkpoint(
    checkpoint: str | Path, device: torch.device | str = "cpu"
) -> tuple[BiomarkerResNet, dict]:
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    model = BiomarkerResNet()
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]
    elif isinstance(payload, dict) and "model" in payload:
        state = payload["model"]
    else:
        state = payload
    raw_weights = _extract_state_dict(state)
    expected = model.state_dict()
    weights = {}
    for key, value in raw_weights.items():
        normalized = key
        if normalized not in expected and f"backbone.{normalized}" in expected:
            normalized = f"backbone.{normalized}"
        weights[normalized] = value
    if set(weights) != set(expected):
        raise ValueError("Checkpoint model keys do not match the project's ResNet-50 architecture")
    model.load_state_dict(weights, strict=True)
    model.to(device)
    return model, payload if isinstance(payload, dict) else {}
