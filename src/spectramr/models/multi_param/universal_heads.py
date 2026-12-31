"""The optional outputs of the universal mapping network: a requested contrast, the scanner's
errors and what differs from healthy tissue. Every head returns a log variance with its value."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, cast

import torch
from torch import nn

from spectramr.core.map_units import FIELD_UNITS
from spectramr.core.scan_faults import FAULT_NAMES

__all__ = ["ERROR_OUTPUTS", "ErrorHead", "HealthyHead", "SynthesisHead"]


class ErrorOutput(NamedTuple):
    """``truth``: its batch key. ``channels`` values, a map if ``spatial``; the network works in
    ``(value - offset) / scale``."""

    truth: str
    channels: int
    spatial: bool
    offset: float
    scale: float


#: B0 offset (Hz), relative transmit field, gradient delay along x, y, z (us), the drawn size of
#: the movement (translation mm, rotation deg), and the strength of every fault (``scan_faults``, encoded).
ERROR_OUTPUTS = {
    "b0_hz": ErrorOutput("error_b0_hz", 1, True, *FIELD_UNITS["b0_hz"]),
    "b1": ErrorOutput("error_b1", 1, True, *FIELD_UNITS["b1"]),
    "delay_us": ErrorOutput("error_delay_us", 3, False, 0.0, 3.0),
    "motion": ErrorOutput("error_motion", 2, False, 0.0, 3.0),
    "faults": ErrorOutput("error_faults", len(FAULT_NAMES), False, 0.0, 1.0),
}
#: Brings TR, TE, TI (ms) and b (s/mm^2) of a request to order 1.
_REQUEST_SCALE = (4000.0, 100.0, 2500.0, 1000.0)


def _zeroed(layer: nn.Conv2d | nn.Linear) -> nn.Module:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(cast(torch.Tensor, layer.bias))
    return layer


class SynthesisHead(nn.Module):
    """A requested contrast: the signal formula of the maps plus a learned residual, which starts
    at 0."""

    def __init__(self, features: int, width: int = 16) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(features + 5, width, 3, padding=1), nn.ReLU())
        self.out = _zeroed(nn.Conv2d(width, 2, 1))

    def forward(
        self, features: torch.Tensor, signal: torch.Tensor, params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``signal`` ``[B, M, H, W]``; ``params`` ``[B, M, 4]``. Returns both ``[B, M, H, W]``."""
        b, m, h, w = signal.shape
        code = params / params.new_tensor(_REQUEST_SCALE)
        inputs = torch.cat(
            [
                features[:, None].expand(-1, m, -1, -1, -1),
                signal[:, :, None],
                code[:, :, :, None, None].expand(-1, -1, -1, h, w),
            ],
            dim=2,
        )
        residual, log_var = self.out(self.body(inputs.flatten(0, 1))).unflatten(0, (b, m)).unbind(2)
        return signal + residual, log_var


class ErrorHead(nn.Module):
    """The named entries of :data:`ERROR_OUTPUTS`, each with ``<name>_log_var``; all start at the
    offset with unit variance."""

    def __init__(self, features: int, outputs: Sequence[str]) -> None:
        super().__init__()
        if unknown := [n for n in outputs if n not in ERROR_OUTPUTS]:
            raise ValueError(f"error_outputs {unknown} are unknown; known {sorted(ERROR_OUTPUTS)}")
        self.names = tuple(outputs)
        self.heads = nn.ModuleDict()
        for name in self.names:
            spec = ERROR_OUTPUTS[name]
            if spec.spatial:
                head = nn.Conv2d(features, 2 * spec.channels, 1)
            else:
                head = nn.Linear(features, 2 * spec.channels)
            self.heads[name] = _zeroed(head)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled, out = features.mean((-2, -1)), {}
        for name in self.names:
            spec = ERROR_OUTPUTS[name]
            value, log_var = self.heads[name](features if spec.spatial else pooled).chunk(2, dim=1)
            out[name] = spec.offset + spec.scale * value
            out[f"{name}_log_var"] = log_var
        return out


class HealthyHead(nn.Module):
    """A narrow autoencoder of one contrast image, trained on lesion-free items only.

    ``anomaly`` is ``|image - mean| / std`` averaged over the acquired contrasts: how many
    predicted standard deviations a voxel is from what this model draws for healthy tissue. It is
    not a probability of disease, names none, and rises with noise and anything else it never saw.
    """

    def __init__(self, width: int = 16, code: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, width, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(2 * width, code, 4, 2, 1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(code, 2 * width, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(width, 2, 4, 2, 1),
        )

    def forward(
        self, images: torch.Tensor, present: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        """``images`` ``[B, N_c, H, W]``, detached here: the score does not shape the images."""
        images = images.detach()
        if images.shape[-1] % 8 or images.shape[-2] % 8:
            raise ValueError(f"healthy needs a matrix divisible by 8, got {tuple(images.shape)}")
        flat = images.flatten(0, 1)[:, None]
        out = self.decoder(self.encoder(flat)).unflatten(0, images.shape[:2])
        mean, log_var = out[:, :, 0], out[:, :, 1].clamp(-10.0, 10.0)
        keep = images.new_ones(images.shape[:2]) if present is None else present
        score = (images - mean.detach()).abs() * (-0.5 * log_var.detach()).exp()
        anomaly = (score * keep[:, :, None, None]).sum(1, keepdim=True)
        return {
            "healthy_mean": mean,
            "healthy_log_var": log_var,
            "anomaly": anomaly / keep.sum(1).clamp_min(1.0)[:, None, None, None],
        }
