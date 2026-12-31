"""Small sessions for the tests of session files."""

from __future__ import annotations

from typing import Any

import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.data.session_file import ContrastScan, SessionRecord
from spectramr.infrastructure.physics.fft_ops import fft2c

ARM = "experiments/inprogress/scanner_twin/scanner_twin_universal_minimal.yaml"
#: The arm's contrasts, in its order.
NAMES = ("t1w", "pdw", "t2w", "dwi_b1000")
SIDE, COILS, SLICES = 32, 2, 2
STATED = {
    "family": "spin_echo", "TR_ms": 500.0, "TE_ms": 15.0, "FA_deg": 90.0, "b_s_per_mm2": 0.0,
    "voxel_mm": [7.0, 7.0, 5.0], "field_t": 3.0, "echo_train": 1.0,
}  # fmt: skip


def tiny_raw(**twin: Any) -> dict[str, Any]:
    """The minimal universal arm at 32 x 32 with two coils and a network of a few weights."""
    with open(ARM) as f:
        raw = yaml.safe_load(f)
    del raw["config_version"]  # read by from_yaml, not a setting
    raw["data"]["scanner_twin"].update(
        {"matrix": SIDE, "n_coils": COILS, "train_patients": 5, "epoch_items": 4, **twin}
    )
    raw["model"]["model_kwargs"].update(
        image_size=[SIDE, SIDE],
        num_coils=COILS,
        num_cascades=1,
        features=8,
        base_channels=8,
        depth=1,
    )
    return raw


def tiny_arm(mixed: dict[str, Any] | None = None, **twin: Any) -> TrainingSettings:
    raw = tiny_raw(**twin)
    if mixed is not None:
        raw["data"]["mixed"] = mixed
    return TrainingSettings.model_validate(raw)


def scan(gain: float = 100.0, axis: int = -1, **more: Any) -> ContrastScan:
    """A disc seen by two coils, every second line measured beside a centre of eighteen."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, SIDE)] * 2, indexing="ij")
    image = gain * ((y**2 + x**2) < 0.6).float() * maps()
    lines = torch.zeros(SIDE)
    lines[::2], lines[7:25] = 1, 1
    mask = lines.expand(SIDE, SIDE) if axis == -1 else lines[:, None].expand(SIDE, SIDE)
    mask = mask.expand(SLICES, -1, -1)
    return ContrastScan(
        {**STATED, **more},
        kspace=fft2c(image).expand(SLICES, -1, -1, -1) * mask[:, None],
        mask=mask,
    )


def maps() -> torch.Tensor:
    x = torch.linspace(-1, 1, SIDE).expand(SIDE, SIDE)
    value = torch.stack([torch.complex(1 + 0.5 * x, 0 * x), torch.complex(1 - 0.5 * x, 0 * x)])
    return value / value.abs().square().sum(0, keepdim=True).sqrt()


def record(names: tuple[str, ...] = NAMES, subject: str = "p1", **more: Any) -> SessionRecord:
    given: dict[str, Any] = {
        "subject_id": subject,
        "origin": "measured",
        "contrasts": {n: scan() for n in names},
        "coil_maps": maps().expand(SLICES, -1, -1, -1),
        **more,
    }
    return SessionRecord(**given)
