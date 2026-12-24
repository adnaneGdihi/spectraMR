"""A synthetic bloch_signal scene: 4 coils, a disc phantom, a perturbed 'network' prediction."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, sense_forward
from spectramr.infrastructure.physics.multi_physics_bloch import MultiPhysicsBlochLayer

H = W = 64
COILS = 4
#: contrast ids: T1 = 0 (excluded), T2 = 1.
T2W = {"TE": 128.0, "TR": 5500.0, "TI": -1.0, "contrast_type": 0}


class StubGenerator(torch.nn.Module):
    """The attributes bloch_parameter_bottleneck exposes, with a fixed set of maps."""

    TISSUE_PARAM_KEYS = ("rho", "t1", "t2")

    def __init__(self, maps: dict[str, torch.Tensor], acquisition: dict[str, torch.Tensor]):
        super().__init__()
        self.bloch = MultiPhysicsBlochLayer(learnable_flip_angle=False)
        self._maps, self._acq = maps, acquisition
        self.last_tissue_params = None
        self.last_acquisition_params = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_tissue_params = {k: v.clone() for k, v in self._maps.items()}
        self.last_acquisition_params = dict(self._acq)
        return self.bloch(tissue_params=self.last_tissue_params, metadata=self._acq)


def _acq(rows: int) -> dict[str, torch.Tensor]:
    return {
        "TE": torch.full((rows,), T2W["TE"]),
        "TR": torch.full((rows,), T2W["TR"]),
        "TI": torch.full((rows,), T2W["TI"]),
        "contrast_type": torch.full((rows,), T2W["contrast_type"], dtype=torch.long),
    }


def scene(
    rows: int = 2,
    seed: int = 0,
    perturb: float = 0.3,
    undersample: int = 2,
    acs: int = 6,
    noise: float = 0.0,
    phase_rate: float = 0.4,
):
    """``(generator, batch_data, truth_maps)``: y from the true maps, the generator holds perturbed ones."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    disc = ((xx / 0.8) ** 2 + (yy / 0.8) ** 2 < 1).float()
    truth = {
        "rho": (0.2 + 0.7 * disc * (1 - 0.3 * xx.abs())).expand(rows, 1, H, W).clone(),
        "t1": (600.0 + 400.0 * disc).expand(rows, 1, H, W).clone(),
        "t2": (60.0 + 60.0 * disc * (1 + 0.4 * yy)).expand(rows, 1, H, W).clone(),
    }
    bloch = MultiPhysicsBlochLayer(learnable_flip_angle=False)
    acq = _acq(rows)
    image = bloch(tissue_params=truth, metadata=acq)
    maps = torch.stack(
        [
            torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 2.0)
            * torch.exp(1j * (cx * xx + cy * yy))
            for cx, cy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        ]
    )[None].expand(rows, COILS, H, W)
    mask = torch.zeros(rows, 1, H, W)
    mask[..., ::undersample] = 1.0
    mask[..., W // 2 - acs // 2 : W // 2 + acs - acs // 2] = 1.0
    phase = torch.exp(1j * phase_rate * xx)
    gain = 3.0 * torch.exp(torch.tensor(0.7j))  # receiver gain and global phase the data hide
    y = gain * sense_forward(image * phase, maps, mask)
    y = y + noise * y.abs().max() * mask * torch.randn(y.shape, generator=g, dtype=y.dtype)
    batch = {
        "measured_kspace": y,
        "mask": mask,
        "sensitivity_complex": maps.clone(),
        "measurement_grid": torch.tensor([[H, W]] * rows),
        "contrast_id": torch.full((rows,), 1, dtype=torch.long),
    }
    perturbed = {
        "rho": truth["rho"] * 1.25,
        "t1": truth["t1"],
        "t2": truth["t2"] * torch.exp(perturb * torch.randn(rows, 1, H, W, generator=g)),
    }
    return StubGenerator(perturbed, acq), batch, truth, fft2c
