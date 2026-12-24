"""A tiny synthetic Stage A batch, artifact and seam, shared by the residual seam tests.

Two coils on a 32x32 grid, columns measured every fourth line plus a centre band, white noise
of known sigma on both held-out repetitions, and a mean (the object's mean on the
unmeasured bins, an independent error away from the object), so the mean is calibrated, the
draw at kappa = 1 matches the error and the noise factor is exact.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from spectramr.config.schemas.validation import ValidationSamplingConfigSchema
from spectramr.infrastructure.calibration.residual_calibration import (
    CalibrationKey,
    ResidualCalibration,
    calibration_path,
    save_residual_calibration,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualEnsembleSeam,
    calibration_key_for,
)

SIZE, COILS, BATCH, SIGMA, SEED, ACCEL = 32, 2, 2, 0.05, 7, 8.0
CONTRASTS = ["T1", "T2"]


def interleaved(k: torch.Tensor) -> torch.Tensor:
    """Complex ``[B,C,H,W]`` -> ``[B,2C,H,W]`` as ``(re0, im0, re1, im1, ...)``."""
    b, c, h, w = k.shape
    return torch.view_as_real(k).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w)


def sampling(
    mode: str = "calibrated_gaussian", n: int = 4, **residual
) -> ValidationSamplingConfigSchema:
    block = {"mode": mode, **residual}
    return ValidationSamplingConfigSchema(
        enable_multistep_cold=True, ensemble_samples=n if mode != "none" else 1, residual=block
    )


def config(**residual) -> SimpleNamespace:
    return SimpleNamespace(
        validation=SimpleNamespace(sampling=sampling(**residual)),
        data=SimpleNamespace(
            pairing=SimpleNamespace(contrasts=list(CONTRASTS)),
            coils=SimpleNamespace(whitening=SimpleNamespace(enabled=False)),
            source=SimpleNamespace(validation_index_path="calibration.json"),
        ),
    )


def batch(seed: int = 0) -> dict[str, torch.Tensor]:
    """Complex k-space tensors of one synthetic batch, plus the mask and the maps."""
    g = torch.Generator().manual_seed(seed)

    def cn(*shape: int) -> torch.Tensor:
        return (
            torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
            / 2**0.5
        )

    ramp = torch.linspace(-1.0, 1.0, SIZE)
    phase = torch.exp(1j * torch.pi * ramp)[None, :].expand(SIZE, SIZE)
    maps = (
        torch.stack([torch.ones(SIZE, SIZE, dtype=torch.complex64), phase.to(torch.complex64)])
        / 2**0.5
    )
    maps = maps[None].expand(BATCH, -1, -1, -1).contiguous()
    # The object is the mean plus a coil-consistent error of object std SIGMA (kappa = 1).
    mean = fft2c(maps * cn(BATCH, 1, SIZE, SIZE))
    obj = mean + fft2c(maps * ifft2c(SIGMA * cn(BATCH, 1, SIZE, SIZE)))
    mask = torch.zeros(BATCH, 1, SIZE, SIZE)
    mask[..., ::4] = 1.0
    mask[..., SIZE // 2 - 2 : SIZE // 2 + 2] = 1.0
    full = obj + SIGMA * cn(BATCH, COILS, SIZE, SIZE)
    return {
        "obj": obj,
        "full": full,
        "mask": mask,
        "maps": maps,
        "heldout_a": obj + SIGMA * cn(BATCH, COILS, SIZE, SIZE),
        "heldout_b": obj + SIGMA * cn(BATCH, COILS, SIZE, SIZE),
        "mu": mask * full + (1 - mask) * mean,
        "sigma": torch.full((BATCH,), SIGMA),
    }


def artifact(
    tmp: Path,
    cfg: SimpleNamespace,
    *,
    kappa: float = 1.0,
    name: str = "best.pt",
    accelerations: tuple[float, ...] = (ACCEL,),
) -> tuple[Path, CalibrationKey]:
    """A checkpoint file and its calibration artifact (every open cell at ``kappa``)."""
    checkpoint = tmp / "checkpoints" / name
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"synthetic checkpoint")
    key = calibration_key_for(
        cfg,
        checkpoint,
        horizon=8,
        mask_family="equispaced",
        num_coils=COILS,
        matrix_size=(SIZE, SIZE),
        accelerations=list(accelerations),
    )
    cells = key.cell_keys()
    calibration = ResidualCalibration(
        key=key,
        kappa=dict.fromkeys(cells, kappa),
        kappa_joint=dict.fromkeys(cells, 1.0),  # a diagnostic: the provider must not read it
        closed_reason={},
        mu_slope={},
        sigma_check={},
        slices=dict.fromkeys(cells, 64),
        fit_cond={},
        fit_residual={},
        kappa_se=dict.fromkeys(cells, 0.01),
        kappa_se_joint=dict.fromkeys(cells, 0.01),
        max_rel_se=0.1,
        jackknife_groups=8,
        grouping_unit="subject",
        min_cell_slices=20,
        calibration_index_path="calibration.json",
    )
    save_residual_calibration(calibration, calibration_path(checkpoint))
    return checkpoint, key


def seam(
    tmp: Path, *, accelerations: tuple[float, ...] = (ACCEL,), **residual
) -> ResidualEnsembleSeam:
    cfg = config(**residual)
    checkpoint, key = artifact(tmp, cfg, accelerations=accelerations)
    return ResidualEnsembleSeam(cfg, checkpoint, key)


def draw(
    the_seam: ResidualEnsembleSeam,
    data: dict,
    *,
    n: int = 4,
    layout=interleaved,
    batch_index: int = 0,
    accel: float = ACCEL,
    rank: int = 0,
    world_size: int = 1,
):
    return the_seam.draw(
        layout(data["mu"]),
        measurement=layout(data["full"] * data["mask"]),
        mask=data["mask"],
        full_kspace=layout(data["full"]),
        smaps=data["maps"],
        noise_sigma=data["sigma"],
        noise_source="whitened",
        line_dim=-1,
        contrast=list(CONTRASTS),
        accel=accel,
        seed=SEED,
        n_members=n,
        batch_index=batch_index,
        rank=rank,
        world_size=world_size,
    )
