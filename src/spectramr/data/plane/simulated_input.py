"""A new SIMULATED low-field scan in place of the input of some measured training pairs.

The target stays measured. The input becomes the target with the voxels, blur and noise of a
low-field protocol (``infrastructure/physics/low_field/inplane.py``) and the brightness scale of the
slice's own measured input, tissue by tissue in order. Runs on the batch, on its device.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch

from spectramr.config.schemas.data.simulated_input import SimulatedInputSchema
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.index.paired_partition import base_contrast
from spectramr.infrastructure.physics.low_field.brightness import brightness_as, inside_head
from spectramr.infrastructure.physics.low_field.inplane import scanner_grid, show_on_scanner
from spectramr.infrastructure.physics.low_field.noise import white_noise
from spectramr.infrastructure.physics.low_field.protocols import (
    LowFieldContrast,
    low_field_protocol,
)

__all__ = ["SimulatedInput"]


@dataclass(frozen=True)
class SimulatedInput:
    """``data.mixed.simulated_input`` for slices ``[B, 1, y, x]`` of ``pixel_mm`` (row, column)."""

    config: SimulatedInputSchema
    pixel_mm: tuple[float, float]
    plan: SeedPlan
    #: ``file_id`` -> the blur and noise of its contrast; a batch does not say its contrast.
    fits: Mapping[str, LowFieldContrast]
    rank: int = 0

    @classmethod
    def of(
        cls, config: SimulatedInputSchema, pixel_mm: tuple[float, float], plan: SeedPlan,
        records: Iterable[Mapping[str, Any]],
    ) -> SimulatedInput:  # fmt: skip
        """The step for the training ``records``; raises on a contrast without a fit."""
        protocol = low_field_protocol(config.protocol)
        known = {base_contrast(c): protocol.contrast(f) for c, f in config.contrast_fit.items()}
        fits: dict[str, LowFieldContrast] = {}
        for record in records:
            contrast, file_id = base_contrast(record["contrast"]), record["file_id"]
            if contrast not in known:
                raise ValueError(
                    f"simulated_input.contrast_fit has {sorted(known)}, and {file_id} is {contrast}"
                )
            if fits.setdefault(file_id, known[contrast]) != known[contrast]:
                raise ValueError(f"simulated_input: two contrasts are called {file_id!r}")
        return cls(config, pixel_mm, plan, fits)

    def record(self) -> dict[str, Any]:
        """The step for provenance, and what of the scanner it leaves out."""
        return {
            "status": "SIMULATED",
            **self.config.model_dump(mode="json"),
            "field_t": low_field_protocol(self.config.protocol).field_t,
            "pixel_mm": list(self.pixel_mm),
            "brightness": "distribution of the slice's own measured input inside the head",
            "not_modelled": ["a changed order of tissues in brightness", "scalp", "distortion"],
        }

    def __call__(self, batch: Mapping[str, Any], number: int) -> dict[str, Any]:
        """``batch``, the run's real training batch ``number``, with some inputs simulated."""
        measured, target = batch["input"], batch["target"]
        if measured.shape != target.shape or measured.shape[1] != 1:
            raise ValueError(
                f"simulated_input: input {tuple(measured.shape)} and target {tuple(target.shape)} "
                "must be one channel on one grid"
            )
        size = measured.shape[0]
        rng = self.plan.numpy_generator(SeedStream.SIMULATED_INPUT, self.rank, number)
        pick, noise, blur = rng.random((3, size)).tolist()
        seeds = rng.integers(2**63, size=size).tolist()
        chosen = [p < self.config.share for p in pick]
        images = measured.clone()
        for i in (i for i, yes in enumerate(chosen) if yes):
            fit = self.fits[batch["file_id"][i]]
            fit = replace(fit, blur_mm=fit.blur_mm * _between(self.config.blur_scale, blur[i]))
            scale = _between(self.config.noise_scale, noise[i])
            images[i, 0] = self._scan(target[i, 0], measured[i, 0], fit, scale, seeds[i])
        return {**batch, "input": images, "input_is_simulated": chosen}

    def _scan(
        self,
        target: torch.Tensor,
        measured: torch.Tensor,
        fit: LowFieldContrast,
        noise_scale: float,
        seed: int,
    ) -> torch.Tensor:
        protocol, high = low_field_protocol(self.config.protocol), target.float()
        grid = scanner_grid(protocol, high.shape, self.pixel_mm)
        white = white_noise((1, *grid), seed, high.device)[None]

        def shown(image: torch.Tensor, scale: float) -> torch.Tensor:
            out = show_on_scanner(
                image[None, None], protocol, fit, self.pixel_mm, white, noise_scale=scale
            )
            return out[0, 0]

        # The curve compares images of one resolution: at the target's it would mix in the edges.
        coarse = shown(high, 0.0)
        # The measured scan is 0 outside its field of view.
        inside = inside_head(coarse, self.pixel_mm[0]) * (measured > 0)
        bright = brightness_as(high, coarse, measured.float(), inside)
        return shown(bright, noise_scale).to(measured.dtype)


def _between(bounds: tuple[float, float], u: float) -> float:
    return bounds[0] + (bounds[1] - bounds[0]) * u
