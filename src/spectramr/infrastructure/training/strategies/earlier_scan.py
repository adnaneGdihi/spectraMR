"""Training pairs and network input for a reconstruction that also reads an earlier scan.

Two repetitions of a slice stand in for two visits. The new scan gets a known local change on its
measured lines; the earlier scan does not have it and is turned and shifted a little. A network that
copies the earlier scan therefore misses the held-out lines of the new one.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from spectramr.core.fp32_precision import autocast_off
from spectramr.core.metrics.change_probe import ChangeProbeSpec, build_probe
from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.physics.degradations.volume.motion_rigid import rigid_volume_kspace
from spectramr.infrastructure.physics.fft_ops import ifftnc
from spectramr.infrastructure.training.strategies.mixins.validation_context import earlier_visit
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of

__all__ = ["EarlierScanMixin", "earlier_scan_defect", "training_pair"]


def earlier_scan_defect(cls: type, options: Any) -> str | None:
    """Why the network ``cls`` and ``training.ssdu.earlier_scan`` do not fit; None when they do."""
    takes = getattr(cls, "takes_earlier_scan", False) is True
    if takes == (options is not None):
        return None
    return (
        f"{cls.__name__} {'needs' if takes else 'does not read'} an earlier scan, and "
        f"training.ssdu.earlier_scan is {'set' if options is not None else 'not set'}"
    )


def _rand(generator: torch.Generator, like: torch.Tensor, *shape: int) -> torch.Tensor:
    """Draws in ``[0, 1)`` on the CPU stream the checkpoint carries, moved to ``like``."""
    return torch.rand(shape, generator=generator).to(like.device, non_blocking=True)


def _signed(generator: torch.Generator, like: torch.Tensor, *shape: int) -> torch.Tensor:
    return 2 * _rand(generator, like, *shape) - 1


def _moved(image: torch.Tensor, options: Any, generator: torch.Generator) -> torch.Tensor:
    """The interleaved ``image`` under one random in-plane pose per slice."""
    if not options.max_shift_px and not options.max_rotation_deg:
        return image
    x = as_complex_coils(image, name="earlier scan")[:, :, None]
    rows, height = x.shape[0], x.shape[-2]
    draws = _signed(generator, x, rows, 3)
    angles = draws.new_zeros(rows, 1, 3)
    angles[:, 0, 0] = draws[:, 0] * math.radians(options.max_rotation_deg)
    shifts = draws.new_zeros(rows, 3, 1, height)
    shifts[:, 1:] = draws[:, 1:, None, None] * options.max_shift_px
    shot = torch.zeros((1, height), dtype=torch.long)
    k = rigid_volume_kspace(x, shot, angles, shifts, (1.0, 1.0, 1.0))
    return as_interleaved(ifftnc(k, dims=(-3, -2, -1))[:, :, 0]).to(image.dtype)


def training_pair(
    options: Any,
    new: torch.Tensor,
    acquired: torch.Tensor,
    earlier: torch.Tensor,
    maps: torch.Tensor | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(new scan with a change, earlier image)`` from two repetitions in coil k-space.

    ``new`` holds the ``acquired`` lines, ``earlier`` all of them.
    """
    # Under autocast the change and the resampled image would be rounded to half precision.
    with torch.no_grad(), autocast_off(new):
        earlier = as_complex_coils(earlier, name="earlier scan")
        low, high = options.blob_sigma_px
        sigma = low + (high - low) * float(torch.rand((), generator=generator))
        spec = ChangeProbeSpec(blob_sigma_px=sigma, spacing_px=math.ceil(6 * sigma))
        shift = _signed(generator, new, 2) * spec.spacing_px / 2
        probe = build_probe(earlier, spec, shift=shift)
        size = _signed(generator, new, *probe.active.shape) * options.max_relative_change
        present = _rand(generator, new, *probe.active.shape) < options.change_probability
        new = new + probe.change(size * present) * acquired

        image = _moved(image_of(earlier, maps, None), options, generator)
        kept = _rand(generator, new, image.shape[0], 1, 1, 1) >= options.drop_probability
        return new, image * kept * options.use


class EarlierScanMixin:
    """Hands an SSDU strategy's network the earlier image; inert without ``earlier_scan``."""

    earlier_scan: Any = None

    def _accept_earlier_scan(self, options: Any) -> None:
        self.earlier_scan = options
        generator = getattr(getattr(self, "env", None), "generator", None)
        if generator is None:
            return
        if defect := earlier_scan_defect(type(unwrap_model(generator)), options):
            raise ValueError(defect)

    def _training_context(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, Any]:
        """The batch context, holding the training pair when the arm reads an earlier scan.

        ``target_batch`` is then the earlier scan, or the mean of two, fully sampled.
        """
        context = self._prepare_batch_context(  # ty: ignore[missing-attribute]
            input_batch, target_batch, **kwargs
        )
        if self.earlier_scan is not None:
            y, acquired, maps = self._measurement(context)  # ty: ignore[missing-attribute]
            rng = self._rng  # ty: ignore[missing-attribute]
            new, image = training_pair(self.earlier_scan, y, acquired, target_batch, maps, rng)
            context.update(measured_kspace=new, earlier_image=image)
        return context

    def _prepare_generator_inputs(
        self, batch_context: dict[str, Any], input_batch: torch.Tensor, *, validation: bool = False
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        lr_image, forward_kwargs = super()._prepare_generator_inputs(  # ty: ignore[missing-attribute]
            batch_context, input_batch, validation=validation
        )
        if self.earlier_scan is not None:
            forward_kwargs["earlier_image"] = batch_context["earlier_image"]
        return lr_image, forward_kwargs

    def validation_batch_context(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_data: Any
    ) -> dict[str, Any] | None:
        context = super().validation_batch_context(  # ty: ignore[missing-attribute]
            input_batch, target_batch, batch_data
        )
        if self.earlier_scan is not None and context is not None:
            maps = self._measurement(context)[2]  # ty: ignore[missing-attribute]
            earlier = earlier_visit(batch_data, input_batch, self.earlier_scan.scans)
            image = image_of(as_complex_coils(earlier, name="earlier scan"), maps, None)
            context["earlier_image"] = image * self.earlier_scan.use
        return context
