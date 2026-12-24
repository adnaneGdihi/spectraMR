"""Synthetic-forward-probe hooks of the k-space cold-diffusion generator."""

import logging
import math
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.infrastructure.physics.coil_basis import (
    raw_unit_noise_sigma,
    supplies_noise_sigma,
    unit_coil_rss,
)
from spectramr.models.diffusion.reverse_training import operators_in_training
from spectramr.models.generators.bridge_seats import (
    needs_noise_sigma,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _NOISE_LEVEL_DC_LAYERS,
)

logger = logging.getLogger(__name__)


def synthetic_forward_probe_kwargs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """The forward kwargs the Tier-2 probe must supply for THIS instance.

    ``forward`` takes ``kspace_measured`` and ``mask`` through ``**kwargs``,
    which ``inspect.signature`` cannot enumerate — so
    :func:`~spectramr.infrastructure.validation.forward_probe.synthetic_forward_probe`,
    which builds its call from the signature, called ``model(x)`` and tripped
    :meth:`_assert_measurement_reaches_declared_mechanisms`. Every arm
    declaring data consistency or an output magnitude bound therefore
    false-failed the audit's ``--probe`` gate: the model was healthy and the
    caller was incomplete. Declaring the contract here is the fix that keeps
    the guard — suppressing it for probes would have made the probe validate
    an identity path with DC and the output bound never exercised, which is
    the facade the guard exists to prevent (pitfall #16).

    Instance-scoped on purpose. ``dc_layer`` and ``_output_kspace_clip_ratio``
    are built from ``model_kwargs``, so whether these kwargs are REQUIRED is
    a property of the constructed arm, not of the class — which is why this
    is a method and not a ``ClassVar`` beside
    :attr:`synthetic_forward_probe_skip`.

    The values are deliberately synthetic-but-load-bearing:

    * ``kspace_measured`` — a detached copy of the probe's own input, which
      is what the training strategy passes (``_build_generator_kwargs`` sets
      it to ``input_batch``). Detached so the probe's backward pass measures
      gradient flow through the network, not through the measurement.
    * ``mask`` — a deterministic Cartesian undersampling mask (ACS band plus
      every ``_PROBE_MASK_STRIDE``-th phase-encode line), NOT all-ones. An
      all-ones mask would make hard DC overwrite the whole prediction with
      the measurement, so the probe would grade a copy of its own input.
      Deterministic (no RNG) so the probe's determinism re-runs stay
      bit-comparable.

    Returns:
        Kwargs to merge into the probe's forward call: the mask whenever the
        backbone carries geometry planes, the contrast index when the arm
        built a contrast embedding, plus the measurement when the arm
        declares a measurement-gated mechanism.
    """
    # A reference arm needs its source contrast on every call; the mirrored
    # input is deterministic and differs from x, so the concat is exercised.
    reference: dict[str, torch.Tensor] = {}
    if self.reference_channels:
        mirrored = x.detach().flip(-1)
        repeats = -(-self.reference_channels // int(x.shape[1]))
        reference["reference"] = mirrored.repeat(1, repeats, 1, 1)[
            :, : self.reference_channels
        ].contiguous()
    # forward raises without a contrast index once the embedding exists; row 0 is always valid.
    if hasattr(self, "contrast_embedding"):
        reference["contrast_idx"] = torch.zeros(int(x.shape[0]), dtype=torch.long, device=x.device)

    # [B, 1, H, W] — broadcasts over the channel axis, so the DC block's
    # `mask.shape[1] > 1` re-slicing is correctly a no-op.
    h, w = int(x.shape[-2]), int(x.shape[-1])
    mask = torch.zeros((int(x.shape[0]), 1, h, w), dtype=torch.float32, device=x.device)
    mask[..., :: self._PROBE_MASK_STRIDE] = 1.0
    acs = max(1, w // 16)
    centre = w // 2
    mask[..., max(0, centre - acs // 2) : centre + acs // 2 + 1] = 1.0
    if getattr(self, "_backbone_reads_measurement", False):
        mask = mask.maximum(self._anchor_core((h, w), x.device).to(mask.dtype))
    # Off-grid: degrade through the process, which publishes the samples nufft_sample reads.
    offgrid_measured = None
    if getattr(self, "_process_off_grid", False):
        rung = torch.full(
            (int(x.shape[0]),), int(self.num_timesteps) // 2, dtype=torch.long, device=x.device
        )
        with torch.no_grad():
            offgrid_measured, coverage = self.kspace_process.q_sample(x.detach(), rung)
        mask = coverage.to(dtype=torch.float32, device=x.device)
    # The geometry planes are built from the mask, so every v2 forward needs one.
    geometry = {"mask": mask} if self.kspace_geometry_channels else {}
    # Distinct smooth unit-RSS maps: all-ones maps would make the SENSE combine a plain coil sum.
    coil_maps: dict[str, torch.Tensor] = {}
    if getattr(self, "_backbone_reads_coil_maps", False):
        coils = int(x.shape[1]) if x.is_complex() else int(x.shape[1]) // 2
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=x.device),
            torch.linspace(-1.0, 1.0, w, device=x.device),
            indexing="ij",
        )
        theta = torch.arange(coils, device=x.device, dtype=torch.float32) * (2 * math.pi / coils)
        cy, cx = theta.sin()[:, None, None], theta.cos()[:, None, None]
        maps = torch.polar(
            torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2)), math.pi * (cx * xx + cy * yy)
        )
        coil_maps["smaps"] = unit_coil_rss(maps).expand(int(x.shape[0]), -1, -1, -1).contiguous()
    # The noise-unit seat raises without sigma; the source's level at unit scale.
    units = (
        {}
        if not needs_noise_sigma(getattr(self, "seat_plan", ()))
        else {
            "measurement_noise_sigma": x.new_full(
                (int(x.shape[0]),),
                raw_unit_noise_sigma(self.dc_noise_sigma_source),
                dtype=torch.float32,
            )
        }
    )

    # A cohort arm trains through the sampler's per-call operators, which read both.
    per_call = bool(operators_in_training(self))
    if (
        self.dc_layer is None
        and self._output_kspace_clip_ratio is None
        and self._dc_passthrough_size is None
        and not per_call
    ):
        return {**reference, **geometry, **units, **coil_maps}

    probe_kwargs: dict[str, torch.Tensor] = {
        "kspace_measured": x.detach().clone() if offgrid_measured is None else offgrid_measured,
        **reference,
        **geometry,
        **units,
        **coil_maps,
    }
    if self.dc_layer is not None or self._dc_passthrough_size is not None or per_call:
        probe_kwargs["mask"] = mask
    if supplies_noise_sigma(self.dc_noise_sigma_source) and isinstance(
        self.dc_layer, _NOISE_LEVEL_DC_LAYERS
    ):
        # The source's level at unit scale: forward raises without one under it.
        probe_kwargs["measurement_noise_sigma"] = x.new_full(
            (int(x.shape[0]),),
            raw_unit_noise_sigma(self.dc_noise_sigma_source),
            dtype=torch.float32,
        )

    return probe_kwargs


def _anchor_core(self, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    """``[1, 1, H, W]`` lines every mask of the process keeps: the one anchor box.

    Read from the accelerator (``guaranteed_core_plane``), so it is the same box in
    training, validation, ``sample()`` and predict, whatever the rung, the dynamic draw
    or the deployment mask's own centre width.
    """
    key = (int(shape[0]), int(shape[1]), str(device))
    core = self._anchor_cores.get(key)
    if core is None:
        core = self.kspace_process.guaranteed_core_plane(key[:2], device)
        self._anchor_cores[key] = core
    return core


def _anchor_kspace(self, kwargs: dict) -> torch.Tensor:
    """The measured core the coil-map anchor reads: one tensor per measurement.

    Inside ``sample()`` it is the stash built from the measurement. A bare forward
    (training, single-step validation) restricts ``kspace_measured`` to the core, which
    every mask the process draws keeps; that is checked on every call without a host read.
    """
    stashed = getattr(self, "_current_anchor", None)
    if stashed is not None:
        return stashed
    measured, mask = kwargs.get("kspace_measured"), kwargs.get("mask")
    if measured is None or mask is None:
        raise ValueError(
            f"backbone_type={self.backbone_type!r} anchors the coil maps on the measured ACS: "
            "forward needs kspace_measured= and mask=, or the reverse loop of sample()."
        )
    from spectramr.models.generators.e2e_varnet_backbone import support_plane

    core = self._anchor_core(tuple(measured.shape[-2:]), measured.device)
    unmeasured = (core > 0) & (support_plane(mask.to(measured.device)) < 0.5)
    message = "the guaranteed ACS core is not measured at this rung."
    try:
        torch._assert_async(~unmeasured.any(), message)
    except RuntimeError as exc:  # raised here on CPU; an accelerator asserts on device
        raise ValueError(message) from exc
    return measured * core.to(measured.real.dtype)


def _dc_noise_kwargs(self, sigma: torch.Tensor | None, batch: int) -> dict[str, torch.Tensor]:
    """``{"noise_sigma": sigma}`` for a noise-level layer under a sigma-supplying source.

    Empty for the default ``estimate`` source and for layers that read no noise
    level. Under ``committed`` or ``whitened`` a missing or misshapen ``sigma`` raises:
    the layer would otherwise fall back to the rim estimate the knob exists to replace.
    """
    if not supplies_noise_sigma(self.dc_noise_sigma_source) or not isinstance(
        self.dc_layer, _NOISE_LEVEL_DC_LAYERS
    ):
        return {}
    if sigma is None:
        raise ValueError(
            f"physics.data_consistency.noise_sigma_source is {self.dc_noise_sigma_source!r}, "
            "but this DC call received no measurement_noise_sigma. The diffusion strategy "
            "derives it from the batch's kspace_scale (coil_basis.measurement_noise_sigma)."
        )
    sigma = sigma.reshape(-1)
    if sigma.shape[0] != batch:
        raise ValueError(
            f"measurement_noise_sigma has {sigma.shape[0]} entries for a DC batch of {batch}."
        )
    return {"noise_sigma": sigma}


def _sample_anchor(self, measurement: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The measurement on the guaranteed core, fixed for one reverse loop."""
    from spectramr.models.generators.e2e_varnet_backbone import support_plane

    core = self._anchor_core(tuple(measurement.shape[-2:]), measurement.device)
    missing = ((core > 0) & (support_plane(mask.to(measurement.device)) < 0.5)).flatten(1).any(1)
    if bool(missing.any()):  # once per sample() call
        raise ValueError(
            f"backbone_type={self.backbone_type!r} anchors the coil maps on the process's "
            "guaranteed ACS core, and the observation mask of samples "
            f"{missing.nonzero().flatten().tolist()} does not measure all of it."
        )
    return measurement * core.to(measurement.real.dtype)


def _network_units_sigma(self, kwargs: Mapping[str, Any]) -> torch.Tensor:
    """The ``[B]`` sigma the bridge encodes with: this call's, else the reverse loop's."""
    sigma = kwargs.get("measurement_noise_sigma")
    if sigma is None:
        sigma = self._current_noise_sigma
    if sigma is None:
        raise ValueError(
            f"network_kspace_units={self.network_kspace_units!r} needs measurement_noise_sigma "
            "on every forward; the diffusion strategy derives it from the batch's kspace_scale, "
            "and sample() carries it to each reverse step."
        )
    return sigma
