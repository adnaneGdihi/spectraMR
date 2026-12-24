r"""E2E-VarNet (Sriram et al., MICCAI 2020) in the image-domain seat of the cold-diffusion bridge.

The bridge hands the backbone linear coil images ``[B, 2C, H, W]`` (real/imag interleaved)
and turns the returned coil images back into k-space. Each cascade follows fastMRI's
``VarNetBlock``,

.. math::

    k \leftarrow k - \eta\, M (k - k_0) - F S\, U(S^H F^{-1} k),

with its own U-Net and its own :math:`\eta`. The coil maps are estimated from the
auto-calibration box of the rung mask (``estimated``, 1-D Cartesian masks only, see
:mod:`.acs_box`) or taken from the pipeline (``provided``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import Any, Literal

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c, sense_adjoint, sense_forward
from spectramr.models.blocks.attention_domains import complex_to_interleaved, interleaved_to_complex
from spectramr.models.blocks.grad_checkpointing import GradCheckpointingMixin
from spectramr.models.blocks.unrolled_denoisers import NormUnet
from spectramr.models.generators.acs_box import centre_acs_box, require_acs_box
from spectramr.models.generators.backbone_capabilities import (
    KnobRule,
    is_int_at_least,
    knob_table_defects,
)

__all__ = [
    "E2E_VARNET_KNOBS",
    "E2EVarNetBackbone",
    "SensitivityEstimator",
    "VarNetCascade",
    "complex_coil_maps",
    "e2e_varnet_knob_defects",
    "physics_precision",
    "soft_dc_term",
    "support_plane",
]

_SENS_MAPS = ("estimated", "provided")
E2E_VARNET_KNOBS: dict[str, KnobRule] = {
    "e2e_varnet_num_cascades": KnobRule(12, "an integer >= 1", is_int_at_least(1)),
    "e2e_varnet_chans": KnobRule(18, "an integer >= 1", is_int_at_least(1)),
    "e2e_varnet_pools": KnobRule(4, "an integer >= 1", is_int_at_least(1)),
    "e2e_varnet_sens_maps": KnobRule(
        "estimated", f"one of {list(_SENS_MAPS)}", _SENS_MAPS.__contains__
    ),
    "e2e_varnet_sens_chans": KnobRule(8, "an integer >= 1", is_int_at_least(1)),
    "e2e_varnet_sens_pools": KnobRule(4, "an integer >= 1", is_int_at_least(1)),
}


def e2e_varnet_knob_defects(kw: Mapping[str, Any]) -> list[str]:
    """Unknown, mistyped or out-of-range ``e2e_varnet_*`` knobs, and SME knobs under ``provided``."""
    defects = knob_table_defects("e2e_varnet", "e2e_varnet_", E2E_VARNET_KNOBS, kw)
    if kw.get("e2e_varnet_sens_maps") == "provided":
        stray = [
            k for k in ("e2e_varnet_sens_chans", "e2e_varnet_sens_pools") if kw.get(k) is not None
        ]
        if stray:
            defects.append(
                f"{stray} size the sensitivity estimator, which e2e_varnet_sens_maps: provided "
                "does not build. Remove them."
            )
    return defects


def physics_precision(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Autocast off for the physics; a device with no autocast (meta) has nothing to disable."""
    if torch.amp.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def support_plane(mask: torch.Tensor) -> torch.Tensor:
    """``[B, 1|C, H, W]`` rung mask -> ``[B, 1, H, W]`` float support, any coil acquired."""
    real = mask.real if torch.is_complex(mask) else mask
    return (real.amax(dim=1, keepdim=True) > 0).float()


def complex_coil_maps(smaps: torch.Tensor, coils: int, *, backbone: str) -> torch.Tensor:
    """Complex64 ``[B, C, H, W]`` maps with unit coil-RSS wherever any coil is non-zero.

    Both methods assume ``sum_c |S_c|^2 = 1``; the pipeline divides by ``sqrt(RSS^2 + eps)``
    and a file or batch map is not normalised at all. Raises on a coil mismatch.
    """
    maps = smaps if torch.is_complex(smaps) else interleaved_to_complex(smaps.float())
    if maps.shape[1] != coils:
        raise ValueError(
            f"backbone_type={backbone} received coil maps for {maps.shape[1]} coils but the "
            f"input field has {coils} coils."
        )
    maps = maps.to(torch.complex64)
    power = maps.abs().pow(2).sum(dim=1, keepdim=True)
    return maps * torch.where(power > 0, power, torch.ones_like(power)).rsqrt()


def soft_dc_term(
    k: torch.Tensor, k0: torch.Tensor, plane: torch.Tensor, eta: torch.Tensor
) -> torch.Tensor:
    """``eta * M (k - k0)``: zero on every bin the rung did not acquire."""
    return eta * plane * (k - k0)


class SensitivityEstimator(nn.Module):
    """Coil maps from the ACS box: a NormUnet per coil image, then RSS normalisation."""

    def __init__(self, *, chans: int, pools: int) -> None:
        super().__init__()
        self.norm_unet = NormUnet(chans=chans, pools=pools)

    def forward(self, k0: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
        b, c, h, w = k0.shape
        with physics_precision(k0.device):
            images = ifft2c(k0 * centre_acs_box(plane)).reshape(b * c, 1, h, w)
            x = complex_to_interleaved(images)
        x = self.norm_unet(x).float()
        with physics_precision(k0.device):
            maps = interleaved_to_complex(x).reshape(b, c, h, w)
            power = maps.abs().pow(2).sum(dim=1, keepdim=True)
            return maps * torch.rsqrt(power.clamp_min(1e-24))


class VarNetCascade(nn.Module):
    """One unrolled step: soft DC on the acquired bins plus a SENSE-wrapped NormUnet."""

    def __init__(self, *, chans: int, pools: int) -> None:
        super().__init__()
        self.norm_unet = NormUnet(chans=chans, pools=pools)
        self.eta = nn.Parameter(torch.ones(1))

    def forward(
        self, k: torch.Tensor, k0: torch.Tensor, plane: torch.Tensor, maps: torch.Tensor
    ) -> torch.Tensor:
        with physics_precision(k.device):
            image = complex_to_interleaved(sense_adjoint(k, maps))
        refined = self.norm_unet(image).float()
        with physics_precision(k.device):
            model_term = sense_forward(interleaved_to_complex(refined), maps)
            return k - soft_dc_term(k, k0, plane, self.eta) - model_term


class E2EVarNetBackbone(GradCheckpointingMixin, nn.Module):
    """Coil images in, coil images out: ``num_cascades`` VarNet cascades from the measured bins."""

    def __init__(
        self,
        out_channels: int,
        *,
        num_cascades: int,
        chans: int,
        pools: int,
        sens_maps: Literal["estimated", "provided"],
        sens_chans: int | None,
        sens_pools: int | None,
    ) -> None:
        super().__init__()
        if out_channels < 2 or out_channels % 2:
            raise ValueError(
                f"backbone_type=e2e_varnet needs an even out_channels, got {out_channels}."
            )
        if sens_maps not in _SENS_MAPS:
            raise ValueError(
                f"e2e_varnet_sens_maps must be one of {list(_SENS_MAPS)}, got {sens_maps!r}."
            )
        provided = sens_maps == "provided"
        if provided != (sens_chans is None and sens_pools is None):
            raise ValueError(
                "e2e_varnet sizes the sensitivity estimator exactly when sens_maps is "
                f"'estimated'; got sens_maps={sens_maps!r}, sens_chans={sens_chans}, "
                f"sens_pools={sens_pools}."
            )
        self.out_channels = int(out_channels)
        self.sens_maps = sens_maps
        self.reads_coil_maps = provided
        self._acs_checked = False
        self.sme = None if provided else SensitivityEstimator(chans=sens_chans, pools=sens_pools)
        self.cascades = nn.ModuleList(
            VarNetCascade(chans=chans, pools=pools) for _ in range(num_cascades)
        )
        self._record = {
            "e2e_varnet_num_cascades": int(num_cascades),
            "e2e_varnet_chans": int(chans),
            "e2e_varnet_pools": int(pools),
            "e2e_varnet_sens_maps": sens_maps,
            "e2e_varnet_sens_chans": sens_chans,
            "e2e_varnet_sens_pools": sens_pools,
        }

    @property
    def mechanism_record(self) -> dict[str, Any]:
        """Every resolved knob and what the seat does with the process inputs."""
        sens = (
            "provided: pipeline maps, normalised to unit coil-RSS where non-zero"
            if self.reads_coil_maps
            else "estimated (SME) from the ACS box of the rung mask"
        )
        return {
            "backbone": "e2e_varnet",
            **self._record,
            "timestep": "ignored (rung read from mask)",
            "dc": "internal soft DC per cascade",
            "sens_maps": sens,
            "acs": (
                "the whole contiguous acquired run through the DC index N//2 along the "
                "phase-encode axis, full readout (deviation: fastMRI keeps the symmetric "
                "2*min(left, right) run about N/2); defined for 1-D Cartesian masks only"
            ),
            "pre_dc": (
                "the pre-DC output already includes the cascades' internal soft DC, so the "
                "t=0 pre-DC probe reads a nearly consistent tensor"
            ),
            "output": "coil images (no RSS)",
        }

    def _run(self, module: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self._checkpointing_active():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        smaps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x``: linear coil images ``[B, 2C, H, W]``; returns the same layout and shape."""
        if mask is None:
            raise ValueError(
                "backbone_type=e2e_varnet needs the rung mask; no `mask` reached forward()."
            )
        if x.shape[1] != self.out_channels:
            raise ValueError(
                f"backbone_type=e2e_varnet was built for {self.out_channels} channels, got {x.shape[1]}."
            )
        if self.reads_coil_maps and smaps is None:
            raise ValueError(
                "backbone_type=e2e_varnet with e2e_varnet_sens_maps: provided needs the coil "
                "maps; no `smaps` reached forward()."
            )
        if not self.reads_coil_maps and smaps is not None:
            raise ValueError(
                "backbone_type=e2e_varnet with e2e_varnet_sens_maps: estimated received `smaps`; "
                "it estimates its own maps, so pipeline maps here would be silently ignored."
            )
        with physics_precision(x.device):
            image = interleaved_to_complex(x.float())
            plane = support_plane(mask)
            k0 = fft2c(image) * plane
            maps = (
                complex_coil_maps(smaps, image.shape[1], backbone="e2e_varnet")
                if smaps is not None
                else None
            )
        if self.sme is not None:
            # Host read: always in eval, in train on the instance's first forward only.
            if not self.training or not self._acs_checked:
                require_acs_box(plane)
                self._acs_checked = True
            maps = self._run(self.sme, k0, plane)
        k = k0
        for cascade in self.cascades:
            k = self._run(cascade, k, k0, plane, maps)
        with physics_precision(x.device):
            return complex_to_interleaved(ifft2c(k)).float()
