"""Measurement-side helpers of the Fourier bridge."""

import inspect
import logging
from typing import Any

import torch

from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.models.blocks.noise_unit_encoding import (
    encode_units,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _IMAGE_DOMAIN_DC_BACKBONES,
)

logger = logging.getLogger(__name__)


def _linear_kspace(self, kspace_complex: torch.Tensor) -> torch.Tensor:
    """Undo ``log1p`` on the reference and target coils; trailing S-map spectra are not compressed."""
    if not self.kspace_log_scaled:
        return kspace_complex
    if kspace_complex.dim() == 3:  # one complex coil
        return decompress_kspace_log(kspace_complex)
    if self.coil_agnostic:  # every channel is a measured coil: no reference, no S-map spectra
        return decompress_kspace_log(kspace_complex)
    n_k = max(1, (self.input_channels + self.reference_channels) // 2)
    if kspace_complex.shape[1] < n_k:
        raise ValueError(
            f"Fourier bridge expects at least {n_k} complex k-space coils (input_channels="
            f"{self.input_channels}, reference_channels={self.reference_channels}) but "
            f"received {kspace_complex.shape[1]}."
        )
    return torch.cat(
        [decompress_kspace_log(kspace_complex[:, :n_k]), kspace_complex[:, n_k:]], dim=1
    )


def _compressed_coils(self, kspace_complex: torch.Tensor) -> torch.Tensor:
    """``log1p`` on the reference and target coils, and on the S-map spectra when ``matched``."""
    # Linear spectra peak ~30x above the compressed coils they were level-matched to.
    if kspace_complex.dim() == 3 or self.network_log_scale == "matched":
        return compress_kspace_log(kspace_complex)
    n_k = max(1, (self.input_channels + self.reference_channels) // 2)
    if kspace_complex.shape[1] < n_k:
        raise ValueError(
            f"Fourier bridge expects at least {n_k} complex k-space coils but received "
            f"{kspace_complex.shape[1]}."
        )
    return torch.cat([compress_kspace_log(kspace_complex[:, :n_k]), kspace_complex[:, n_k:]], dim=1)


def _restore_input_scale(prediction: torch.Tensor, coils: torch.Tensor) -> torch.Tensor:
    """``prediction`` times the per-sample RMS modulus of ``coils``, both Re/Im-interleaved.

    ``ComplexRMSNorm`` divides that scale out of every stage. Left at unit scale the prediction
    overshoots the compressed range, and ``expm1`` turns the overshoot into values near 1e13.
    """
    power = 2.0 * coils.square().mean(dim=(1, 2, 3), keepdim=True)
    return prediction * power.sqrt()


def _measured_coil_count(self, kspace_complex: torch.Tensor) -> int | None:
    """Leading measured coils (reference + target); None when every channel is one."""
    if kspace_complex.dim() == 3 or self.coil_agnostic:
        return None
    n_k = max(1, (self.input_channels + self.reference_channels) // 2)
    if kspace_complex.shape[1] < n_k:
        raise ValueError(
            f"Fourier bridge expects at least {n_k} complex k-space coils but received "
            f"{kspace_complex.shape[1]}."
        )
    return n_k


def _encoded_coils(
    self, kspace_complex: torch.Tensor, sigma: torch.Tensor | None, units: str
) -> torch.Tensor:
    """The measured coils in noise units; trailing S-map spectra stay as given."""
    n_k = self._measured_coil_count(kspace_complex)
    if n_k is None:
        return encode_units(kspace_complex, sigma, units)
    return torch.cat(
        [encode_units(kspace_complex[:, :n_k], sigma, units), kspace_complex[:, n_k:]],
        dim=1,
    )


def _linear_measurement(self, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Decompress a measurement handed to an image-domain backbone.

    An internal-DC backbone FFTs its linear image output and compares it with
    the measurement, so the measurement must be in that same linear domain.
    Backbones that run no internal DC never read it, so it is left as is.
    """
    if not self.kspace_log_scaled or self.force_pure_kspace:
        return kwargs
    if self.backbone_type not in _IMAGE_DOMAIN_DC_BACKBONES and not self.reads_measurement:
        return kwargs
    out = dict(kwargs)
    for key in ("kspace_measured", "measured_kspace", "anchor_kspace"):
        if torch.is_tensor(out.get(key)):
            out[key] = decompress_kspace_log(out[key], channel_dim=1)
    return out


def _backbone_named_kwargs(self) -> frozenset[str] | None:
    """The keyword names ``self.backbone.forward`` accepts, or None to pass every kwarg.

    None when the forward takes ``**kwargs`` or has no readable signature. Cached on
    the backbone and its forward function, since ``self.backbone`` can be reassigned.
    """
    forward = self.backbone.forward
    key = (id(self.backbone), getattr(forward, "__func__", forward))
    cached = getattr(self, "_backbone_kwargs_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    try:
        params = inspect.signature(forward).parameters
        names = (
            None
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            else frozenset(params)
        )
    except Exception:
        names = None
    self._backbone_kwargs_cache = (key, names)
    return names
