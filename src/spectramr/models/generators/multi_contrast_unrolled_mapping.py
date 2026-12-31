"""One session of undersampled contrasts to tissue maps: a shared unrolled network, then a mapper.

Every contrast is reconstructed by the same :class:`UnrolledReconstructionGenerator`, which enforces
its measured k-space; :class:`MultiParamMapping` reads the magnitudes together. Both train end to end.

``synthesis``, ``error_outputs`` and ``healthy`` add the outputs of
:mod:`spectramr.models.multi_param.universal_heads`, ``sharpening`` that of
:mod:`~spectramr.models.multi_param.sharpening`; all are off by default.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from spectramr.infrastructure.physics.coil_basis import probe_coil_maps
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.signal_models.contrast_formulas import contrast_signal
from spectramr.models.generators.multi_param_mapping import MultiParamMapping
from spectramr.models.generators.unrolled_reconstruction_generator import (
    UnrolledReconstructionGenerator,
)
from spectramr.models.multi_param.sharpening import SharpeningHead
from spectramr.models.multi_param.universal_heads import ErrorHead, HealthyHead, SynthesisHead
from spectramr.models.registry import register_model

__all__ = ["MultiContrastUnrolledMapping"]


@register_model(
    name="multi_contrast_unrolled_mapping",
    training_mode="multi_param_mapping",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
)
class MultiContrastUnrolledMapping(nn.Module):
    """``forward`` returns the parameter maps and ``contrasts``, the reconstructed magnitudes."""

    #: The strategy hands ``forward`` each contrast's k-space, its sampled lines and the coil maps.
    reads_contrast_kspace = True
    #: The Tier-2 probe scores the reconstructions (the map heads start constant), and simulates
    #: the measurement of each probe image.
    synthetic_forward_probe_output_key = "contrasts"
    synthetic_forward_probe_kwargs_follow_input = True

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        num_coils: int = 4,
        image_size: tuple[int, int] = (128, 128),
        num_cascades: int = 5,
        features: int = 32,
        base_channels: int = 32,
        depth: int = 3,
        t1_scale_ms: float = 1000.0,
        t2_scale_ms: float = 100.0,
        num_seg_classes: int = 0,
        adc_scale: float = 0.0,
        adc_from_diffusion: bool = False,
        acquisition_conditioning: bool = False,
        uncertainty: bool = False,
        neighbor_slices: int = 0,
        perfusion_scale: float = 0.0,
        contrast_fusion: str = "stacked",
        acquisition_extras: Sequence[str] = (),
        synthesis: bool = False,
        error_outputs: Sequence[str] = (),
        healthy: bool = False,
        sharpening: str = "none",
    ) -> None:
        super().__init__()
        #: Contrasts of ``x``; the reconstructor's own width is that of one complex contrast.
        self.in_channels, self.num_coils = in_channels, num_coils
        self.reconstructor = UnrolledReconstructionGenerator(
            in_channels=2,
            out_channels=2,
            image_size=image_size,
            num_cascades=num_cascades,
            features=features,
            num_coils=num_coils,
            output_activation="none",
            residual=True,
            learnable_dc=True,
        )
        self.mapper = MultiParamMapping(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            t1_scale_ms=t1_scale_ms,
            t2_scale_ms=t2_scale_ms,
            num_seg_classes=num_seg_classes,
            adc_scale=adc_scale,
            adc_from_diffusion=adc_from_diffusion,
            acquisition_conditioning=acquisition_conditioning,
            uncertainty=uncertainty,
            neighbor_slices=neighbor_slices,
            perfusion_scale=perfusion_scale,
            contrast_fusion=contrast_fusion,
            acquisition_extras=acquisition_extras,
        )
        self.acquisition_extras = self.mapper.acquisition_extras
        self.reads_neighbors = neighbor_slices > 0
        self.reads_protocols = adc_from_diffusion
        self.reads_acquisition = acquisition_conditioning
        self.reads_presence = True
        self.predicts_variance = uncertainty
        self.predicts_adc = adc_scale > 0
        self.synthesis = SynthesisHead(base_channels) if synthesis else None
        self.errors = ErrorHead(base_channels, error_outputs) if error_outputs else None
        self.healthy = HealthyHead() if healthy else None
        self.sharpening = None if sharpening == "none" else SharpeningHead(sharpening)
        self.error_outputs = tuple(error_outputs)
        self.mapper.returns_features = synthesis or bool(error_outputs)

    def synthetic_forward_probe_kwargs(self, x: torch.Tensor) -> dict[str, object]:
        """The every-other-row measurement of ``x`` through synthetic coils, and the mapper's
        inputs."""
        batch, n, h, w = x.shape
        maps = probe_coil_maps(self.num_coils, h, w, x.device).expand(batch, -1, -1, -1)
        mask = x.new_zeros((batch, n, h, w))
        mask[..., ::2, :] = 1.0
        mask[..., h // 2 - max(1, h // 32) : h // 2 + max(1, h // 32), :] = 1.0
        out = self.mapper.synthetic_forward_probe_kwargs(x)
        out.update(
            kspace=fft2c(maps[:, None] * x[:, :, None]) * mask[:, :, None],
            mask=mask,
            coil_maps=maps,
        )
        if self.synthesis is not None:
            params = x.new_tensor([4000.0, 90.0, 0.0, 0.0]).expand(batch, n, 4)
            out["request"] = (("spin_echo",) * n, params)
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        kspace: torch.Tensor,
        mask: torch.Tensor,
        coil_maps: torch.Tensor,
        protocols: Sequence[tuple[float, float, float]] | None = None,
        acquisition: torch.Tensor | None = None,
        present: torch.Tensor | None = None,
        neighbors: torch.Tensor | None = None,
        request: tuple[Sequence[str], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """``x`` ``[B, N, H, W]`` zero-filled magnitudes; ``kspace`` ``[B, N, coils, H, W]`` complex;
        ``mask`` ``[B, N, H, W]``; ``coil_maps`` ``[B, coils, H, W]`` complex, unit norm;
        ``present`` ``[B, N]`` 1 for a contrast that was acquired; ``request`` the formula names and
        ``[B, M, 4]`` TR, TE, TI (ms) and b of the contrasts to synthesise."""
        if (request is None) == (self.synthesis is not None):
            raise ValueError("multi_contrast_unrolled_mapping: a request goes with synthesis")
        n = x.shape[1]
        if present is not None:
            kspace = kspace * present[:, :, None, None, None]
            mask = mask * present[:, :, None, None]
        maps = coil_maps.repeat_interleave(n, dim=0)
        measured = kspace.flatten(0, 1)
        image = (maps.conj() * ifft2c(measured)).sum(1)
        out = self.reconstructor(
            torch.stack([image.real, image.imag], dim=1),
            kspace_measured=measured,
            mask=mask.flatten(0, 1)[:, None],
            sensitivity_maps=maps,
        )
        contrasts = (out.square().sum(1) + 1e-12).sqrt().unflatten(0, (-1, n))
        if present is not None:
            contrasts = contrasts * present[:, :, None, None]
        maps = self.mapper(
            contrasts, protocols, acquisition=acquisition, present=present, neighbors=neighbors
        )
        features = maps.pop("features", None)
        if self.synthesis is not None and request is not None:
            kinds, params = request
            synth, log_var = self.synthesis(
                features, contrast_signal(maps, kinds, params), params
            )
            maps.update(synthesis=synth, synthesis_log_var=log_var)
        if self.errors is not None:
            maps.update(self.errors(features))
        if self.healthy is not None:
            maps.update(self.healthy(contrasts, present))
        if self.sharpening is not None:
            image = torch.complex(out[:, 0], out[:, 1]).unflatten(0, (-1, n))
            maps.update(self.sharpening(image, mask))
        return {**maps, "contrasts": contrasts}
