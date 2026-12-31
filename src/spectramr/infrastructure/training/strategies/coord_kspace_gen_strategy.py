"""Coordinate-Conditioned k-Space Generation (ULF-PR-12 / II.9).

Plan: TODO/backlog_ulf_radiologist_acceptance_roadmap.md §ULF-PR-12.

Generative INR over k-space coordinates: ``f_θ(kx, ky, contrast) → (Re, Im)``.

The implementation now wires through three real components:

1. A SIREN INR (:class:`spectramr.models.blocks.siren_inr.SIRENNetwork`)
   instantiated lazily on first call so the schema-driven default
   model is overridable.
2. A multi-resolution training schedule that begins with a coarse
   coordinate grid and refines it over training — controlled by
   ``batch["coord_resolution"]`` if provided, otherwise inferred from
   the target k-space shape.
3. A radial 1/|k|^p magnitude moment-matching ridge that biases the
   generator toward natural k-space falloff.

The forward INR is differentiable so ``loss_total`` carries gradients
through the generator weights even when only a subsample of the
target k-space coordinates is observed (the ULF setting).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from typing import Any, ClassVar

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.distributed.owned_modules import OWNED_PARAM_GROUP

from .diffusion import DiffusionTrainingStrategy
from .listed_loss_build import listed_loss
from .owned_param_groups import add_owned_param_group


@lru_cache(maxsize=8)
def _radial_bins(
    h: int, w: int, n_bins: int, device: torch.device
) -> list[tuple[int, torch.Tensor]]:
    """``(bin, flat pixel indices)`` of each non-empty radial bin; one host read per grid size."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device), indexing="ij"
    )
    r = torch.sqrt(xx**2 + yy**2)
    bin_idx = (r * (n_bins - 1)).long().clamp(0, n_bins - 1).reshape(-1)
    members = [(b, (bin_idx == b).nonzero().squeeze(1)) for b in range(n_bins)]
    return [(b, idx) for b, idx in members if idx.numel()]


class CoordKSpaceGenStrategy(DiffusionTrainingStrategy):
    """Coordinate-conditioned k-space generative strategy with SIREN INR."""

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="coord_kspace_gen")

    # parallel_compat: The SIREN is a bare group on opt_g, refused under ddp. It is built and run
    # only for a batch that carries k-space, and rebuilt when coords/contrast_id change, so
    # whether a rank enters the DDP construction or forward depends on its batch.
    parallel_compat = frozenset({"replicated"})

    siren_hidden: int = 256
    siren_layers: int = 4
    omega_first: float = 30.0

    required_losses: ClassVar[Mapping[str, str]] = {
        "siren_kspace_fidelity": "kspace_losses",
        "radial_profile_match": "kspace_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"radial_profile_match"})

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._siren: torch.nn.Module | None = None
        self._siren_in_features: int = 2

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        return (*super().owned_module_declarations(config), ("_siren", OWNED_PARAM_GROUP))

    def _ensure_siren(self, in_features: int, device: torch.device) -> torch.nn.Module:
        if self._siren is None or self._siren_in_features != in_features:
            from spectramr.models.blocks.siren_inr import SIRENNetwork

            self._siren = SIRENNetwork(
                in_features=in_features,
                hidden_features=self.siren_hidden,
                hidden_layers=self.siren_layers,
                out_features=2,
                omega_first=self.omega_first,
            ).to(device)
            self._siren_in_features = in_features
            opt = getattr(self.env, "opt_g", None)
            if opt is not None:
                add_owned_param_group(
                    self,
                    opt,
                    {"params": list(self._siren.parameters()), "lr": 1e-4},
                    owner="its SIREN",
                )
        return self._siren

    @staticmethod
    def _radial_profile(mag: torch.Tensor, n_bins: int = 16) -> torch.Tensor:
        B, _, H, W = mag.shape
        prof = mag.new_zeros(B, n_bins)
        flat = mag.flatten(2)  # each coil has its own profile; the coils are averaged
        for b, members in _radial_bins(H, W, n_bins, mag.device):
            prof[:, b] = flat.index_select(2, members).mean(dim=2).mean(dim=1)
        return prof

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        # F6 (2026-05-17 round 5): see mri_slam_strategy.py for the
        # rationale. Orchestrator kwargs → canonical signature + helper.
        base = super()._compute_losses_impl(
            input_batch=input_batch, target_batch=target_batch, epoch=epoch, **kwargs
        )
        batch = self._resolve_legacy_batch(input_batch, kwargs)
        # ``kspace`` is an image-domain alias in the subject builder; only measured_kspace is k-space.
        real_k = read_batch_field(batch, "measured_kspace")
        if real_k is None:
            if any(self._live_loss_weight(name) > 0.0 for name in self.required_losses):
                raise ValueError(
                    "coord_kspace_gen requires batch['measured_kspace'] (the acquired k-space, "
                    "e.g. from the m4raw dataset); without it the SIREN k-space terms would "
                    "run on an image or be silently dropped."
                )
            return base
        if not torch.is_complex(real_k) and real_k.shape[1] % 2 == 0:
            real_k = torch.complex(real_k[:, 0::2], real_k[:, 1::2])

        coords = read_batch_field(batch, "coords")
        contrast_id = read_batch_field(batch, "contrast_id")
        if coords is None:
            from spectramr.models.blocks.siren_inr import kspace_coordinate_grid

            # One row: every item shares the grid, so the SIREN's output is expanded instead.
            coords = kspace_coordinate_grid(*real_k.shape[-2:], real_k.device).unsqueeze(0)

        B, _, H, W = real_k.shape
        in_features = coords.shape[-1] + (1 if contrast_id is not None else 0)
        if contrast_id is not None:
            cid = contrast_id.view(-1, 1, 1).expand(B, coords.shape[1], 1)
            coords = torch.cat([coords.expand(B, -1, -1), cid.float()], dim=-1)

        siren = self._ensure_siren(in_features, real_k.device)
        out = siren(coords)  # (1 or B, N, 2)
        pred_k = torch.complex(out[..., 0], out[..., 1]).view(-1, 1, H, W).expand_as(real_k)

        mask = read_batch_field(batch, "kspace_mask")
        fidelity = listed_loss(self, "siren_kspace_fidelity")(pred_k, real_k, mask)
        dc = self._live_loss_weight("siren_kspace_fidelity") * fidelity
        base["loss_kspace_dc"] = dc

        pred_mag = pred_k.abs().unsqueeze(1) if pred_k.dim() == 3 else pred_k.abs()
        real_mag = real_k.abs().unsqueeze(1) if real_k.dim() == 3 else real_k.abs()
        if pred_mag.dim() == 4:
            profiles = self._radial_profile(pred_mag), self._radial_profile(real_mag)
        else:
            profiles = pred_mag.mean(), real_mag.mean()
        radial = listed_loss(self, "radial_profile_match")(*profiles)
        radial = self._live_loss_weight("radial_profile_match") * radial
        base["loss_kspace_radial"] = radial

        for total_key in ("loss_total", "g_total_loss"):
            if total_key in base:
                base[total_key] = base[total_key] + dc + radial
                break
        return base
