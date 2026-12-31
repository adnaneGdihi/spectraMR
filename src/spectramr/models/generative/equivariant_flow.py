"""C_n-equivariant normalizing flow.

A normalizing flow whose every block is ``C_n``-equivariant, so the
learned density is invariant to in-plane rotations: ``log p(R x) = log p(x)``,
exactly for the 90-degree rotations ``R`` of a square image. With ``n = 8`` the
kernels also share weights over 45-degree steps, but rotating the image itself
by 45 degrees interpolates, so that invariance is approximate. Equivariance is preserved
under composition, so it suffices to compose equivariant ActNorm, group
convolution and group coupling blocks.

The input image is lifted into the regular representation by tiling it
across the ``group_order`` group axis; this lift is itself equivariant
(a rotation of the input cyclically shifts the group axis). The flow then
operates entirely in the group-feature space.

Reference: J. Köhler et al., "Equivariant flows: exact likelihood
generative learning for symmetric densities," ICML 2020; T. S. Cohen and
M. Welling, "Group equivariant convolutional networks," ICML 2016.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from spectramr.models.blocks.equivariant.group_actnorm import GroupActNorm2d
from spectramr.models.blocks.equivariant.group_coupling import GroupCoupling
from spectramr.models.registry import register_model


class _EquivariantStep(nn.Module):
    """One equivariant flow step: GroupActNorm -> GroupCoupling -> swap of the two orbit halves.

    The swap permutes whole orbits, so it is equivariant and has log-determinant 0. Without it
    every coupling would condition on the same half, which would then only ever be rescaled.
    """

    def __init__(
        self, num_channels: int, group_order: int, hidden_base: int, coupling_type: str
    ) -> None:
        super().__init__()
        self.actnorm = GroupActNorm2d(num_channels, group_order=group_order)
        self.coupling = GroupCoupling(
            num_channels,
            group_order=group_order,
            hidden_base=hidden_base,
            coupling_type=coupling_type,
        )

    def forward(self, x: torch.Tensor, reverse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if reverse:
            x, ld_c = self.coupling(self._swap(x), reverse=True)
            x, ld_a = self.actnorm(x, reverse=True)
            return x, ld_a + ld_c
        x, ld_a = self.actnorm(x, reverse=False)
        x, ld_c = self.coupling(x, reverse=False)
        return self._swap(x), ld_a + ld_c

    @staticmethod
    def _swap(x: torch.Tensor) -> torch.Tensor:
        return torch.cat(x.chunk(2, dim=1)[::-1], dim=1)


@register_model(
    name="equivariant_flow",
    training_mode="generative",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=False,
)
class EquivariantFlow(nn.Module):
    """C_n-equivariant augmented normalizing flow.

    A ``C``-channel regular-representation feature has more dimensions than the image, so a
    learned lift into it is not a bijection and its volume change is undefined: scaling the lift
    down and the first actnorm up raises such a "likelihood" without bound. The lift here is a
    fixed isometry of ``(x, eps)``, with ``eps ~ N(0, I)`` filling the ``C - in_channels``
    dimensions ``x`` leaves free, and :meth:`log_prob` is the augmented-flow lower bound
    ``log p(x) >= E_eps[log p(h) - log q(eps)]`` (Huang et al. 2020, arXiv:2002.07101).

    Args:
        in_channels: Image channels (default 1, magnitude MRI).
        out_channels: Must equal ``in_channels`` (flows are bijections).
        group_order: Order ``n`` of the cyclic group ``C_n`` (4 or 8).
        num_steps: Number of equivariant flow steps.
        base_channels: Base (per-orbit) feature width; total feature
            channels are ``base_channels * group_order``.
        coupling_type: ``"affine"`` or ``"additive"``.

    Raises:
        ValueError: On unsupported ``group_order`` / ``coupling_type`` or
            channel mismatch (no silent fallback).
    """

    #: The orders with an exact action on a 3x3 kernel (``ring_rotation_index``).
    SUPPORTED_GROUPS = (4, 8)

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        group_order: int = 8,
        num_steps: int = 8,
        base_channels: int = 8,
        coupling_type: str = "affine",
    ) -> None:
        super().__init__()
        if out_channels != in_channels:
            raise ValueError(
                "EquivariantFlow is a bijection; out_channels must equal "
                f"in_channels (got in={in_channels}, out={out_channels})."
            )
        if group_order not in self.SUPPORTED_GROUPS:
            raise ValueError(
                f"Unsupported group_order={group_order}; expected one of {self.SUPPORTED_GROUPS}."
            )
        if coupling_type not in ("affine", "additive"):
            raise ValueError(
                f"Unknown coupling_type {coupling_type!r}; expected 'affine' or 'additive'."
            )
        if base_channels % 2 != 0:
            raise ValueError(
                f"base_channels must be even for the coupling split, got {base_channels}."
            )

        if in_channels > base_channels:
            raise ValueError(
                f"each image channel occupies one orbit: in_channels={in_channels} exceeds "
                f"base_channels={base_channels}."
            )

        self.in_channels = int(in_channels)
        self.group_order = int(group_order)
        self.base_channels = int(base_channels)
        self.feature_channels = self.base_channels * self.group_order

        self.steps = nn.ModuleList(
            [
                _EquivariantStep(
                    self.feature_channels, self.group_order, base_channels, coupling_type
                )
                for _ in range(int(num_steps))
            ]
        )

    def _lift(self, x: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """The isometry ``(x, noise) -> h``; ``noise=None`` is the zero-noise section.

        Channel ``i`` of ``x`` is spread evenly over orbit ``i`` and ``noise`` must have no
        component along it (:meth:`_auxiliary_noise`).
        """
        b, k, height, width = x.shape
        spread = x.unsqueeze(2).expand(b, k, self.group_order, height, width)
        h = x.new_zeros(b, self.feature_channels, height, width) if noise is None else noise
        used = k * self.group_order
        image = spread.reshape(b, used, height, width) / math.sqrt(self.group_order)
        return torch.cat([h[:, :used] + image, h[:, used:]], dim=1)

    def _auxiliary_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Standard normal features with the ``in_channels`` image directions projected out."""
        b, k, height, width = x.shape
        eps = torch.randn(
            b, self.base_channels, self.group_order, height, width, device=x.device, dtype=x.dtype
        )
        image_orbits = eps[:, :k] - eps[:, :k].mean(dim=2, keepdim=True)
        return torch.cat([image_orbits, eps[:, k:]], dim=1).flatten(1, 2)

    def _flow(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_det = h.new_zeros(h.shape[0])
        for step in self.steps:
            h, ld = step(h, reverse=False)
            log_det = log_det + ld
        return h, log_det

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One augmented draw ``(x, eps) -> (z, log_det_J)``, ``z`` flattened, ``log_det`` ``[B]``."""
        z, log_det = self._flow(self._lift(x, self._auxiliary_noise(x)))
        return z.flatten(1), log_det

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The spatial latent ``[B, C, H, W]`` at zero noise, for the equivariance probe."""
        return self._flow(self._lift(x))

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample one-draw lower bound on ``log p(x)`` ``[B]``, standard-normal prior."""
        noise = self._auxiliary_noise(x)
        z, log_det = self._flow(self._lift(x, noise))
        # log N(z) - log q(noise): the noise covers all but x's own dimensions, so x's
        # share of the Gaussian constant is what remains.
        energy = z.square().flatten(1).sum(dim=1) - noise.square().flatten(1).sum(dim=1)
        return log_det - 0.5 * energy - 0.5 * x[0].numel() * math.log(2 * math.pi)
