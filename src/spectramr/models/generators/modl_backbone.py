r"""MoDL (Aggarwal et al., IEEE TMI 2019) in the image-domain seat of the cold-diffusion bridge.

From the rung measurement :math:`b = M F x_{\text{coils}}` and the coil maps, MoDL alternates
a shared denoiser :math:`D` with a conjugate-gradient data-consistency solve,

.. math::

    x_0 = A^H b, \qquad z_k = D(x_k), \qquad
    x_{k+1} = (A^H A + \lambda I)^{-1}(A^H b + \lambda z_k), \qquad A = M F S,

with one learned :math:`\lambda = \operatorname{softplus}(\lambda_{\text{raw}})`, kept positive
so the system stays SPD. The coil images :math:`S x_K` go back to the bridge.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.infrastructure.physics.tangent_cg import cg_data_consistency
from spectramr.models.blocks.attention_domains import complex_to_interleaved, interleaved_to_complex
from spectramr.models.blocks.grad_checkpointing import GradCheckpointingMixin
from spectramr.models.generators.backbone_capabilities import (
    KnobRule,
    is_finite_positive,
    is_int_at_least,
    knob_table_defects,
)
from spectramr.models.generators.e2e_varnet_backbone import (
    complex_coil_maps,
    physics_precision,
    support_plane,
)

__all__ = ["MODL_KNOBS", "ModlBackbone", "modl_knob_defects"]

MODL_KNOBS: dict[str, KnobRule] = {
    "modl_num_unrolls": KnobRule(10, "an integer >= 1", is_int_at_least(1)),
    "modl_cg_iterations": KnobRule(10, "an integer >= 1", is_int_at_least(1)),
    "modl_features": KnobRule(64, "an integer >= 1", is_int_at_least(1)),
    "modl_layers": KnobRule(5, "an integer >= 2", is_int_at_least(2)),
    "modl_lambda_init": KnobRule(0.05, "a finite number > 0", is_finite_positive),
}
_WHERE = "at the modl backbone"


def modl_knob_defects(kw: Mapping[str, Any]) -> list[str]:
    """Unknown, mistyped or out-of-range ``modl_*`` knobs."""
    return knob_table_defects("modl", "modl_", MODL_KNOBS, kw)


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


def _cg_step(
    z: torch.Tensor,
    maps: torch.Tensor,
    plane: torch.Tensor,
    b: torch.Tensor,
    lam: torch.Tensor,
    n_iter: int,
) -> torch.Tensor:
    # The operator is rebuilt here so a checkpointed recompute sees only explicit inputs.
    with physics_precision(z.device):
        op = MulticoilEIOperator(maps, plane, where=_WHERE)
        return cg_data_consistency(
            z, op.forward, op.adjoint, b, n_iter=n_iter, lam=lam, tol=None, per_sample=True
        )


class ModlBackbone(GradCheckpointingMixin, nn.Module):
    """Coil images in, coil images out: ``num_unrolls`` denoise + CG-DC steps from ``A^H b``."""

    def __init__(
        self,
        out_channels: int,
        *,
        denoiser: nn.Module,
        num_unrolls: int,
        cg_iterations: int,
        lambda_init: float,
    ) -> None:
        super().__init__()
        if out_channels < 2 or out_channels % 2:
            raise ValueError(f"backbone_type=modl needs an even out_channels, got {out_channels}.")
        if num_unrolls < 1 or cg_iterations < 1:
            raise ValueError(
                f"backbone_type=modl needs num_unrolls >= 1 and cg_iterations >= 1, got "
                f"{num_unrolls} and {cg_iterations}."
            )
        if not is_finite_positive(lambda_init):
            raise ValueError(f"modl_lambda_init must be a finite number > 0, got {lambda_init!r}.")
        self.out_channels = int(out_channels)
        self.denoiser = denoiser
        self.num_unrolls = int(num_unrolls)
        self.cg_iterations = int(cg_iterations)
        self.lambda_init = float(lambda_init)
        self.lam_raw = nn.Parameter(torch.tensor(_inverse_softplus(self.lambda_init)))

    @property
    def mechanism_record(self) -> dict[str, Any]:
        """Every resolved knob, the CG settings and the declared deviations from the paper."""
        record: dict[str, Any] = {
            "backbone": "modl",
            "modl_num_unrolls": self.num_unrolls,
            "modl_cg_iterations": self.cg_iterations,
            "modl_lambda_init": self.lambda_init,
            "denoiser": type(self.denoiser).__name__,
        }
        for knob, attr in (
            ("modl_features", "features"),
            ("modl_layers", "layers"),
            ("denoiser_bn_momentum", "momentum"),
        ):
            if hasattr(self.denoiser, attr):
                record[knob] = getattr(self.denoiser, attr)
        return {
            **record,
            "lambda": "softplus",
            "cg": {"per_sample": True, "tol": None, "init": "z"},
            "timestep": "ignored (rung read from mask)",
            "dc": "internal CG data consistency per unroll",
            "sens_maps": "pipeline maps, normalised to unit coil-RSS where non-zero",
            "pre_dc": (
                "the pre-DC output already includes the internal CG data consistency, so the "
                "t=0 pre-DC probe reads a nearly consistent tensor"
            ),
            "deviations": [
                "cg_init: z (reference code starts at 0)",
                "training: single stage K=10 (paper pre-trains at K=1)",
                "denoiser: last BatchNorm gain zero-initialised (identity at init)",
                "denoiser: BatchNorm momentum 0.1/K, one shared denoiser updates K times a forward",
                "lambda: softplus-parameterised (reference: unconstrained)",
                "cg: fixed iteration count, no early stop (reference: cap 10 and a residual "
                "threshold)",
            ],
        }

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        smaps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x``: linear coil images ``[B, 2C, H, W]``; returns the same layout and shape."""
        if mask is None or smaps is None:
            missing = "mask" if mask is None else "smaps"
            raise ValueError(
                f"backbone_type=modl needs the rung mask and the coil maps; no `{missing}` "
                "reached forward()."
            )
        if x.shape[1] != self.out_channels:
            raise ValueError(
                f"backbone_type=modl was built for {self.out_channels} channels, got {x.shape[1]}."
            )
        with physics_precision(x.device):
            image = interleaved_to_complex(x.float())
            maps = complex_coil_maps(smaps, image.shape[1], backbone="modl")
            plane = support_plane(mask)
            b = fft2c(image) * plane
            estimate = MulticoilEIOperator(maps, plane, where=_WHERE).adjoint(b)
        lam = F.softplus(self.lam_raw)
        for _ in range(self.num_unrolls):
            z = interleaved_to_complex(
                self.denoiser(complex_to_interleaved(estimate).float()).float()
            )
            if self._checkpointing_active():
                estimate = checkpoint(
                    _cg_step, z, maps, plane, b, lam, self.cg_iterations, use_reentrant=False
                )
            else:
                estimate = _cg_step(z, maps, plane, b, lam, self.cg_iterations)
        with physics_precision(x.device):
            return complex_to_interleaved(maps * estimate).float()
