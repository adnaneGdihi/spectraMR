r"""LCAH -- Lipschitz-Certified Acquisition Hypernetwork encoder.

A target encoder conditioned on the continuous acquisition vector
:math:`\boldsymbol\varphi=(\mathrm{TE},\mathrm{TR},\mathrm{TI},\alpha,B_0)`
through a hypernetwork, with both networks spectral-normalised so an
extrapolation certificate can be stated. The FiLM drift scales with the feature
it multiplies, so the bound is relative to the size of the input:

.. math::

   \mathrm{rms}\bigl(f_{h_\psi(\boldsymbol\varphi)}(\mathbf x)
       - f_{h_\psi(\boldsymbol\varphi^\ast)}(\mathbf x)\bigr)
   \;\le\; L_{\rm post}\,\sqrt{1+(L_{\rm pre}R+\|b\|)^2}\;L_h\,
   \lVert\boldsymbol\varphi - \boldsymbol\varphi^\ast\rVert

for every image with :math:`\mathrm{rms}(\mathbf x)\le R`, where
:math:`\mathrm{rms}` is the channel norm averaged over pixels, :math:`b` the bias
of the first convolution and :math:`L` the layers' operator norms. Unlike
HyperMorph or the neural-CDE acquisition-independent estimator, the discriminating
point is the certificate, not the conditioning.

The hypernetwork emits FiLM modulation :math:`(\gamma,\beta)` for the target's
feature map -- a real, Lipschitz-analysable weight-generation seam (the existing
``field_film_modulation`` pattern). The acquisition vector matches the SSOT
``ConditioningContext.acquisition`` layout. That is continuous acquisition
physics, not the framework's discrete ``contrast_idx``, so this encoder does
not declare ``supports_contrast_conditioning`` (#1938).
"""

from __future__ import annotations

import math
from itertools import pairwise

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm as _spectral_norm

from spectramr.models.blocks.spectral_lipschitz import (
    extrapolation_radius,
    spectral_norm_product,
)
from spectramr.models.registry import register_model


def _maybe_sn(layer: nn.Module, enabled: bool) -> nn.Module:
    return _spectral_norm(layer) if enabled else layer


@register_model(
    name="lcah_encoder",
    training_mode="acq_hypernetwork",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
)
class LCAHEncoder(nn.Module):
    """Spectral-normalised acquisition hypernetwork encoder with a certificate.

    Args:
        in_channels: Input image channels.
        acq_dim: Acquisition-vector dimension (5 = TE, TR, TI, FA, B0).
        hidden_channels: Target feature width (also the FiLM channel count).
        out_channels: Output feature channels.
        hyper_hidden: Hypernetwork hidden width.
        hyper_layers: Number of linear layers in the hypernetwork (1 maps the
            acquisition vector straight to the FiLM parameters).
        use_spectral_norm: Spectral-normalise both networks (required for the
            certificate to be valid).
    """

    def __init__(
        self,
        in_channels: int = 1,
        acq_dim: int = 5,
        hidden_channels: int = 16,
        out_channels: int = 1,
        hyper_hidden: int = 32,
        hyper_layers: int = 2,
        *,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        if hyper_layers < 1:
            raise ValueError(f"hyper_layers={hyper_layers} must be >= 1")
        self.spectral_norm = bool(use_spectral_norm)
        self.hyper_layers = int(hyper_layers)

        widths = [acq_dim, *([hyper_hidden] * (self.hyper_layers - 1)), 2 * hidden_channels]
        layers: list[nn.Module] = []
        for i, (w_in, w_out) in enumerate(pairwise(widths)):
            if i:
                layers.append(nn.ReLU())
            layers.append(_maybe_sn(nn.Linear(w_in, w_out), use_spectral_norm))
        self.hypernet = nn.Sequential(*layers)
        self.target_pre = _maybe_sn(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1), use_spectral_norm
        )
        self.target_post = nn.Sequential(
            nn.ReLU(),
            _maybe_sn(nn.Conv2d(hidden_channels, out_channels, 3, padding=1), use_spectral_norm),
        )

    def forward(self, x: torch.Tensor, acquisition: torch.Tensor) -> torch.Tensor:
        """Run the FiLM-modulated target conditioned on the acquisition vector.

        Args:
            x: Input image ``[B, in_channels, H, W]``.
            acquisition: Acquisition vectors ``[B, acq_dim]``.

        Returns:
            Feature map ``[B, out_channels, H, W]``.
        """
        gamma, beta = self.hypernet(acquisition).chunk(2, dim=-1)
        h = self.target_pre(x)
        h = gamma[:, :, None, None] * h + beta[:, :, None, None]
        return self.target_post(h)

    def lipschitz_hyper(self) -> float:
        r"""Hypernetwork Lipschitz bound :math:`L_h=\prod\sigma_{\max}(W^h_\ell)`."""
        return spectral_norm_product(self.hypernet)

    def acquisition_lipschitz(self, input_rms: float) -> float:
        r"""Lipschitz constant of the per-pixel RMS output in :math:`\varphi`, for ``rms(x) <= R``.

        The pre-convolution maps ``x`` to a feature of RMS at most
        :math:`L_{\rm pre}R+\|b\|`, which multiplies the drift of :math:`\gamma`; the drift of
        :math:`\beta` enters with factor 1. Cauchy-Schwarz over :math:`(\gamma,\beta)` joins them.
        """
        bias = float(torch.linalg.vector_norm(self.target_pre.bias.detach()))  # ty: ignore[not-callable]
        feature_rms = spectral_norm_product(self.target_pre) * float(input_rms) + bias
        film = math.sqrt(1.0 + feature_rms**2)
        return spectral_norm_product(self.target_post) * film * self.lipschitz_hyper()

    def certified_radius(
        self, phi: torch.Tensor, phi_train: torch.Tensor, input_rms: float
    ) -> torch.Tensor:
        r"""Certified per-pixel RMS drift to the nearest training protocol.

        Args:
            phi: Query acquisition vector ``[acq_dim]``.
            phi_train: Training acquisition vectors ``[N, acq_dim]``.
            input_rms: Bound :math:`R` on the RMS of the images the certificate covers.

        Returns:
            The certified worst-case prediction drift (zero at a training point).
        """
        return extrapolation_radius(self.acquisition_lipschitz(input_rms), phi, phi_train)


__all__ = ["LCAHEncoder"]
