r"""Spectral-norm Lipschitz certificate utilities (LCAH core).

A stack of linear/convolutional layers with 1-Lipschitz activations
(ReLU/GELU/LeakyReLU) is :math:`L`-Lipschitz with :math:`L \le \prod_\ell
\|W_\ell\|`, the product of the layers' operator norms. For a convolution that
is the supremum over frequency of its transfer matrix's largest singular value,
not the spectral norm of the reshaped kernel, which can be smaller.
:class:`~spectramr.models.encoders.lcah_encoder.LCAHEncoder` builds its
acquisition-extrapolation certificate on these norms.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def layer_spectral_norm(layer: nn.Module) -> float:
    r"""Operator (:math:`\ell_2\to\ell_2`) norm bound of a linear or zero-padded conv layer.

    Raises:
        TypeError: if ``layer`` carries no ``weight`` matrix.
        ValueError: for a conv whose padding is not a contraction (reflect, replicate).
    """
    weight = getattr(layer, "weight", None)
    if weight is None:
        raise TypeError(f"{type(layer).__name__} has no weight to bound.")
    w = weight.detach()
    if w.ndim > 2:
        if getattr(layer, "padding_mode", "zeros") not in ("zeros", "circular"):
            raise ValueError(f"no operator-norm bound for padding_mode={layer.padding_mode!r}.")
        groups = int(getattr(layer, "groups", 1))
        return max(_conv_operator_norm(part) for part in w.chunk(groups, dim=0))
    return float(torch.linalg.matrix_norm(w, ord=2).item())


def _conv_operator_norm(weight: torch.Tensor, grid: int = 64) -> float:
    r"""Upper bound on :math:`\sup_\omega\sigma_{\max}(\hat W(\omega))` for ``[out, in, *k]``.

    Zero padding, stride and dilation only compress or alias the infinite convolution, so this
    bounds them too. The grid maximum becomes a bound on the supremum by Bernstein's inequality:
    :math:`\hat W` has degree :math:`(k-1)/2` per axis and no frequency lies further than
    :math:`\pi/N` from the grid.
    """
    n = max(grid, 8 * (weight.ndim - 2) * max(weight.shape[2:]))
    omega = 2 * math.pi / n * torch.arange(n, device=weight.device, dtype=torch.float64)
    spectrum = weight.to(torch.complex128)
    for k in weight.shape[2:]:  # each pass turns the leading filter axis into a frequency axis
        taps = torch.arange(k, device=weight.device, dtype=torch.float64)
        phase = torch.exp(-1j * omega[:, None] * taps)
        spectrum = torch.tensordot(spectrum, phase, dims=([2], [1]))
    spectrum = spectrum.flatten(2).permute(2, 0, 1)
    if spectrum.shape[1] > spectrum.shape[2]:
        spectrum = spectrum.transpose(1, 2)
    peak = torch.linalg.eigvalsh(spectrum @ spectrum.mH)[:, -1].clamp_min(0).max().sqrt()
    slack = sum(math.pi / n * (k - 1) / 2 for k in weight.shape[2:])
    return float(peak.item()) / (1.0 - slack)


def spectral_norm_product(module: nn.Module) -> float:
    r"""Lipschitz upper bound :math:`\prod_\ell \|W_\ell\|`.

    Multiplies the operator norms of every ``Linear`` / ``Conv{1,2,3}d`` leaf in
    ``module``. Valid as a Lipschitz bound when the interleaved activations are
    1-Lipschitz (ReLU/GELU/LeakyReLU/tanh/sigmoid).
    """
    product = 1.0
    linear_types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    for sub in module.modules():
        if isinstance(sub, linear_types):
            product *= layer_spectral_norm(sub)
    return product


def extrapolation_radius(
    lipschitz: float,
    phi: torch.Tensor,
    phi_train: torch.Tensor,
) -> torch.Tensor:
    r"""Certified drift radius :math:`L\,\min_i\lVert\varphi-\varphi_i\rVert`.

    Args:
        lipschitz: The Lipschitz constant :math:`L` in :math:`\varphi`.
        phi: Query acquisition vector ``[d]``.
        phi_train: Training acquisition vectors ``[N, d]``.

    Returns:
        Scalar tensor: the certified worst-case prediction drift at ``phi``. Zero
        when ``phi`` coincides with a training acquisition.
    """
    distances = torch.linalg.vector_norm(phi_train - phi.unsqueeze(0), dim=-1)
    return lipschitz * distances.min()


__all__ = [
    "extrapolation_radius",
    "layer_spectral_norm",
    "spectral_norm_product",
]
