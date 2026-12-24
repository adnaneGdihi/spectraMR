r"""The VE-SDE denoiser parameterisation: one owner of :math:`D(x_t, t)` and of the score.

The network is fed the VP-equivalent input :math:`x_t/\sqrt{1+\sigma^2}` and the time
:math:`t` scaled to the embedding's range; by Tweedie's formula the score of :math:`p_t` is
:math:`(D - x_t)/\sigma(t)^2` (Song et al., ICLR 2021; Karras et al. 2022). Each caller names
the form of :math:`D`:

* ``x0``: :math:`D = \mathrm{net}` (experiment_72's engine).
* ``noise_skip``: :math:`D = x_t - \sigma\,\mathrm{net}`, so the score is
  :math:`-\mathrm{net}/\sigma` and :math:`\lVert D - x_0\rVert^2/\sigma^2 =
  \lVert \mathrm{net} - z\rVert^2` with :math:`z` the unit noise (Song's noise prediction).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor

__all__ = ["SCORE_MRI_TIME_SCALE", "VE_FORMS", "ve_denoise", "ve_score", "ve_sigma"]

#: The score-MRI prior conditions its network on ``t * 999``, the range experiment_72's
#: engine reaches with ``num_timesteps - 1`` at 1000 timesteps.
SCORE_MRI_TIME_SCALE: float = 999.0


#: ``form`` -> ``D`` from the network output, the noised input and ``sigma``.
VE_FORMS: dict[str, Callable[[Tensor, Tensor, Tensor], Tensor]] = {
    "x0": lambda out, x_t, sigma: out,
    "noise_skip": lambda out, x_t, sigma: x_t - sigma * out,
}


class _SigmaSchedule(Protocol):
    def sigma(self, t: Tensor) -> Tensor: ...


def ve_sigma(sde: _SigmaSchedule, t: Tensor, like: Tensor) -> Tensor:
    """``sigma(t)`` of shape ``[B]`` broadcast against ``like``."""
    return sde.sigma(t).view(-1, *([1] * (like.dim() - 1)))


def ve_denoise(
    net: Callable[[Tensor, Tensor], Tensor | tuple[Tensor, ...]],
    sde: _SigmaSchedule,
    x_t: Tensor,
    t: Tensor,
    time_scale: float,
    *,
    form: str,
) -> Tensor:
    """``D(x_t, t)`` in ``form`` from ``net(x_t / sqrt(1 + sigma^2), t * time_scale)``."""
    if form not in VE_FORMS:
        raise ValueError(f"form={form!r}; registered: {sorted(VE_FORMS)}.")
    sigma = ve_sigma(sde, t, x_t)
    out = net(x_t / torch.sqrt(1.0 + sigma**2), t * time_scale)
    return VE_FORMS[form](out[0] if isinstance(out, tuple) else out, x_t, sigma)


def ve_score(
    net: Callable[[Tensor, Tensor], Tensor | tuple[Tensor, ...]],
    sde: _SigmaSchedule,
    x: Tensor,
    t: Tensor,
    time_scale: float,
    *,
    form: str,
) -> Tensor:
    """The score ``(D(x, t) - x) / sigma(t)^2``."""
    sigma = ve_sigma(sde, t, x)
    return (ve_denoise(net, sde, x, t, time_scale, form=form) - x) / sigma**2
