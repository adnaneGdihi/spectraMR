"""Data consistency at off-grid trajectory samples: the one owner (non-negotiable 17).

The grid layers replace measured Cartesian bins; ``fft2c`` has no meaning at an off-grid
sample, so an off-grid acquisition enforces its samples ``y`` through the NUFFT ``A`` and
a per-sample mask ``m`` over the ``N`` trajectory points. Three updates of an image ``x``:

``project`` (:func:`sample_projection`)
    The minimum-norm update closing ``m (A x - y)``: ``(A_m^H W A_m) d = A_m^H W m (y - A x)``
    by conjugate gradients from ``d = 0``, ``W`` the density weights. The Krylov iterates
    stay in the range of ``A_m^H``, so the converged update is the orthogonal projection
    onto ``{A_m x = y}``; the first iterate is the density-compensated adjoint. A fixed
    step count keeps it free of host syncs (non-negotiable 9).
``gradient``
    One Landweber step ``x - (step / ||A^H W A||) A^H W m (A x - y)``, stable below
    ``step: 2`` on every trajectory: torchkbnufft's pair is not unit-gain
    (``||A^H W A|| = 2.2e3`` for a 1024-point spiral onto 32x32). The norm is estimated up to
    11 % too small, so keep ``step`` below 1.7. It belongs to one trajectory and one set of
    density weights: others with as many samples give NaN, because telling them apart on the
    host would cost a sync per step.
``replace``
    Blend in the sample domain, then ``A^H W``. Approximate: ``A A^H W`` is not the identity,
    and on a 128x128 spiral the round trip corrupts the samples by 85% at 54x the cost of
    ``fft2c``/``ifft2c``. Kept because baselines are defined against it.

A prediction that is already ``[B, C, N]`` samples (``is_sample_domain``) needs no transform:
consistency between two sample sets is a masked blend. ``nufft_process_dc`` adapts
``project`` to a cold-diffusion off-grid process whose state is grid k-space
(``dc_method: nufft_sample``). ``torchkbnufft`` is the documented exemption to
non-negotiable 2.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from spectramr.core.seed_lookup import fixed_seed
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.physics.nufft_ops import NUFFTForwardModel

__all__ = [
    "DEFAULT_CG_ITERATIONS",
    "NC_DC_MODES",
    "NonCartesianDataConsistency",
    "align_sample_mask",
    "sample_projection",
]

#: The modes a config may declare on a sample-native arm (``physics.data_consistency.method``).
NC_DC_MODES: frozenset[str] = frozenset({"gradient", "replace"})
#: Every mode the layer runs; ``project`` is reached through ``nufft_sample``, not a config mode.
_LAYER_MODES: frozenset[str] = NC_DC_MODES | {"project"}

#: Conjugate-gradient steps per ``project`` call; each costs one NUFFT pair.
DEFAULT_CG_ITERATIONS = 4

_TINY = 1e-30


def align_sample_mask(mask: Tensor | None, batch: int, num_samples: int) -> Tensor:
    """A per-readout selector as ``[B, 1, N]`` float; ``None`` keeps every sample."""
    if mask is None:
        return torch.ones(batch, 1, num_samples)
    if torch.is_complex(mask):
        mask = mask.real
    mask = mask.float()
    if mask.ndim == 1:
        mask = mask.view(1, 1, -1).expand(batch, 1, -1)
    elif mask.ndim == 2:
        mask = mask.unsqueeze(1)
    elif mask.ndim != 3:
        raise ValueError(
            f"A non-Cartesian sample mask is indexed by readout, so it must be "
            f"[N], [B, N] or [B, 1, N]; got {tuple(mask.shape)}. A [B, 1, H, W] "
            f"grid mask means the caller still thinks this acquisition is Cartesian."
        )
    if mask.shape[-1] != num_samples:
        raise ValueError(
            f"sample mask covers {mask.shape[-1]} readouts but the trajectory has "
            f"{num_samples}. These must agree -- a mask trimmed to a different "
            f"acceleration silently enforces consistency at the wrong samples."
        )
    return mask


def _density(dcf: Tensor | None, batch: int, num_samples: int, device, dtype) -> Tensor:
    """Density weights as ``[B, 1, N]``; absent means uniform."""
    if dcf is None:
        return torch.ones(batch, 1, num_samples, device=device, dtype=dtype)
    dcf = (dcf.real if torch.is_complex(dcf) else dcf).to(device=device, dtype=dtype)
    if dcf.ndim == 1:
        dcf = dcf.view(1, 1, -1).expand(batch, 1, -1)
    elif dcf.ndim == 2:
        dcf = dcf.unsqueeze(1)
    if dcf.shape[-1] != num_samples:
        raise ValueError(f"dcf covers {dcf.shape[-1]} samples, trajectory has {num_samples}.")
    return dcf


def _coil_dot(a: Tensor, b: Tensor) -> Tensor:
    """``Re <a, b>`` per batch row and coil, ``[B, C, 1, 1]``."""
    return (a.conj() * b).sum(dim=(-2, -1), keepdim=True).real


def sample_projection(
    image: Tensor | None,
    samples: Tensor,
    weights: Tensor,
    operator: Any,
    trajectory: Tensor,
    *,
    iterations: int = DEFAULT_CG_ITERATIONS,
    blend: float = 1.0,
) -> Tensor:
    """``image + blend * d``, ``d`` the CG solution of the masked weighted normal equations.

    Args:
        image: complex ``[B, C, H, W]``, or ``None`` to start from zero: the least-squares
            estimate of ``samples`` alone. The first iterate is the density-compensated
            adjoint scaled to minimise the weighted sample residual; the forward NUFFT of a
            zero image is skipped.
        samples: ``y``, complex ``[B, C, N]``.
        weights: real ``[B, N]`` density weights times the retained-sample mask.
        operator: exposes ``forward_project`` / ``adjoint_project`` (``NUFFTForwardModel``).
        trajectory: ``[2, N]`` radians in ``[-pi, pi]``.
        iterations: CG steps; each coil is its own system.
        blend: ``1`` replaces; ``a < 1`` moves a fraction ``a`` (the update is linear).
    """
    w = weights.unsqueeze(1).to(samples.dtype)
    if image is None:
        r = operator.adjoint_project(samples * w, trajectory)
        image = torch.zeros_like(r)
    else:
        r = operator.adjoint_project(
            (samples - operator.forward_project(image, trajectory)) * w, trajectory
        )
    update = torch.zeros_like(image)
    p = r
    rs = _coil_dot(r, r)
    for _ in range(int(iterations)):
        q = operator.adjoint_project(operator.forward_project(p, trajectory) * w, trajectory)
        alpha = rs / _coil_dot(p, q).clamp_min(_TINY)
        update = update + alpha * p
        r = r - alpha * q
        rs_next = _coil_dot(r, r)
        p = r + (rs_next / rs.clamp_min(_TINY)) * p
        rs = rs_next
    return image + blend * update


class NonCartesianDataConsistency(nn.Module):
    """Enforce fidelity at acquired off-grid samples, on an image or on samples.

    Args:
        im_size: image matrix; mode: one of :data:`NC_DC_MODES`.
        step_size: ``gradient`` step in units of the Landweber limit; learned under ``learn_step``.
        lambda_dc: ``replace`` and ``project`` blend; ``1.0`` is hard DC.
        iterations: ``project`` CG steps. grid_size_factor: NUFFT oversampling.
        nufft_backend: the ``data.nufft_backend`` name its NUFFT runs on.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self,
        im_size: tuple[int, int] = (256, 256),
        mode: str = "gradient",
        step_size: float = 1.0,
        lambda_dc: float = 1.0,
        learn_step: bool = True,
        grid_size_factor: float = 2.0,
        iterations: int = DEFAULT_CG_ITERATIONS,
        nufft_backend: str = "native",
    ):
        super().__init__()
        if mode not in _LAYER_MODES:
            raise ValueError(
                f"Unknown non-Cartesian DC mode {mode!r}. Valid: {sorted(_LAYER_MODES)}."
            )
        if not 0.0 <= lambda_dc <= 1.0:
            raise ValueError(f"lambda_dc must be in [0, 1], got {lambda_dc}.")
        self.im_size = tuple(im_size)
        self.mode = mode
        self.lambda_dc = float(lambda_dc)
        self.iterations = int(iterations)
        self.operator = NUFFTForwardModel(
            im_size=self.im_size, grid_size_factor=grid_size_factor, nufft_backend=nufft_backend
        )
        # Shape (1,): FSDP2 refuses scalar parameters; the pre-hook loads old 0-d checkpoints.
        self.step_size = nn.Parameter(torch.tensor([float(step_size)])) if learn_step else None
        if self.step_size is None:
            self.register_buffer("_step_const", torch.tensor(float(step_size)))
        self.register_load_state_dict_pre_hook(_promote_scalar_step)
        # Estimated once per (N, weight rows, device, dtype): 16 NUFFTs and a host sync.
        self._gram_norm: dict[tuple[int, int, str, torch.dtype], float] = {}
        self._gram_of: dict[tuple[int, int, str, torch.dtype], tuple[Tensor, Tensor]] = {}
        # One seed for every copy of a layer (EMA, each rank): the same Gram scale.
        self._power_seed = fixed_seed("power_iteration")

    def _step(self) -> Tensor:
        return self.step_size if self.step_size is not None else self._step_const

    def _normalised_step(self, trajectory: Tensor, weights: Tensor, like: Tensor) -> Tensor:
        """The step over the Gram norm; NaN where the norm is another trajectory's."""
        if weights.stride(0) == 0:  # one set of weights, expanded over the batch
            weights = weights[:1]
        key = (trajectory.shape[-1], weights.shape[0], str(like.device), like.dtype)
        step = self._step() / self._gram_scale(key, trajectory, weights, like)
        seen_trajectory, seen_weights = self._gram_of[key]
        same = (seen_trajectory == trajectory).all() & (seen_weights == weights).all()
        return torch.where(same, step, torch.nan)

    def _gram_scale(self, key: tuple, trajectory: Tensor, weights: Tensor, like: Tensor) -> float:
        """Spectral norm of ``A^H W A`` by a seeded power iteration, cached: the largest over
        the rows of ``weights``."""
        if key in self._gram_norm:
            return self._gram_norm[key]
        self._gram_of[key] = (trajectory.detach().clone(), weights.detach().clone())
        with torch.no_grad():
            generator = generator_from_seed(self._power_seed)
            v = torch.randn(1, 1, *self.im_size, dtype=torch.complex64, generator=generator)
            v = v.to(device=like.device, dtype=like.dtype)
            v = (v / v.abs().norm()).expand(weights.shape[0], -1, -1, -1)
            for _ in range(8):
                av = self.operator.forward_project(v, trajectory)
                v = self.operator.adjoint_project(av * weights, trajectory)
                norm = torch.linalg.vector_norm(v, dim=(1, 2, 3), keepdim=True)
                v = v / norm.clamp_min(_TINY)
            estimate = float(norm.max())
        self._gram_norm[key] = estimate if estimate > 0 else 1.0
        return self._gram_norm[key]

    def forward(
        self,
        image: Tensor,
        measured_samples: Tensor | None,
        trajectory: Tensor | None,
        sample_mask: Tensor | None = None,
        dcf: Tensor | None = None,
        is_sample_domain: bool = False,
    ) -> Tensor:
        """Reconcile a complex ``[B, C, H, W]`` image (or ``[B, C, N]`` samples) with ``y``."""
        if measured_samples is None or trajectory is None:
            raise ValueError(
                "NonCartesianDataConsistency was reached without "
                f"{'measured_samples' if measured_samples is None else 'trajectory'}. "
                "Returning the input unchanged would report a data-consistent "
                "reconstruction that never saw its measurement (pitfall 9); the "
                "batch must carry `measured_kspace`, `trajectory` and `dcf` for "
                "every non-Cartesian arm."
            )
        if not torch.is_complex(image):
            raise ValueError(
                f"The NUFFT needs a complex image; got dtype={image.dtype}. Fold an interleaved "
                "real/imag field with `attention_domains.interleaved_to_complex` before this layer."
            )
        batch, _, num_samples = measured_samples.shape
        mask = align_sample_mask(sample_mask, batch, num_samples).to(image.device)
        weights = _density(dcf, batch, num_samples, image.device, mask.dtype)
        if is_sample_domain:
            if image.dim() != 3 or image.shape[-1] != num_samples:
                raise ValueError(
                    f"is_sample_domain=True expects a [B, C, N] prediction matching "
                    f"the {num_samples}-sample trajectory; got {tuple(image.shape)}."
                )
            if self.mode == "gradient":
                pull = self._step().to(image.dtype) * mask.to(image.dtype)
                return image - pull * (image - measured_samples)
            blended = (1.0 - self.lambda_dc) * image + self.lambda_dc * measured_samples
            return torch.where(mask.bool(), blended, image)
        if self.mode == "project":
            return sample_projection(
                image,
                measured_samples,
                (weights * mask).squeeze(1),
                self.operator,
                trajectory,
                iterations=self.iterations,
                blend=self.lambda_dc,
            )
        predicted = self.operator.forward_project(image, trajectory)
        if self.mode == "gradient":
            residual = (predicted - measured_samples) * mask * weights
            step = self._normalised_step(trajectory, weights, image).to(image.dtype)
            return image - step * self.operator.adjoint_project(residual, trajectory)
        blended = (1.0 - self.lambda_dc) * predicted + self.lambda_dc * measured_samples
        return self.operator.adjoint_project(
            torch.where(mask.bool(), blended, predicted) * weights, trajectory
        )


def _promote_scalar_step(module, state_dict, prefix, *args) -> None:
    """Reshape a 0-d ``step_size`` from a checkpoint saved before it became (1,)."""
    value = state_dict.get(prefix + "step_size")
    if value is not None and value.ndim == 0:
        state_dict[prefix + "step_size"] = value.reshape(1)
