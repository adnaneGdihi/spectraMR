r"""The single-repetition split targets ``r2r`` and ``nullspace_r2r``, owned by the strategy.

The loader serves the measured repetition :math:`y` alone (a one-slot repetition stack) with its
``kspace_scale`` :math:`s`, the coil maps and, for a self-calibrated noise model, the scan's
``noise_covariance``; this module splits it on the device, once per training step and batched.

**Why after normalisation is equal in distribution.** The chain measures :math:`s` on the input
it is given, which is now :math:`y` itself (before this move it was ``input_measured``, the same
:math:`y`), and divides by it. Both splits commute with that division: the null-space split is
linear in :math:`y`, so :math:`\mathrm{split}(y/s)=\mathrm{split}(y)/s` for the same null
direction, and the R2R pair of :math:`y/s` drawn with the factor :math:`L/s` is
:math:`(y+\alpha z,\;y-z/\alpha)/s` with :math:`z\sim\mathcal{CN}(0,\Sigma_n)`. Only the draws
differ from the loader's, so the halves are equal in distribution, not sample for sample.

**Draws.** One device generator per training pass on the run's ``strategy_split`` stream, keyed
on the run seed, the data rank, the loader role (``train``), the pass and the operation, as the
plane keys its own draws (``m4raw.r2r``, ``m4raw.null_direction``). Draws are made in the order
and shapes of :class:`~spectramr.infrastructure.physics.m4raw_noise_sampler.M4RawNoiseSampler`
and :func:`~spectramr.infrastructure.physics.coil_split_r2r.draw_null_direction`, so a generator
in the same state gives those functions' halves. Nothing here reads a value back to the host: a
failed Cholesky, a non-positive whitener or a degenerate null direction raises through
``torch._assert_async``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import (
    as_complex_coils,
    as_interleaved,
    require_complex_maps,
)
from spectramr.infrastructure.physics.coil_split_r2r import (
    VALID_WHITENING,
    check_split_angle,
    null_residual,
    split_halves,
    unit_directions,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.native_linalg import hermitian_eigh

from ..rng_streams import run_plan
from .recorrupted_covariance import _batch_covariance, _raw_covariance_and_scale, _support
from .validation_context import fold_depth, unfold_depth
from .validation_measurement import coil_maps

__all__ = [
    "OPERATIONS",
    "SPLIT_TARGET_MODES",
    "RepetitionSplit",
    "SplitSpec",
    "resolve_split",
]

#: The training targets this module splits, and the draw each one makes.
OPERATIONS: dict[str, str] = {"r2r": "m4raw.r2r", "nullspace_r2r": "m4raw.null_direction"}
SPLIT_TARGET_MODES: frozenset[str] = frozenset(OPERATIONS)
VALID_COVARIANCE_SOURCES: frozenset[str] = frozenset({"committed", "self_calibrated"})
_ROLE = "train"


@dataclass(frozen=True)
class SplitSpec:
    """The arm's split as read from ``config.data``; :meth:`record` is its provenance."""

    target_mode: str
    alpha: float | None
    angle_deg: float | None
    covariance_source: str | None
    whitening: str | None

    def record(self) -> dict[str, Any]:
        return {"owner": "strategy", "role": _ROLE, **self.__dict__}


def resolve_split(data: Any) -> SplitSpec | None:
    """The split ``data.target_mode`` declares, or ``None`` for a target that is not a split.

    Raises:
        ValueError: a split without ``n2n_pairing: ordered`` (the pairing that reads the two
            halves), a non-positive ``r2r_alpha``, a split angle outside (0, 90), or an unknown
            ``r2r_covariance_source`` / ``r2r_whitening``.
    """
    mode = data.target_mode
    if mode not in SPLIT_TARGET_MODES:
        return None
    if data.n2n_pairing != "ordered":
        raise ValueError(
            f"data.target_mode {mode!r} is split by NoiseToNoiseStrategy into the pair "
            f"n2n_pairing 'ordered' reads; got n2n_pairing {data.n2n_pairing!r}."
        )
    if mode == "r2r":
        alpha = float(data.r2r_alpha)
        if not alpha > 0.0:
            raise ValueError(f"R2R alpha must be > 0 (it divides the target), got {alpha}.")
        source = data.r2r_covariance_source
        if source not in VALID_COVARIANCE_SOURCES:
            raise ValueError(
                f"Unknown r2r_covariance_source {source!r}; valid: "
                f"{sorted(VALID_COVARIANCE_SOURCES)}."
            )
        return SplitSpec(mode, alpha, None, source, None)
    angle = float(data.r2r_split_angle_deg)
    check_split_angle(angle)
    whitening = data.r2r_whitening
    if whitening not in VALID_WHITENING:
        raise ValueError(f"Unknown r2r_whitening {whitening!r}; valid: {sorted(VALID_WHITENING)}.")
    return SplitSpec(mode, None, angle, None, whitening)


class RepetitionSplit:
    """Splits a batch of measured repetitions into the ``(input, target)`` halves."""

    def __init__(self, spec: SplitSpec) -> None:
        self.spec = spec
        self._generators: dict[tuple[str, int], torch.Generator] = {}

    @classmethod
    def declared(cls, data: Any) -> RepetitionSplit | None:
        """The split ``data`` declares (:func:`resolve_split`), or ``None``."""
        spec = resolve_split(data)
        return None if spec is None else cls(spec)

    def generator(self, device: torch.device, pass_index: int) -> torch.Generator:
        """This pass's stream on ``device``; a new pass drops the previous pass's stream."""
        key = (str(device), int(pass_index))
        if key not in self._generators:
            self._generators = {k: g for k, g in self._generators.items() if k[1] == key[1]}
            component = f"{OPERATIONS[self.spec.target_mode]}|role={_ROLE}|pass={key[1]}"
            self._generators[key] = run_plan().generator("strategy_split", component, device=device)
        return self._generators[key]

    def split(
        self, measured: torch.Tensor, batch: Any, *, pass_index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``measured`` (``[B, 2C, H, W]`` interleaved, or TorchIO's 5-D) -> the two halves.

        Both halves come back in ``measured``'s layout and dtype, zero outside each sample's
        acquired phase-encode columns.
        """
        x, layout = fold_depth(measured)
        y = as_complex_coils(x, name="measured repetition")
        generator = self.generator(y.device, pass_index)
        if self.spec.target_mode == "r2r":
            first, second = self._r2r(y, batch, generator)
        else:
            first, second = self._nullspace(y, batch, generator)

        def back(z: torch.Tensor) -> torch.Tensor:
            return unfold_depth(as_interleaved(z), layout).to(measured.dtype)

        return back(first), back(second)

    def pair(
        self, stack: torch.Tensor, channels: int, batch: Any, metadata: Any, *, pass_index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``(input, target)`` halves of a one-slot repetition stack (the measured ``y``).

        The batch's ``measured_kspace`` becomes the input half: with ``y`` and the input half
        a model could solve for the target, so nothing downstream may read the unsplit ``y``.
        """
        if stack.shape[1] != channels:
            raise ValueError(
                f"data.target_mode {self.spec.target_mode!r} serves the measured repetition "
                f"alone (a one-slot stack of {channels} channels); got {stack.shape[1]} channels."
            )
        first, second = self.split(stack, batch, pass_index=pass_index)
        old = metadata.get("measured_kspace") if isinstance(metadata, dict) else None
        if isinstance(old, dict):
            metadata["measured_kspace"] = {**old, "data": first}
        elif old is not None:
            metadata["measured_kspace"] = first
        return first, second

    def _r2r(
        self, y: torch.Tensor, batch: Any, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = y.shape
        cov, scale = _raw_covariance_and_scale(batch, self.spec.covariance_source, y)
        chol, info = torch.linalg.cholesky_ex(cov)
        torch._assert_async((info == 0).all(), "the R2R noise covariance is not positive definite")
        chol = chol / scale.reshape(-1, 1, 1).to(torch.float64)
        # Coil-last, real then imaginary: the order M4RawNoiseSampler.sample draws in.
        shape = (b, h, w, c)
        real = torch.randn(shape, generator=generator, device=y.device, dtype=torch.float64)
        imag = torch.randn(shape, generator=generator, device=y.device, dtype=torch.float64)
        white = torch.complex(real, imag).reshape(b, h * w, c) / math.sqrt(2.0)
        z = (white @ chol.transpose(-1, -2)).reshape(b, h, w, c).movedim(-1, 1).to(y.dtype)
        z = z * _support(y)
        alpha = float(self.spec.alpha or 1.0)
        return y + alpha * z, y - z / alpha

    def _whiteners(self, y: torch.Tensor, batch: Any) -> torch.Tensor:
        """``(B, C, C)`` complex128 ``Sigma^{-1/2}`` per sample (the identity under ``none``)."""
        b, c = y.shape[0], y.shape[1]
        if self.spec.whitening == "none":
            eye = torch.eye(c, dtype=torch.complex128, device=y.device)
            return eye.expand(b, c, c)
        cov = _batch_covariance(batch, self.spec.whitening, y)
        cov = (cov + cov.conj().transpose(-2, -1)) / 2
        eigenvalues, vectors = hermitian_eigh(cov)
        torch._assert_async((eigenvalues > 0).all(), "the whitening covariance is not positive")
        inv_sqrt = eigenvalues.rsqrt().to(torch.complex128).unsqueeze(-2)
        return (vectors * inv_sqrt) @ vectors.conj().transpose(-2, -1)

    def _nullspace(
        self, y: torch.Tensor, batch: Any, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        maps, _ = coil_maps(batch, y)
        maps = require_complex_maps(maps, y, metric="nullspace_r2r split").to(torch.complex128)
        w = self._whiteners(y, batch)
        s_hat = unit_directions(maps)
        a = torch.einsum("bij,bjhw->bihw", w, s_hat)
        a_norm = a.abs().pow(2).sum(1, keepdim=True).sqrt()
        s_tilde = a / a_norm
        whitened = torch.einsum("bij,bjhw->bihw", w, ifft2c(y).to(torch.complex128))
        v = self._null_direction(s_tilde, generator)
        m1, m2 = split_halves(whitened, s_tilde, v, math.radians(float(self.spec.angle_deg)))
        residual = torch.einsum(
            "bij,bjhw->bihw", torch.linalg.inv(w), null_residual(whitened, s_tilde, v)
        )
        scale = s_hat / a_norm
        support = _support(y)
        first = fft2c((scale * m1.unsqueeze(1) + residual).to(y.dtype)) * support
        second = fft2c((scale * m2.unsqueeze(1)).to(y.dtype)) * support
        return first, second

    @staticmethod
    def _null_direction(s_tilde: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """``draw_null_direction`` drawn on the device, with its refusal kept on the device."""
        shape = (s_tilde.shape[0], s_tilde.shape[1], 1, 1)
        real = torch.randn(shape, generator=generator, device=s_tilde.device, dtype=torch.float64)
        imag = torch.randn(shape, generator=generator, device=s_tilde.device, dtype=torch.float64)
        g = torch.complex(real, imag).to(s_tilde.dtype)
        v = g - s_tilde * (s_tilde.conj() * g).sum(1, keepdim=True)
        v_norm = v.abs().pow(2).sum(1, keepdim=True).sqrt()
        torch._assert_async(
            (v_norm >= 1e-6).all(),
            "the drawn null direction is parallel to a coil direction at some pixel",
        )
        return v / v_norm
