"""Derivative-free fitting of a compounded degradation chain to a quality target.

scipy, not CMA-ES: ``scipy>=1.17`` is already a hard dependency and ``cma`` is not,
and ``differential_evolution`` takes the ``[0, 1]^K`` box natively with a seed. Adding
a dependency for this would be gratuitous.

Derivative-free rather than gradient-based because the interesting axes are not
differentiable in theta: line masks, spoke counts and partial-Fourier fractions are
discrete, and those are precisely the axes that dominate a low-field quality gap.

This module fits ATTRIBUTES only; it never sees a header. Voxel geometry is a header
fact to be imposed on the target grid, not a quantity to optimise -- fitting it
against a sharpness proxy would let a blur term absorb a geometry error and still
report a good residual.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import differential_evolution, minimize

from spectramr.core import native_extension
from spectramr.infrastructure.physics.degrade_seam import degrade_chain
from spectramr.infrastructure.physics.mixed_chain import MixedChain, Step
from spectramr.infrastructure.physics.quality_descriptors import measure_attributes

_chain = native_extension.extension_submodule("chain fitting", "degradation_chain")
ChainLink = _chain.ChainLink
DegradationChain = _chain.DegradationChain

__all__ = [
    "DegenerateFitError",
    "FitResult",
    "apply_chain",
    "check_fit",
    "fit_chain",
]

_METHODS = ("differential_evolution", "nelder_mead")


def _native_dtype(x: torch.Tensor) -> torch.Tensor:
    # The chain's native kernels take complex64 or float32 only; the device is kept.
    return x.detach().to(dtype=torch.complex64 if x.is_complex() else torch.float32).contiguous()


def apply_chain(
    chain: DegradationChain | MixedChain, x: torch.Tensor, *, seed: int
) -> torch.Tensor:
    """``chain`` on ``x`` (``(B, C, H, W)``, on ``x``'s device) through the degradation seam."""
    if isinstance(chain, MixedChain):
        return chain.apply(_native_dtype(x), seed=seed)
    return degrade_chain(chain, _native_dtype(x), seed)


class DegenerateFitError(RuntimeError):
    """The fit ran but did not do its job -- the mechanism-fires guard (pitfall #16).

    Distinct from a crash: the optimiser converged, produced numbers, and would have
    emitted a plausible-looking calibration. This is the error that stops a chain
    which moved the image but not toward the target from being written to disk.
    """


@dataclass(frozen=True, slots=True)
class FitResult:
    """A fitted chain plus everything needed to audit the fit."""

    chain: DegradationChain | MixedChain
    achieved: Mapping[str, float]
    target: Mapping[str, float]
    weights: Mapping[str, float]
    residual: float
    initial_residual: float
    gap_closed: float
    n_evals: int
    method: str
    seed: int


def _weighted_residual(
    achieved: Mapping[str, float],
    target: Mapping[str, float],
    weights: Mapping[str, float],
    keys: Sequence[str],
) -> float:
    return float(
        np.sqrt(sum(weights[k] * (float(achieved[k]) - float(target[k])) ** 2 for k in keys))
    )


def _default_weights(target: Mapping[str, float], keys: Sequence[str]) -> dict[str, float]:
    """Reciprocal-square-magnitude weighting, so no attribute dominates by unit scale.

    Tenengrad variance and a noise-colour statistic differ by orders of magnitude; an
    unweighted L2 would optimise whichever happens to be numerically largest and
    ignore the rest.
    """
    return {k: 1.0 / max(abs(float(target[k])), 1e-12) ** 2 for k in keys}


def fit_chain(
    x_hq: torch.Tensor,
    *,
    axes: Sequence[str | Step],
    target: Mapping[str, float],
    attributes: Sequence[str],
    weights: Mapping[str, float] | None = None,
    theta0: Sequence[float] | None = None,
    seed: int = 0,
    max_evals: int = 400,
    method: str = "differential_evolution",
    min_gap_closed: float = 0.5,
    max_residual: float | None = None,
    gate: bool = True,
    requirements: Sequence[str] = (),
) -> FitResult:
    """Fit per-axis severities so ``x_hq``'s attributes match ``target``.

    Args:
        x_hq: clean volume, ``[S, H, W]`` or ``[H, W]``.
        axes: DEGRADATION_REGISTRY axes composing the chain, in application order; a
            learned step among them stays frozen and only the axes are searched.
        target: attribute name -> desired value.
        attributes: the matched attributes (keys of ``target``).
        weights: per-attribute residual weights; defaults to reciprocal-square target.
        theta0: optional warm start in ``[0, 1]^K``; defaults to mid-box.
        min_gap_closed: minimum fraction of the initial gap the fit must close.
        max_residual: absolute ceiling on the final weighted residual, or ``None``.
        gate: apply :func:`check_fit` here; ``False`` leaves it to a caller that
            chooses among several fits.
        requirements: the inputs the caller holds (see ``degrade_seam.chain_requirements``); an
            axis that needs one not listed raises when the chain is built.

    Raises:
        DegenerateFitError: the chain ran but closed less than ``min_gap_closed`` of
            the initial distance, or every theta saturated on a box bound.
    """
    if method not in _METHODS:
        raise ValueError(f"Unknown fit method {method!r}. Valid: {list(_METHODS)}.")

    keys = list(attributes)
    missing = [k for k in keys if k not in target]
    if missing:
        raise ValueError(
            f"target is missing a value for {missing}; every matched attribute needs "
            "a target, or the residual silently ignores it."
        )

    physics = [a for a in axes if isinstance(a, str)]
    if theta0 is not None:
        if len(theta0) != len(physics):
            raise ValueError(f"theta0 length {len(theta0)} does not match the {len(physics)} axes")
        if not all(0.0 <= float(t) <= 1.0 for t in theta0):
            raise ValueError(f"theta0 entries must lie in [0, 1]; got {list(theta0)}")

    w = dict(weights) if weights is not None else _default_weights(target, keys)

    vol = x_hq if x_hq.dim() == 3 else x_hq.unsqueeze(0)
    batched = _native_dtype(vol.unsqueeze(1))
    if len(physics) == len(axes):
        base = DegradationChain([ChainLink(a, 0.5) for a in physics], requirements)
    else:
        base = MixedChain(axes, requirements=requirements)
        base.warm(batched, seed=seed)
    axes = physics

    def _run(chain: DegradationChain | MixedChain, wanted: Sequence[str] = ()) -> torch.Tensor:
        if isinstance(chain, MixedChain):
            return chain.apply(batched, seed=seed).squeeze(1)
        return degrade_chain(chain, batched, seed, requirements=wanted).squeeze(1)

    calls = {"n": 0}

    def _evaluate(thetas: Sequence[float]) -> float:
        calls["n"] += 1
        chain = base.with_thetas([float(t) for t in thetas])
        out = _run(chain, requirements)
        return _weighted_residual(measure_attributes(out, attributes=keys), target, w, keys)

    initial_residual = _weighted_residual(
        measure_attributes(vol.abs(), attributes=keys), target, w, keys
    )

    x0 = (
        np.asarray(theta0, dtype=float)
        if theta0 is not None
        else np.full(len(axes), 0.5, dtype=float)
    )
    bounds = [(0.0, 1.0)] * len(axes)

    if not axes:
        best, method = np.zeros(0), "none"
    elif method == "differential_evolution":
        popsize = 5
        maxiter = max(1, max_evals // max(1, popsize * len(axes)))
        opt = differential_evolution(
            _evaluate,
            bounds=bounds,
            # `rng`, not the legacy `seed` alias: scipy 1.15 introduced `rng` as the
            # canonical spelling and `seed` is retained only for back-compat.
            rng=seed,
            maxiter=maxiter,
            popsize=popsize,
            polish=False,
            x0=x0,
        )
        best = np.asarray(opt.x, dtype=float)
    else:
        opt = minimize(
            _evaluate,
            x0,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxfev": max_evals},
        )
        best = np.asarray(opt.x, dtype=float)

    # Local polish from the global optimum. The objective is deterministic for a
    # fixed seed, so re-evaluating `best` is a fair comparison.
    if axes:
        best_value = _evaluate(best.tolist())
        polished = minimize(
            _evaluate,
            best,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxfev": max(20, max_evals // 4)},
        )
        if float(polished.fun) < best_value:
            best = np.asarray(polished.x, dtype=float)

    fitted = base.with_thetas([float(t) for t in best])
    out = _run(fitted)
    achieved = measure_attributes(out, attributes=keys)
    residual = _weighted_residual(achieved, target, w, keys)

    gap_closed = (
        0.0 if initial_residual <= 0.0 else float(max(0.0, 1.0 - residual / initial_residual))
    )

    result = FitResult(
        chain=fitted,
        achieved=achieved,
        target=dict(target),
        weights=w,
        residual=residual,
        initial_residual=initial_residual,
        gap_closed=gap_closed,
        n_evals=calls["n"],
        method=method,
        seed=seed,
    )
    if gate:
        check_fit(result, min_gap_closed=min_gap_closed, max_residual=max_residual)
    return result


def check_fit(
    result: FitResult, *, min_gap_closed: float, max_residual: float | None
) -> None:
    """Raise :class:`DegenerateFitError` unless ``result`` is an acceptable calibration.

    The one owner of the fit's acceptance gates. A multi-seed caller applies it to the
    seed it keeps, so one bad seed does not abort a fit another seed got right.
    """
    if result.gap_closed < min_gap_closed:
        raise DegenerateFitError(
            f"the fitted chain closed only {result.gap_closed:.1%} of the initial gap "
            f"(residual {result.initial_residual:.4g} -> {result.residual:.4g}), below the "
            f"required {min_gap_closed:.0%}. Either the target is unreachable by "
            "degradation, or the declared axis set "
            f"{[link.axis for link in result.chain.links]} cannot express it."
        )
    if max_residual is not None and result.residual > max_residual:
        # Relative: the weights are 1/target^2, so the residual is a relative error norm.
        raise DegenerateFitError(
            f"the fitted chain's residual {result.residual:.4g} exceeds the absolute "
            f"ceiling {max_residual:.4g}. The gap closed ({result.gap_closed:.1%}) is "
            "relative only, so a fit can halve a large gap and still miss the target."
        )
    thetas = [link.theta for link in result.chain.links]
    if thetas and all(t <= 1e-6 or t >= 1.0 - 1e-6 for t in thetas):
        raise DegenerateFitError(
            f"every fitted theta saturated on a box bound ({thetas}), so the "
            "search found no interior optimum and the chain is not calibrated."
        )
