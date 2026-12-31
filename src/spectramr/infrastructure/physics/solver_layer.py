"""A library solver as an operator of the network: ``solver_layer(method)(kspace, image, ...)``.

The mathematics of the gradient is in ``solver_adjoint``. A solve that ends after too few iterations
has a wrong gradient: above :data:`REFUSE_ABOVE` the first call raises, above :data:`WARN_ABOVE` the
layer warns.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.core.compile_fences import dynamo_disable
from spectramr.core.fp32_precision import autocast_off
from spectramr.core.native_extension import refuse_unknown_parameters, solver_row
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.solver_adjoint import Problem, Solve, truncation_error
from spectramr.infrastructure.physics.solver_positions import solver_facts

__all__ = [
    "REFUSE_ABOVE",
    "WARN_ABOVE",
    "MuSpec",
    "SolverLayer",
    "solver_layer",
]

logger = logging.getLogger(__name__)

#: The estimate is for the image's gradient, measured at most 1.3 times above it; that of ``log mu``
#: was up to 20 times less exact than the image's. A relative error below 1 still descends.
REFUSE_ABOVE = 0.5
WARN_ABOVE = 0.1


@dataclass(frozen=True)
class MuSpec:
    """The weight ``mu`` of ``mu/2 |x - image|^2``: its start, and whether it is trained."""

    init: float
    learnable: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(self.init) and self.init > 0):
            raise ConfigurationError(f"mu.init must be a finite number > 0, got {self.init!r}.")


class SolverLayer(nn.Module):
    """``layer(kspace, image, mask=, maps=, arrays=)`` returns the complex image.

    Build it with :func:`solver_layer`. The only parameter is ``log_mu``, and only when ``mu`` is
    learnable. A solver whose image has no exact gradient runs forward only and raises when an
    input asks for one.
    """

    IS_PHYSICS_MODULE: ClassVar[bool] = True
    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"
    #: Decay on ``log mu`` would pull ``mu`` towards 1 (``training.weight_decay_exclusion``).
    never_weight_decay: ClassVar[frozenset[str]] = frozenset({"log_mu"})

    def __init__(
        self, method: str, params: Mapping[str, Any] | None = None, mu: MuSpec | None = None
    ) -> None:
        super().__init__()
        meta = _row(method)
        self.method = method
        self.params = _checked(meta, params or {}, mu)
        self.accepts = frozenset((*meta["required"], *meta["optional"]))
        self.differentiable = solver_facts(meta).differentiable
        self.cartesian_sense = meta["operator"] == "sense_cartesian"
        self._map_dims = 1 if meta["trajectory"] == "cartesian" else 2
        self._sweeps = meta["algorithm"] == "kaczmarz"
        #: ``mu`` over the bound of ``|A|^2`` per unit of the parameter ``mu``, read once.
        self._relative: float | None = None
        self._warned = 0
        self._said: set[tuple[Any, ...]] = set()
        self.log_mu: nn.Parameter | None = None
        if mu is not None and mu.learnable:
            if not self.differentiable:
                raise ConfigurationError(f"{method} has no gradient, so its mu cannot be learned.")
            # Shape (1,): FSDP2 refuses scalar parameters.
            self.log_mu = nn.Parameter(torch.tensor([math.log(mu.init)]))

    def stated_error(self) -> float | None:
        """The gradient's error at the starting ``mu``, read off the parameters before any solve;
        ``None`` where only the data can say it (no gradient, or an absolute weight)."""
        if not self.differentiable or self.params.get("lambda_scale", "relative") != "relative":
            return None
        mu = self.params["mu"]
        return None if mu == 0 else truncation_error(mu, self.params, self._sweeps)

    def truncation_advice(self, error: float, mu: float) -> str:
        """What a solve this short does, and the two parameters that change it."""
        return (
            f"{self.method}: with max_iter={self.params['max_iter']} and mu={mu:.3g} the gradient "
            f"can be wrong by {error:.0%}. Raise max_iter or mu."
        )

    def extra_repr(self) -> str:
        """The method and its parameters."""
        learned = ", mu learned" if self.log_mu is not None else ""
        return f"{self.method}, {self.params}{learned}"

    @dynamo_disable
    def forward(
        self,
        kspace: torch.Tensor,
        image: torch.Tensor | None = None,
        *,
        mask: torch.Tensor | None = None,
        maps: torch.Tensor | None = None,
        arrays: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Solve one batch: ``(B, [E,] C, H, W)`` k-space to a ``(B, [E,] H, W)`` complex image.

        ``kspace`` is centred and orthonormal, as ``fft2c`` makes it, or ``(B, C, M)`` samples off
        the grid. ``maps`` are ``(B, C, H, W)``; with one dim more, ``(B, S, C, H, W)``, they are
        ``S`` sets and the image is ``(B, S, H, W)``. Complex tensors only: a layout of real
        channels is the caller's to state. ``arrays`` are the method's own, and ``weights``.
        """
        arrays = dict(arrays or {})
        self._refuse_gradients(kspace, image, {"mask": mask, "maps": maps, **arrays})
        kspace = _single("kspace", kspace)
        image = None if image is None else _single("image", image)
        maps = None if maps is None else _single("maps", maps)
        params = self.params
        if self.log_mu is not None:
            # The library takes a number. It copies the mask to the host in every call as well, so
            # this read does not add a wait of its own.
            params = {**params, "mu": self.log_mu.detach().exp().item()}
        if image is not None:
            if "x_ref" not in self.accepts:
                raise ValueError(f"{self.method} takes no reference image; call it without one.")
            if params.get("mu") == 0:
                raise ValueError(f"{self.method}: with mu = 0 the network's image has no weight.")
        problem = Problem(
            self.method,
            params,
            starts="x_init" in self.accepts,
            map_sets=maps is not None and maps.dim() - kspace.dim() == self._map_dims,
            names=tuple(arrays),
            said=self._said,
        )
        with autocast_off(kspace):
            out = Solve.apply(problem, self.log_mu, image, kspace, mask, maps, *arrays.values())
        if out.requires_grad:
            self._check_truncation(problem)
        return out

    def _check_truncation(self, problem: Problem) -> None:
        """Refuse or report a solve too short for its gradient, from the numbers of the solve."""
        mu, first = problem.params["mu"], self._relative is None
        if self._relative is None:
            weight, bound = problem.info["lambda_absolute"], problem.info["lipschitz"]
            ratio = torch.where(bound > 0, weight / bound, torch.inf).min().item() / mu
            if not math.isfinite(ratio):
                return  # no item with a signal yet
            self._relative = ratio
        error = truncation_error(mu * self._relative, problem.params, self._sweeps)
        level = (error > WARN_ABOVE) + (error > REFUSE_ABOVE)
        advice = self.truncation_advice(error, mu)
        if level == 2 and first:
            raise RuntimeError(advice)
        if level > self._warned:  # a learned mu may drift; that does not end a run
            self._warned = level
            logger.warning("%s", advice)

    def _refuse_gradients(
        self,
        kspace: torch.Tensor,
        image: torch.Tensor | None,
        fixed: Mapping[str, torch.Tensor | None],
    ) -> None:
        """Raise where a gradient is asked for that the solver does not have."""
        if not torch.is_grad_enabled():
            return
        for what, t in fixed.items():
            if t is not None and t.requires_grad:
                raise RuntimeError(f"{self.method} has no gradient for {what}; detach it.")
        if not self.differentiable:
            for what, t in (("kspace", kspace), ("image", image)):
                if t is not None and t.requires_grad:
                    raise RuntimeError(
                        f"{self.method} has no exact gradient, and its {what} requires one. Run it "
                        "on a detached tensor before the network, or use a linear solver."
                    )
            return
        maps = fixed["maps"]
        sets = maps is not None and maps.dim() > kspace.dim()
        if kspace.requires_grad and (sets or not self.cartesian_sense):
            raise RuntimeError(
                f"{self.method} has a gradient for kspace only on a Cartesian grid with one set of "
                "maps; detach it."
            )


def _row(method: str) -> dict[str, Any]:
    try:
        meta = solver_row(method)
    except ValueError as exc:
        raise ConfigurationError(f"unknown solver {exc}") from exc
    outputs = [name for name, _, _ in meta["outputs"]]
    if meta["denoiser"] or "image" not in outputs:
        raise ConfigurationError(f"{method} returns {outputs}, not one image from one call.")
    return meta


def _checked(
    meta: Mapping[str, Any], params: Mapping[str, Any], mu: MuSpec | None
) -> dict[str, Any]:
    """``params`` with ``mu`` in place, each one of the row's; the values are checked by the solve."""
    table, name = meta["parameters"], meta["name"]
    try:
        refuse_unknown_parameters(meta, params)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    if mu is not None:
        if "mu" not in table:
            raise ConfigurationError(f"{name} has no weight mu.")
        if "mu" in params:
            raise ConfigurationError(f"{name}: mu is given twice, in params and as mu.")
        params = {**params, "mu": float(mu.init)}
    if missing := sorted(k for k, v in table.items() if v.get("required") and k not in params):
        raise ConfigurationError(f"{name}: parameter(s) {missing} must be set.")
    return {
        **{k: table[k]["default"] for k in ("mu", "max_iter") if "default" in table.get(k, {})},
        **params,
    }


def _single(what: str, t: torch.Tensor) -> torch.Tensor:
    """``t`` as complex64: half precision is lifted, anything else is refused."""
    if t.dtype == torch.complex64:
        return t
    if t.dtype == torch.complex32:
        return t.to(torch.complex64)
    raise TypeError(f"the solver layer takes complex64 tensors, and {what} is {t.dtype}.")


def solver_layer(
    method: str, *, params: Mapping[str, Any] | None = None, mu: MuSpec | None = None
) -> SolverLayer:
    """The layer that runs ``spectramr_io`` solver ``method`` with ``params``."""
    return SolverLayer(method, params, mu)
