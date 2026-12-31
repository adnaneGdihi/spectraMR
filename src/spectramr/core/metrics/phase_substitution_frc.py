r"""Phase substitution: how much repeat agreement beyond the low band needs no data there.

``y1`` and ``y2`` are two repetitions of one slice as the loader serves them (complex coil
k-space) and ``f`` the validation forward. Beyond ``rho_c = 1/4`` (a ring edge and a constant
of the metric; ``rho`` is ``ring_power``'s radius) every bin of each repetition is rotated by a
random phase, independent between bins and repetitions and shared by all coils and rows:

.. math::

    y_i^{sub}(k) = y_i(k)\,e^{i\psi_i(k)} \quad (\rho(k) \ge \rho_c), \qquad y_i(k) \text{ else.}

``|y|``, the zeros and the coil direction are unchanged, but the two substituted inputs share no
**phase** beyond the cut-off, only magnitudes. For ring ``j`` (``mid2``, ``high``, ``outer``), with
:math:`FRC_j(a,b) = \Re\sum\bar a b / \sqrt{\sum|a|^2 \sum|b|^2}` over the acquirable bins,

.. math::

    F_t = FRC_j(f(y_1), f(y_2)), \quad F_n = FRC_j(f(y_1^{sub}), f(y_2^{sub})), \quad
    F_{true} = (F_t - F_n) / (1 - F_n)

(NaN when ``F_n >= 1``). ``F_n > 0`` is agreement from the low band, the sampling support, the
prior and, for a nonlinear reconstruction, the shared magnitudes.

How to read the columns:

* ``F_t`` counts any content the two repeats share, coherent aliasing included, so ``F_true``
  measures support by the data, **not accuracy**.
* Correct extrapolation from the low band counts too, so ``F_n`` cannot tell it from invention
  and **rises** with accuracy in simulation. Directions are nominal: never select on a column.
* Coil maps leak into the first ring beyond the cut-off: compare with a linear baseline.
* ``phase_subst_low_band_shift`` is the relative change of the output below ``rho = 1/8`` under
  substitution. Above 0.05 the model has left its normal regime: do not read the other columns.
* ``_unmeasured`` columns keep only bins the sampling mask did not measure.

The acquirable bins come from ``MetricContext.acquirable``, else from the support of the k-space
target (its values are not read), else from ``y1``; on a masked input ``y1`` cannot tell an
unmeasured line from a never-acquired one, so ``_unmeasured`` raises there.

Values are correlations per batch, averaged over batches (not ratios of pooled sums). The phases
come from the SeedPlan ``validation_draw`` stream (``run.seeds.split`` / ``.validation``), keyed by
the measurement: another slice gets another draw, and the same slice the same one in every pass.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import _measured, shared_acquirable_bins
from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.core.metrics.context import MetricContext, resolve_context
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.ring_power import EDGES, RING_PARTITION, ring_partition
from spectramr.core.seed_lookup import stream_seed
from spectramr.core.seeding import generator_from_seed
from spectramr.core.validation_fingerprint import input_checksum
from spectramr.infrastructure.physics.fft_ops import fft2c

#: Substitution starts at this ring edge (``mid2``, index 2 of ``RING_PARTITION``).
CUTOFF: float = EDGES[1]
_FIRST = RING_PARTITION.index("mid2")
RING_NAMES: tuple[str, ...] = RING_PARTITION[_FIRST:]
NEEDS: tuple[str, ...] = ("reconstructor", "y_kspace", "alt_kspace", "pred_alt")
SHIFT_NAME = "phase_subst_low_band_shift"
#: ``kind -> value from (F_t, F_n)``.
_KINDS: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
    "prior": lambda repeat, prior: prior,
    "repeat": lambda repeat, prior: repeat,
    "true": lambda repeat, prior: torch.where(prior < 1, (repeat - prior) / (1 - prior), math.nan),
}

__all__ = [
    "CUTOFF",
    "PHASE_SUBST_METRICS",
    "RING_NAMES",
    "SHIFT_NAME",
    "ring_correlations",
    "substitute_phase",
]


def _partition(like: Tensor) -> Tensor:
    """``[H, W]`` ring index of every bin of ``like``."""
    height, width = like.shape[-2:]
    return ring_partition(height, width, like.device).view(height, width)


def substitute_phase(y: Tensor, psi: Tensor) -> Tensor:
    """Rotate complex ``y`` ``[B, C, H, W]`` by ``psi`` ``[H, W]`` at ``rho >= CUTOFF``."""
    rotated = y * torch.polar(torch.ones_like(psi), psi)
    return torch.where(_partition(y) >= _FIRST, rotated, y)


def ring_correlations(a: Tensor, b: Tensor, bins: Tensor) -> Tensor:
    """``[3]`` FRC of complex ``[B, C, H, W]`` over ``bins`` ``[B, H, W]``, per ring beyond the cut."""
    terms = torch.stack(
        [(a.conj() * b).real.sum(1), a.abs().square().sum(1), b.abs().square().sum(1)], dim=1
    )
    features = torch.where(bins[:, None], terms, 0.0).sum(dim=0).flatten(1)
    slots = _partition(a).flatten()
    membership = torch.nn.functional.one_hot(slots, len(RING_PARTITION))[:, _FIRST:]
    cross, power_a, power_b = features @ membership.to(features.dtype)
    return cross / (power_a.sqrt() * power_b.sqrt())


def _spectrum(x: Tensor, domain: str | None) -> Tensor:
    if domain not in (None, "kspace", "image"):
        raise ValueError(f"phase_subst_frc reads 'kspace' or 'image' tensors, not {domain!r}.")
    z = _as_complex_image(x)
    return fft2c(z) if domain == "image" else z


def _substituted_outputs(prediction: Tensor, ctx: MetricContext) -> tuple[Tensor, Tensor]:
    """``(f(y1_sub), f(y2_sub))``: the two extra forwards every column of a batch shares."""
    y1, y2, forward = ctx.y_kspace, ctx.alt_kspace, ctx.reconstructor
    assert y1 is not None and y2 is not None and forward is not None
    seed = stream_seed("validation_draw", "phase_subst_frc", int(input_checksum(y1)))
    draw = torch.rand((2, *y1.shape[-2:]), generator=generator_from_seed(seed))
    psi = (2 * math.pi * draw).to(y1.device)
    out1, out2 = (
        forward(as_interleaved(substitute_phase(y, p)).to(y.real.dtype))
        for y, p in zip((y1, y2), psi, strict=True)
    )
    for out in (out1, out2):
        if out.shape != prediction.shape:
            raise ValueError(
                f"phase_subst_frc: the reconstructor returned {tuple(out.shape)} for a "
                f"prediction of {tuple(prediction.shape)}."
            )
    # A host read per validation batch, beside the checksum's: an identical output means the input was not read.
    if torch.equal(out1, prediction) and bool(torch.count_nonzero(prediction)):
        raise ValueError(
            "phase_subst_frc: the output on the phase-substituted input equals the prediction, "
            "so the validation forward ignores the tensor it is handed (it reads the "
            "measurement from the batch context)."
        )
    return out1, out2


def _support(ctx: MetricContext, target: Tensor | None, unmeasured: bool) -> Tensor:
    """``[B, H, W]`` acquirable bins (see the module docstring for the order)."""
    if ctx.acquirable is not None:
        return ctx.acquirable
    if ctx.signal_domain != "image" and target is not None:
        return shared_acquirable_bins(_as_complex_image(target))
    assert ctx.y_kspace is not None
    if unmeasured:
        raise ValueError(
            "phase_subst_frc_*_unmeasured needs a k-space target (or MetricContext.acquirable) "
            "to tell an unmeasured line from a never-acquired one."
        )
    return shared_acquirable_bins(ctx.y_kspace)


class _PhaseSubst:
    """One column of the phase-substitution test (see the module docstring)."""

    metric_name: str = ""
    needs: tuple[str, ...] = NEEDS
    higher_is_better: bool = False

    @property
    def name(self) -> str:
        return self.metric_name

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: object,
    ) -> Tensor:
        ctx = resolve_context(context, kwargs)
        if ctx.alt_kspace is None or ctx.pred_alt is None:
            raise ValueError(
                f"{self.name} needs a second repetition (alt_kspace, pred_alt): set "
                "data.emit_alternate_input: true."
            )
        ctx.require(self.name, *self.needs)
        y1, y2 = ctx.y_kspace, ctx.alt_kspace
        assert y1 is not None
        if y1.shape != y2.shape:
            raise ValueError(
                f"{self.name}: the two repetitions differ in shape, {tuple(y1.shape)} and "
                f"{tuple(y2.shape)}."
            )
        with torch.no_grad():
            outputs = memo(
                "phase_subst_outputs",
                lambda: _substituted_outputs(prediction, ctx),
                prediction,
                y1,
                y2,
            )
            return self._value(prediction, target, ctx, outputs)

    def _value(
        self,
        prediction: Tensor,
        target: Tensor | None,
        ctx: MetricContext,
        outputs: tuple[Tensor, Tensor],
    ) -> Tensor:
        raise NotImplementedError


class _LowBandShift(_PhaseSubst):
    """Relative output change below ``rho = 1/8`` under substitution."""

    def _value(self, prediction, target, ctx, outputs) -> Tensor:
        assert ctx.y_kspace is not None
        low = _partition(ctx.y_kspace) == 0
        before = _spectrum(prediction, ctx.signal_domain)
        moved = torch.where(low, _spectrum(outputs[0], ctx.signal_domain) - before, 0)
        return torch.linalg.vector_norm(moved) / torch.linalg.vector_norm(
            torch.where(low, before, 0)
        )


class _RingColumn(_PhaseSubst):
    """``F_t``, ``F_n`` or ``F_true`` in one ring beyond the cut-off."""

    read: Callable[[Tensor, Tensor], Tensor]
    ring: int = 0
    unmeasured: bool = False

    def _value(self, prediction, target, ctx, outputs) -> Tensor:
        stats = memo(
            f"phase_subst_stats_{self.unmeasured}_{ctx.signal_domain}",
            lambda: self._statistics(prediction, target, ctx, outputs),
            prediction,
            ctx.y_kspace,
            ctx.alt_kspace,
            ctx.pred_alt,
            target,
            ctx.mask,
            ctx.acquirable,
        )
        return self.read(stats[0, self.ring], stats[1, self.ring])

    def _statistics(
        self,
        prediction: Tensor,
        target: Tensor | None,
        ctx: MetricContext,
        outputs: tuple[Tensor, Tensor],
    ) -> Tensor:
        """``[2, 3]``: ``F_t`` then ``F_n`` in the three rings."""
        y1, alt = ctx.y_kspace, ctx.pred_alt
        assert y1 is not None and alt is not None
        bins = _support(ctx, target, self.unmeasured)
        if self.unmeasured:
            assert ctx.mask is not None
            bins = bins & ~_measured(ctx.mask, y1)
        domain = ctx.signal_domain
        return torch.stack(
            [
                ring_correlations(_spectrum(a, domain), _spectrum(b, domain), bins)
                for a, b in ((prediction, alt), outputs)
            ]
        )


def _register(name: str, base: type[_PhaseSubst], direction: str, **attrs: object) -> type:
    attrs |= {"metric_name": name, "higher_is_better": direction == "higher"}
    cls = type(f"PhaseSubst_{name}", (base,), {"__doc__": base.__doc__, **attrs})
    needs = attrs.get("needs", NEEDS)
    register_metric(name, requires_reference=False, needs=needs, direction=direction)(cls)
    return cls


#: ``{name: class}`` of every column.
PHASE_SUBST_METRICS: dict[str, type[_PhaseSubst]] = {
    f"phase_subst_frc_{kind}_{ring}{suffix}": _register(
        f"phase_subst_frc_{kind}_{ring}{suffix}",
        _RingColumn,
        "higher",
        read=staticmethod(read),
        ring=column,
        unmeasured=bool(suffix),
        needs=(*NEEDS, "mask") if suffix else NEEDS,
    )
    for kind, read in _KINDS.items()
    for column, ring in enumerate(RING_NAMES)
    for suffix in ("", "_unmeasured")
}
PHASE_SUBST_METRICS[SHIFT_NAME] = _register(SHIFT_NAME, _LowBandShift, "lower")
