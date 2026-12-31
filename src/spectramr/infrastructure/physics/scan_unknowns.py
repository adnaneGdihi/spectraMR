"""What :func:`~spectramr.infrastructure.physics.scan_fit.fit_scans` can estimate from k-space: a table of
unknowns, each a few numbers of order 1 (its value over the size to expect) and what they do to a scan."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import torch
from spectramr_io.scanner_fields import HARMONICS, positions

from spectramr.infrastructure.physics.differentiable_scan import Faults, Readouts, Slice

__all__ = [
    "B0_TERMS",
    "B1_TERMS",
    "RADIUS_MM",
    "UNKNOWNS",
    "ScanState",
    "Unknown",
    "b0_shapes",
    "b1_shapes",
]

#: The solid harmonics of ``scanners.*.b0_harmonics`` that differ from each other in the slice z = 0.
B0_TERMS = ("1", "x", "y", "xy", "x2-y2", "z2")
B1_TERMS = ("1", "x", "y", "r2")
#: Where the harmonics have the value stated: ``scanners.*.b0_radius_mm`` by default.
RADIUS_MM = 100.0


@dataclass(frozen=True)
class ScanState:
    """One scan as the fit sees it: what is known, replaced by what the unknowns say."""

    one: Slice
    reads: Readouts
    matrix: tuple[int, int]
    faults: Faults = field(default_factory=Faults)


@dataclass(frozen=True)
class Unknown:
    """``size``: the values to expect (one standard deviation), in ``unit`` (one, or one a name); a value within a small part of
    it after the fit is known from the data. ``shared``: the same for every scan of the session.
    ``count`` gives how many numbers it has for a scan, ``apply`` puts them into one, and ``fits`` says whether a
    scan has it at all."""

    size: tuple[float, ...]
    unit: str | tuple[str, ...]
    shared: bool
    apply: Callable[[ScanState, torch.Tensor], ScanState]
    names: tuple[str, ...] = ()
    per_group: bool = False
    fits: Callable[[Readouts], bool] = lambda reads: True

    def count(self, groups: int) -> int:
        """Numbers of a scan whose lines are in ``groups`` groups."""
        return len(self.size) * (groups if self.per_group else 1)


def _where(s: ScanState) -> torch.Tensor:
    return positions(s.one.pd.shape, s.matrix, s.one.fov_mm, device=s.one.pd.device).to(s.one.pd)


def b0_shapes(s: ScanState) -> torch.Tensor:
    """``[len(B0_TERMS), H, W]``."""
    x, y, z = _where(s) / RADIUS_MM
    return torch.stack([HARMONICS[name](x, y, z) for name in B0_TERMS])


def b1_shapes(s: ScanState) -> torch.Tensor:
    """``[len(B1_TERMS), H, W]``."""
    x, y, _ = _where(s) / RADIUS_MM
    return torch.stack([torch.ones_like(x), x, y, x.square() + y.square()])


def _b0(s: ScanState, v: torch.Tensor) -> ScanState:
    field = s.one.b0_hz + torch.einsum("k,khw->hw", v, b0_shapes(s))
    return replace(s, one=replace(s.one, b0_hz=field))


def _b1(s: ScanState, v: torch.Tensor) -> ScanState:
    field = s.one.b1 * (1.0 + torch.einsum("k,khw->hw", v, b1_shapes(s)))
    return replace(s, one=replace(s.one, b1=field))


def _fault(s: ScanState, **given: torch.Tensor) -> ScanState:
    return replace(s, faults=replace(s.faults, **given))


def _drift(s: ScanState, v: torch.Tensor) -> ScanState:
    # Zero at the first line, where a constant offset belongs to b0.
    first, last = s.reads.span
    at = (s.reads.start - first) / max(last - first, 1e-9)
    return _fault(s, drift_hz=v[0] * at + v[1] * at.square())


def _poses(s: ScanState, v: torch.Tensor) -> ScanState:
    return _fault(s, poses=v.view(-1, 3))


def _setting(name: str) -> Callable[[ScanState, torch.Tensor], ScanState]:
    """The logarithm of the change of a setting."""

    def apply(s: ScanState, v: torch.Tensor) -> ScanState:
        now = s.reads.echo_time if name == "te" else s.reads.timing[name]
        return replace(s, reads=s.reads.with_settings(**{name: now * torch.exp(v[0])}))

    return apply


def _no_train(reads: Readouts) -> bool:
    return not reads.timing["train"]


def _inverted(reads: Readouts) -> bool:
    return bool(reads.timing.get("ti"))


UNKNOWNS: dict[str, Unknown] = {
    "b0": Unknown((30.0,) * 6, "Hz", True, _b0, B0_TERMS),
    "b1": Unknown((0.1,) * 4, "1", True, _b1, B1_TERMS),
    "gradient_delay": Unknown((3.0,), "us", True, lambda s, v: _fault(s, delay_us=v[0]), ("x",)),
    "gradient_scale": Unknown(
        (0.01,) * 2, "1", True, lambda s, v: _fault(s, gradient_scale=v), ("x", "y")
    ),
    "drift": Unknown((10.0,) * 2, "Hz", False, _drift, ("linear", "quadratic")),
    # The place of the patient in each group of lines, from where the maps have it.
    "motion": Unknown((2.0, 2.0, 2.0), ("mm", "mm", "degrees"), False, _poses, ("x", "y", "turn"), True),
    "tr": Unknown((0.2,), "log", False, _setting("tr"), ("log",)),
    "te": Unknown((0.2,), "log", False, _setting("te"), ("log",), fits=_no_train),
    "ti": Unknown((0.2,), "log", False, _setting("ti"), ("log",), fits=_inverted),
    "flip": Unknown((0.2,), "log", False, _setting("flip"), ("log",)),
}  # fmt: skip
