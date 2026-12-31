"""The change probe on the shared validation path: extra forwards in, pooled sums out.

The model runs on the second repetition (``pred_alt``), on that repetition with the injected change,
and, for the pair metrics, on the mean of the two. The sums are reduced on the device and read by the host
once per batch; the noise covariance reads a few counts more.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.core.metrics.change_probe import ChangeProbe, ChangeProbeSpec, build_probe
from spectramr.core.metrics.change_sensitivity import CHANGE_RULES, PAIR_METRICS
from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved, unit_maps
from spectramr.core.metrics.rep_bv_ops import energy
from spectramr.infrastructure.physics.measurement_corruption import acquired_support
from spectramr.infrastructure.physics.pair_difference import PairDifference, outer_covariance

__all__ = ["change_sums", "wants_change"]


def wants_change(names: tuple[str, ...]) -> bool:
    return any(n in CHANGE_RULES for n in names)


def _squares(key: str, values: torch.Tensor) -> dict[str, torch.Tensor]:
    return {key: values.sum(), 2 * key: values.square().sum()}


@torch.no_grad()
def change_sums(
    names: tuple[str, ...],
    config: Any,
    forward: Callable[[torch.Tensor], torch.Tensor],
    *,
    visits: tuple[torch.Tensor, torch.Tensor],
    outputs: tuple[torch.Tensor, torch.Tensor],
    unread: torch.Tensor,
    maps: torch.Tensor | None,
) -> dict[str, float]:
    """The sums ``change_sensitivity`` reads. ``config`` is ``validation.scoring.change_probe``.

    ``forward`` returns the graded output (projected when the arm projects) in coil k-space;
    ``visits`` are the two visits as loaded and ``outputs`` their graded reconstructions. The change
    is added to the second, on the lines both visits have.
    """
    spec = ChangeProbeSpec(
        config.relative_change, config.blob_sigma_px, config.spacing_px, config.foreground
    )
    first, second = (as_complex_coils(v, name="visit") for v in visits)
    f1, f2 = (as_complex_coils(p, name="prediction") for p in outputs)
    in_first, in_second = (acquired_support(v)[0] for v in (first, second))
    measured = (in_first * in_second).to(first.real.dtype)
    first, second = first * measured, second * measured
    third = as_complex_coils(unread, name="heldout_a")
    probe = build_probe(third, spec)
    changed = probe.inject(second, measured)
    covariance = outer_covariance(first, second, measured)
    full, seen, information = probe.energies(measured, covariance)
    root = information.clamp(min=0.0).sqrt()

    def as_input(z: torch.Tensor) -> torch.Tensor:
        return z if torch.is_complex(visits[1]) else as_interleaved(z)

    def coils(z: torch.Tensor) -> torch.Tensor:
        return as_complex_coils(z, name="prediction")

    null = probe.read((f2 - f1) * probe.bins, full)
    raw = probe.read(second - first, seen)
    response = probe.read((coils(forward(as_input(changed))) - f2) * probe.bins, full)
    out = {
        "n": probe.active.sum(),
        "f": (probe.active / information.clamp(min=1e-20)).sum(),
        **_squares("g", response / spec.relative_change),
        **_squares("d", null),
        **_squares("z", null * root),
        **_squares("r", raw),
        **_squares("y", raw * root),
    }
    if any(n in PAIR_METRICS for n in names):
        out.update(
            _pair_sums(
                config.pair_difference,
                probe,
                visits=(first, second, changed),
                third=third,
                single=f1,
                mean=coils(forward(as_input((first + second) / 2))),
                full=full,
                root=root,
                covariance=covariance,
                measured=measured,
                maps=maps,
            )
        )
    keys = list(out)
    return dict(zip(keys, torch.stack([out[k].double() for k in keys]).tolist(), strict=True))


def _pair_sums(
    pair_config: Any,
    probe: ChangeProbe,
    *,
    visits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    third: torch.Tensor,
    single: torch.Tensor,
    mean: torch.Tensor,
    full: torch.Tensor,
    root: torch.Tensor,
    covariance: torch.Tensor,
    measured: torch.Tensor,
    maps: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    if pair_config is None or maps is None:
        raise ValueError(
            f"{sorted(PAIR_METRICS)} need validation.scoring.change_probe.pair_difference and "
            "coil maps (data.coil_maps_root)."
        )
    solve = PairDifference(pair_config.method, pair_config.params, debias=pair_config.debias)
    unit = unit_maps(maps)[0]
    first, second, changed = visits
    null, moved = solve(
        torch.cat([second - first, changed - first]),
        measured=measured.repeat(2, 1, 1, 1),
        maps=unit.repeat(2, 1, 1, 1),
    ).chunk(2)
    p = probe.read(null * probe.bins, full)
    h = probe.read((moved - null) * probe.bins, full) / probe.spec.relative_change
    noise = (
        probe.bins.sum(dim=(1, 2, 3)) * torch.diagonal(covariance, dim1=-2, dim2=-1).real.sum(-1)
    ).sum()
    return {
        **_squares("p", p),
        **_squares("q", p * root),
        "h": h.sum(),
        "s": energy(third).sum() - noise,
        "e": energy((mean - null / 2 - third) * probe.bins).sum() - noise,
        "k": energy((single - third) * probe.bins).sum() - noise,
    }
