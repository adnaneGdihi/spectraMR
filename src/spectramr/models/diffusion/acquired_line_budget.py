"""Count the acceleration R over the phase-encode lines a sample actually acquired.

M4Raw acquires 195 of 256 phase-encode lines (T1/T2) or 198 (FLAIR), and fastMRI
brain a per-volume share; the rest are exact zeros. A line mask that ranks all
256 lines spends part of every rung's budget on lines that hold nothing, so its
realised R over the acquired lines falls short of the declared one (#2160).

The ranking, the per-rung budget and the dynamic-mask line choice are
``spectramr_io.masks`` (``rank_lines``, ``rank_bins``, ``acquired_budget``,
``budget_lines``, ``dynamic_lines``, ``core_budget_defect``); this module keeps the host-side
declarations and the plane layout around them. Equal ranking keys break by lower index first.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from spectramr.infrastructure.physics.sampling.native_spec import masks

__all__ = [
    "LineRanking",
    "acquired_bins_of",
    "check_declared_lines",
    "declared_counts",
    "lines_to_plane",
    "realised_acceleration",
]


@dataclass(frozen=True)
class LineRanking:
    """A full-support cascade, reduced to what the budget needs.

    ``order`` lists line indices best-first ``[N]``; ``kept`` is the number of
    lines each rung keeps at full support ``[T]``; ``core`` marks the ACS core,
    the contiguous run through the centre line at the top rung ``[N]``; ``strict``
    lifts the budget so distinct rungs keep distinct counts (``masks.acquired_budget``).
    """

    order: Tensor
    kept: Tensor
    core: Tensor
    strict: bool

    @property
    def num_lines(self) -> int:
        return int(self.order.shape[0])

    @property
    def native(self) -> tuple[Tensor, Tensor, Tensor]:
        """``(order, kept, core)``, the ranking as ``spectramr_io.masks`` takes it."""
        return self.order, self.kept, self.core

    def on(self, device: torch.device) -> LineRanking:
        """The same ranking with every tensor on ``device``."""
        return LineRanking(
            self.order.to(device), self.kept.to(device), self.core.to(device), self.strict
        )


def realised_acceleration(ranking: LineRanking, n_acquired: list[int]) -> dict[int, list[float]]:
    """Realised ``R_t = n_acquired / b_t`` per rung, keyed by acquired count. Host-side."""
    counts = torch.tensor(sorted(set(n_acquired)), dtype=torch.long)
    table = masks.acquired_budget(
        ranking.kept.cpu(), counts, ranking.num_lines, strict=ranking.strict
    )
    return {
        c: [round(c / max(b, 1), 4) for b in row]
        for c, row in zip(counts.tolist(), table.tolist(), strict=True)
    }


def acquired_bins_of(kspace: Tensor) -> Tensor:
    """``[B, H * W]`` bool: the bins that carry energy in any coil or slice, per sample.

    Axis-free: the support of a family without a line axis. ``kspace`` is ``[B, ..., H, W]``.
    """
    return kspace.detach().abs().flatten(1, -3).sum(1).flatten(1) > 0


def check_declared_lines(
    declared: int | dict[str, int] | str, acquired: Tensor, contrasts: list[str] | None
) -> dict[str, object]:
    """Compare ``data.acquisition.acquired_pe_lines`` with each sample's measured count.

    One host read. ``measured`` only records what was found; an int or a
    per-contrast mapping must match every sample, keyed by the contrast NAME the
    dataset publishes.

    Raises:
        ValueError: a count disagrees, or a per-contrast mapping meets a batch
            without contrast names or with a contrast it does not list.
    """
    counts = [int(c) for c in acquired.sum(-1).tolist()]
    if declared == "measured":
        return {"declared": "measured", "measured": sorted(set(counts))}
    names, expected = declared_counts(declared, len(counts), contrasts)
    wrong = sorted({(n, e, c) for n, e, c in zip(names, expected, counts, strict=True) if e != c})
    if wrong:
        detail = "; ".join(f"{n or 'all'}: declared {e}, measured {c}" for n, e, c in wrong)
        raise ValueError(
            f"data.acquisition.acquired_pe_lines disagrees with the data ({detail}). "
            "Re-measure with scripts/physics/measure_phase_encode_axis.py --arm <yaml> (#2160)."
        )
    return {"declared": declared, "measured": sorted(set(counts))}


def declared_counts(
    declared: int | dict[str, int], rows: int, contrasts: list[str] | None
) -> tuple[list[str | None], list[int]]:
    """``(names, expected)`` per batch row: the declared acquired-line count each row must have.

    Raises:
        ValueError: a per-contrast mapping meets a batch without contrast names or with
            a contrast it does not list.
    """
    if not isinstance(declared, dict):
        return [None] * rows, [int(declared)] * rows
    if not contrasts:
        raise ValueError(
            "data.acquisition.acquired_pe_lines is declared per contrast, but the "
            "batch carries no 'contrast' names to key it by."
        )
    if rows % len(contrasts):
        raise ValueError(f"{len(contrasts)} contrast names cannot label {rows} batch rows.")
    names = [str(c) for c in contrasts for _ in range(rows // len(contrasts))]
    unknown = sorted({n for n in names if n not in declared})
    if unknown:
        raise ValueError(
            f"data.acquisition.acquired_pe_lines lists {sorted(declared)} but the batch "
            f"holds contrast(s) {unknown}."
        )
    return list(names), [int(declared[n]) for n in names]


def lines_to_plane(lines: Tensor, shape: tuple[int, int], line_dim: int | None) -> Tensor:
    """``[B, N]`` kept lines as a ``[B, 1, H, W]`` float mask; ``line_dim=None`` takes bins.

    Without a line axis ``lines`` is ``[B, H * W]`` (:func:`acquired_bins_of`).
    """
    h, w = shape
    if line_dim is None:
        plane = lines.reshape(-1, 1, h, w)
    elif line_dim == -1:
        plane = lines[:, None, None, :].expand(-1, 1, h, w)
    else:
        plane = lines[:, None, :, None].expand(-1, 1, h, w)
    return plane.float()
