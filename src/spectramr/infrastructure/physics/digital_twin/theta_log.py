"""The realised-theta log and the G1 regime-mass floor (SPEC-LIFECYCLE-001 D10).

Counters are CPU int64 filled with ``torch.bucketize`` and ``bincount`` from the host rows the
sampler already produced: no device work and no host sync.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.digital_twin.theta_prior import ThetaPriorSampler

__all__ = ["THETA_LOG_NAME", "RealisedThetaLog", "ThetaCoverageError"]

#: Per-epoch histograms and regime masses, one JSON line per closed epoch, in the run directory.
THETA_LOG_NAME = "theta_log.jsonl"


class ThetaCoverageError(RuntimeError):
    """A complete epoch left a declared regime with sampled mass below the G1 floor."""

    def __init__(self, axis: str, regime: str, mass: float, floor: float, epoch: int) -> None:
        super().__init__(
            f"epoch {epoch}: {axis}/{regime} sampled mass {mass:.4f} is below the floor {floor:.4f}"
        )
        self.axis, self.regime, self.mass, self.floor, self.epoch = axis, regime, mass, floor, epoch
        self.record: dict[str, Any] | None = None


def _edges(points: list[float], top: float) -> torch.Tensor:
    """Sorted float64 cell boundaries; a boundary at ``top`` is nudged up so ``top`` is inside."""
    edges = torch.tensor(sorted(set(points)), dtype=torch.float64)
    return torch.where(edges == top, torch.nextafter(edges, edges + 1), edges)


class RealisedThetaLog:
    """Per-epoch histograms of the realised theta rows and the per-regime mass check."""

    def __init__(self, sampler: ThetaPriorSampler, *, bins: int = 20, floor: float | None) -> None:
        self.sampler, self.bins, self.floor = sampler, bins, floor
        by_name = {str(axis): prior for axis, prior in sampler.prior.axes.items()}
        self._names = sampler.axis_names
        self._regimes = {name: dict(by_name[name].regimes) for name in self._names}
        self._hist_edges: dict[str, torch.Tensor] = {}
        self._regime_edges: dict[str, torch.Tensor] = {}
        self._regime_bounds: dict[str, list[float]] = {}
        for name in self._names:
            low, high = by_name[name].support
            span = (high - low) or 1.0
            grid = torch.linspace(low, low + span, bins + 1, dtype=torch.float64).tolist()
            self._hist_edges[name] = _edges([low, *grid[1:-1], low + span], low + span)
            bounds = sorted({b for pair in self._regimes[name].values() for b in pair})
            self._regime_bounds[name] = bounds
            self._regime_edges[name] = _edges(bounds, high)
        self._reset()

    def _reset(self) -> None:
        self._n_rows = 0
        self._hist = {
            n: torch.zeros(len(e) + 1, dtype=torch.int64) for n, e in self._hist_edges.items()
        }
        self._cells = {
            n: torch.zeros(len(e) + 1, dtype=torch.int64) for n, e in self._regime_edges.items()
        }

    def observe(self, rows: torch.Tensor) -> None:
        """Count a ``(B, n_axes)`` CPU batch of rows; raises on a CUDA tensor."""
        if getattr(rows, "is_cuda", False):
            raise ValueError("RealisedThetaLog counts CPU rows only; a cuda tensor would sync")
        if rows.dim() != 2 or rows.shape[1] != len(self._names):
            raise ValueError(
                f"theta rows must be (B, {len(self._names)}) in the order {self._names}, "
                f"got {tuple(rows.shape)}"
            )
        rows = rows.double()
        for column, name in enumerate(self._names):
            values = rows[:, column]
            hist, cells = self._hist[name], self._cells[name]
            hist += torch.bincount(
                torch.bucketize(values, self._hist_edges[name], right=True), minlength=len(hist)
            )
            cells += torch.bincount(
                torch.bucketize(values, self._regime_edges[name], right=True), minlength=len(cells)
            )
        self._n_rows += int(rows.shape[0])

    def _regime_counts(self, name: str) -> dict[str, int]:
        bounds, cells = self._regime_bounds[name], self._cells[name]
        # Cell k holds [bounds[k-1], bounds[k]); a regime is the cells between its two bounds.
        return {
            regime: int(cells[bounds.index(lo) + 1 : bounds.index(hi) + 1].sum())
            for regime, (lo, hi) in self._regimes[name].items()
        }

    def close_epoch(self, epoch: int, *, complete: bool) -> dict[str, Any]:
        """Histograms and regime masses of ``epoch``, then reset the counters.

        A complete epoch with a regime below ``floor`` raises ``ThetaCoverageError``; an
        incomplete one (the first after a resume, or a run cut short) is stamped ``partial``
        and not judged. Host-side, once per epoch.
        """
        n_rows = self._n_rows
        axes: dict[str, Any] = {}
        starved: tuple[str, str, float] | None = None
        for name in self._names:
            regimes = {}
            for regime, count in self._regime_counts(name).items():
                mass = count / n_rows if n_rows else None
                regimes[regime] = {"count": count, "mass": mass}
                if (
                    starved is None
                    and mass is not None
                    and self.floor is not None
                    and mass < self.floor
                ):
                    starved = (name, regime, mass)
            axes[name] = {
                "edges": self._hist_edges[name].tolist(),
                # Bins 0 and -1 hold the draws below and above the declared support.
                "counts": self._hist[name].tolist(),
                "regimes": regimes,
            }
        self._reset()
        record = {"epoch": epoch, "partial": not complete, "n_rows": n_rows, "axes": axes}
        if complete and starved is not None:
            error = ThetaCoverageError(*starved, float(self.floor), epoch)  # type: ignore[arg-type]
            # The epoch that stops the run is the one its reader needs most.
            error.record = record
            raise error
        return record
