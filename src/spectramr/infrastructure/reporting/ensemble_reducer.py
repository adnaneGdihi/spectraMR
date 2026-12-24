"""Streaming ensemble reducer, its reader and the per-scan variance map (SPEC-LIFECYCLE-001 U6, U7).

Cost class: ``EnsembleReducer.update`` per batch on device with no host sync; the reader once per arm
and ``variance_map_per_scan`` once per scan on the host.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from spectramr.config.schemas.evaluation_protocol import EnsembleSpec
from spectramr.core.metrics.meta_evaluation.paired_comparison import spearman_rho
from spectramr.data.builders.eval_dataset_builder import load_uncertainty_bundle
from spectramr.data.plane.writers.service import WRITER
from spectramr.domain.exceptions import ConfigurationError

RESIDENT_BUDGET_BYTES = 4 * 1024**3  # auto keeps members resident while K * param_bytes fits
VRAM_BUDGET_BYTES = 16 * 1024**3
_NPZ_KEYS = ("predictions", "targets", "uncertainties")


@dataclass(frozen=True)
class ResidencyPlan:
    """How the K members are held and the peak model bytes that implies."""

    mode: Literal["resident", "swap"]
    peak_bytes: int


@dataclass(frozen=True)
class UncertaintyBundle:
    """What ``uncertainty_estimates.npz`` carries: prediction, reference, uncertainty per scan."""

    predictions: Tensor
    targets: Tensor
    uncertainties: Tensor


def plan_residency(spec: EnsembleSpec, k: int, param_bytes: int) -> ResidencyPlan:
    """``auto``: resident iff ``k * param_bytes <= 4 GB``, else one module reloaded per member per batch."""
    if spec.residency not in ("auto", "resident", "swap"):
        raise ConfigurationError(f"unknown ensemble residency {spec.residency!r}")
    if k < 2:
        raise ConfigurationError(f"an ensemble needs k >= 2 members, got {k}")
    resident = k * param_bytes
    mode = spec.residency
    if mode == "auto":
        mode = "resident" if resident <= RESIDENT_BUDGET_BYTES else "swap"
    peak = resident if mode == "resident" else param_bytes
    if peak > VRAM_BUDGET_BYTES:
        raise ConfigurationError(
            f"ensemble {spec.name!r}: residency={mode!r} needs {peak} bytes of members, over the "
            f"{VRAM_BUDGET_BYTES}-byte budget"
        )
    return ResidencyPlan(mode=mode, peak_bytes=peak)


class RunningMoments:
    """Welford running mean and population variance over a stream of same-shape tensors."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: Tensor | None = None
        self._m2: Tensor | None = None

    def push(self, x: Tensor) -> None:
        self.n += 1
        if self.mean is None or self._m2 is None:
            self.mean, self._m2 = x.clone(), torch.zeros_like(x)
            return
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        self._m2 = self._m2 + delta * (x - self.mean)

    @property
    def variance(self) -> Tensor:
        if self._m2 is None:
            raise ConfigurationError("no member has been folded in yet")
        return self._m2 / self.n


class EnsembleReducer:
    """Welford streaming mean and (population) variance over K members; members come from the evaluator's builder."""

    def __init__(self, spec: EnsembleSpec, member_loader: Callable[[int], object], k: int) -> None:
        """``member_loader(i)`` builds member i (rule 26: the evaluator's one model-build owner)."""
        if k < 2:
            raise ConfigurationError(f"an ensemble needs k >= 2 members, got {k}")
        self._spec, self._loader, self._k = spec, member_loader, k
        self._resident: list[object] | None = None
        self.plan: ResidencyPlan | None = None

    @staticmethod
    def _bytes(member: object) -> int:
        params = getattr(member, "parameters", None)
        return sum(p.numel() * p.element_size() for p in params()) if params else 0

    def _members(self) -> Iterable[object]:
        if self._resident is not None:
            return self._resident
        first = self._loader(0)
        self.plan = plan_residency(self._spec, self._k, self._bytes(first))
        if self.plan.mode == "resident":
            self._resident = [first, *(self._loader(i) for i in range(1, self._k))]
            return self._resident
        return self._swapped(first)

    def _swapped(self, first: object) -> Iterable[object]:
        yield first
        for i in range(1, self._k):
            yield self._loader(i)

    def update(self, batch: Tensor) -> tuple[Tensor, Tensor]:
        """Run every member on ``batch`` and fold the outputs into (mean, variance)."""
        moments = RunningMoments()
        with torch.no_grad():
            for member in self._members():
                if hasattr(member, "eval"):
                    member.eval()
                moments.push(member(batch))
        return moments.mean, moments.variance

    def scan_spearman(
        self, variance_per_scan: Iterable[float], error_per_scan: Iterable[float]
    ) -> float:
        """Primary statistic: Spearman rho of variance against error across scans (``spearman_rho``)."""
        return spearman_rho(list(variance_per_scan), list(error_per_scan))


def read_uncertainty_estimates(path: Path) -> UncertaintyBundle:
    """Read the npz of ``predictions``/``targets``/``uncertainties``; a missing or malformed file RAISES ``ConfigurationError``."""
    path = Path(path)
    try:
        bundle = load_uncertainty_bundle(path)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"uncertainty_estimates {path} is unreadable: {exc}") from exc
    if bundle is None:
        raise ConfigurationError(f"uncertainty_estimates {path} is missing or lacks {_NPZ_KEYS}")
    if len({t.shape for t in bundle}) != 1:
        raise ConfigurationError(f"uncertainty_estimates {path}: arrays differ in shape")
    return UncertaintyBundle(*bundle)


def variance_map_per_scan(samples: Tensor, file_id: str, out_dir: Path) -> Path:
    """U7: reduce ``[S, ..., H, W]`` posterior samples (population variance) and write ``<file_id>_variance.npy``."""
    if samples.dim() < 3 or samples.shape[0] < 2:
        raise ConfigurationError(f"need [S>=2, ..., H, W] posterior samples, got {tuple(samples.shape)}")
    if not file_id or Path(file_id).name != file_id:
        raise ConfigurationError(f"file_id {file_id!r} is not a bare file name")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{file_id}_variance.npy"
    WRITER.write_arrays(path, {"data": samples.var(dim=0, unbiased=False).cpu().numpy()})
    return path


def write_uncertainty_estimates(path: Path, bundle: UncertaintyBundle) -> Path:
    """Write the npz ``read_uncertainty_estimates`` reads back; the same three keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(bundle, k).cpu().numpy() for k in _NPZ_KEYS}
    WRITER.write_arrays(path, arrays, compressed=False)
    return path


def variance_error_spearman(bundle: UncertaintyBundle, max_pixels: int = 100_000) -> tuple[float, float]:
    """``(scan_rho, pixel_rho)``: Spearman of uncertainty against absolute error.

    The scan statistic (first axis = scan) is primary; the pixel one uses a strided subsample.
    """
    err = (bundle.predictions - bundle.targets).abs()
    var, n = bundle.uncertainties, err.shape[0]
    scan = spearman_rho(var.reshape(n, -1).mean(1).tolist(), err.reshape(n, -1).mean(1).tolist())
    stride = max(1, err.numel() // max_pixels)
    return scan, spearman_rho(var.flatten()[::stride].tolist(), err.flatten()[::stride].tolist())
