"""One posterior-variance map per held-out test slice (SPEC-LIFECYCLE-001 U7).

The test pass attaches a :class:`VarianceMapWriter` to a diffusion strategy that draws
``validation.sampling.ensemble_samples`` reverse samples; the validation step hands it the
metric-domain members of each rung. Files are named like the slice panels, plus the rung.
Cost: per rung on device for the fold, one host copy per slice.
"""

import shutil
from pathlib import Path
from typing import Any

from torch import Tensor

from spectramr.infrastructure.reporting.ensemble_reducer import variance_map_per_scan
from spectramr.infrastructure.reporting.test_split.slice_writer import _UNSAFE, _cell
from spectramr.infrastructure.training.validation_rows import batch_identifiers

VARIANCE_SUBDIR = "variance_maps"
_ID_KEYS = ("subject_id", "contrast", "file_id", "slice_index")


class VarianceMapWriter:
    """Writes ``<ids>_<rung>_b<batch>_<k>_variance.npy`` for every slice of every observed rung."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.paths: list[Path] = []

    def observe(
        self, members: Tensor, *, batch_data: Any, batch_index: int | None, rung: str
    ) -> None:
        """``members`` is ``[N, B, ...]`` in the domain the metrics grade."""
        n = members.shape[1]
        ids = batch_identifiers(batch_data, n) if batch_data is not None else {}
        for k in range(n):
            stem = "_".join(v for v in (_cell(ids.get(key), k, n) for key in _ID_KEYS) if v)
            name = f"{_UNSAFE.sub('-', stem) or 'batch'}_{rung}_b{batch_index}_{k}"
            self.paths.append(variance_map_per_scan(members[:, k], name, self.out_dir))


def attach_variance_writer(config: Any, strategy: Any, run_out: Path) -> VarianceMapWriter | None:
    """Attach a writer when the arm draws posterior ensembles (``ensemble_samples > 1``)."""
    sampling = getattr(getattr(config, "validation", None), "sampling", None)
    if int(getattr(sampling, "ensemble_samples", 1) or 1) <= 1:
        return None
    shutil.rmtree(run_out / VARIANCE_SUBDIR, ignore_errors=True)
    writer = VarianceMapWriter(run_out / VARIANCE_SUBDIR)
    strategy._test_variance_writer = writer
    return writer
