"""``BurgersDataset`` on the plane: the owner's constructor
over a Rust generator (``spectramr_io/.../datasets/burgers.rs``).

Item ``i`` is the owner's: a 1-D Gaussian random field ``u(x, 0)`` (length scale 0.05,
smoothness 4) and the viscous Burgers solution ``u(x, T)`` (pseudo-spectral, 2/3 dealiasing, 500
Heun steps), as ``input``/``target``/``mri`` images ``(1, N, 1, 1)`` and ``file_id``
``<problem>_<split>_<i>``. Item ``i`` has the owner's seed (``pde_sample_seed``: the split root
hashed under the ``data_sample`` stream name, keyed on problem, split and index) and draws from it through a
``rng.Stream`` (Philox), not NumPy's PCG64, so values equal the owner's in distribution; given the
owner's draws the solve agrees within the owner's own one-ulp sensitivity. Python resolves the
precision plan once, at construction (the owner reads it per item). Differences: a resolution past
the explicit-Heun limit ``dt nu (pi N)^2 > 2`` (about 318 at the defaults) raises at construction
and an item whose solution is not finite raises (the owner serves NaN), an index outside
``[-len, len)`` raises ``IndexError`` (the owner generates any index), and a negative index counts
from the end.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.plane._native import native
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.family_options import burgers_options
from spectramr.data.precision import active_precision


class PdeIndex(torch.utils.data.Dataset):
    """``n_samples`` generated items of a Rust PDE family, ``file_id`` ``<prefix>_<i>``;
    ``options`` are the family's derived options (``plane_spec.family_options``)."""

    def __init__(self, family: str, prefix: str, n_samples: int, options: list[tuple[str, Any]]):
        entries = []
        for i in range(int(n_samples)):
            file_id = f"{prefix}_{i}"
            entries.append(("", None, file_id, [], [("file_id", file_id)]))
        self._core = native.DatasetIndex(family, entries, options)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        return self._core.get(idx, ScalarImage, Subject, read_nifti)


class BurgersDataset(PdeIndex):
    """Burgers 1-D operator dataset: ``u(x, 0)`` to ``u(x, T)``, each ``(1, N, 1, 1)``."""

    def __init__(
        self,
        n_samples: int = 1000,
        resolution: int = 128,
        nu: float = 1e-3,
        T: float = 1.0,
        *,
        run_seed: int,
        split: str,
    ) -> None:
        self.n_samples = n_samples
        self.resolution = resolution
        self.nu = nu
        self.T = T
        self.run_seed = run_seed
        self.split = split
        super().__init__(
            "pde_burgers",
            f"burgers_1d_{split}",
            n_samples,
            burgers_options(
                resolution=resolution,
                nu=nu,
                final_time=T,
                run_seed=run_seed,
                split=split,
                precision=active_precision(),
            ),
        )


__all__ = ["BurgersDataset", "PdeIndex"]
