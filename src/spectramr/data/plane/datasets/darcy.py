"""``DarcyDataset`` and ``make_pde_dataset`` on the plane: the owner's constructor and factory over a Rust generator (``spectramr_io/.../datasets/darcy.rs``).

Item ``i`` is the owner's: a 2-D Gaussian random field ``a`` (smoothness 4) as the
log-permeability and the solution ``u`` of ``-div(exp(a) grad u) = f_const`` with zero Dirichlet
boundary (five-point stencil), as ``input``/``target``/``mri`` images ``(1, N, N, 1)`` and
``file_id``. The solve is a band Cholesky where the owner calls SuperLU; given the owner's field
the two agree within the owner's own one-ulp sensitivity. Draws, precision and index handling as
:mod:`spectramr.data.plane.datasets.burgers`.
"""

from __future__ import annotations

from typing import Literal

from spectramr.data.plane.datasets.burgers import BurgersDataset, PdeIndex
from spectramr.data.plane_spec.family_options import darcy_options
from spectramr.data.precision import active_precision


class DarcyDataset(PdeIndex):
    """Darcy 2-D operator dataset: ``log a`` to ``u``, each ``(1, N, N, 1)``."""

    def __init__(
        self,
        n_samples: int = 200,
        resolution: int = 32,
        f_const: float = 1.0,
        length_scale: float = 0.2,
        *,
        run_seed: int,
        split: str,
    ) -> None:
        self.n_samples = n_samples
        self.resolution = resolution
        self.f_const = f_const
        self.length_scale = length_scale
        self.run_seed = run_seed
        self.split = split
        super().__init__(
            "pde_darcy",
            f"darcy_2d_{split}",
            n_samples,
            darcy_options(
                resolution=resolution,
                length_scale=length_scale,
                f_const=f_const,
                run_seed=run_seed,
                split=split,
                precision=active_precision(),
            ),
        )


def make_pde_dataset(
    problem: Literal["burgers_1d", "darcy_2d"],
    n_samples: int,
    resolution: int,
    *,
    run_seed: int,
    split: str,
    **problem_kwargs,
) -> PdeIndex:
    """The owner's factory: ``problem`` selects the PDE, ``problem_kwargs`` go to its dataset."""
    seeds = {"run_seed": run_seed, "split": split}
    if problem == "burgers_1d":
        return BurgersDataset(n_samples=n_samples, resolution=resolution, **seeds, **problem_kwargs)
    if problem == "darcy_2d":
        return DarcyDataset(n_samples=n_samples, resolution=resolution, **seeds, **problem_kwargs)
    raise ValueError(f"Unknown PDE problem {problem!r}. Available: burgers_1d, darcy_2d.")


__all__ = ["DarcyDataset", "make_pde_dataset"]
