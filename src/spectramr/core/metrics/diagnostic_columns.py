"""Training-CSV column names of the windowed generative diagnostics.

One owner for the names that the training-side windows emit
(``infrastructure/training/utils/metric_windows.py``) and the report plotters
read (``reporting/plotters/generative/``). Both column families carry a bounded,
fixed number of columns, so the CSV header can be built before the first step.

Neither prefix contains ``loss`` or ``psnr``: the loss-decomposition figure
stacks every column containing ``loss``, and the progress bar shows every
column containing either word.
"""

from __future__ import annotations

KL_LATENT_PREFIX = "kl_latent_"
#: Per-latent KL is reported as at most this many order statistics.
KL_LATENT_SLOTS = 16

#: Critic accuracy: the mean of (D says real on real) and (D says fake on fake).
D_ACC_COLUMN = "d_acc"
#: Mean critic gradient norm at the WGAN-GP interpolates, as the penalty computes it.
GP_NORM_COLUMN = "gp_norm"

TIMESTEP_SQERR_PREFIX = "per_timestep_sqerr_t"
#: Upper bound on timestep bins; a horizon shorter than this gets one bin per timestep.
TIMESTEP_BINS = 16


def kl_latent_columns() -> tuple[str, ...]:
    """``kl_latent_00`` .. ``kl_latent_15``: rank 0 is the latent with the largest KL."""
    return tuple(f"{KL_LATENT_PREFIX}{rank:02d}" for rank in range(KL_LATENT_SLOTS))


def timestep_bin_count(num_timesteps: int) -> int:
    """Number of bins for a horizon of ``num_timesteps`` timesteps."""
    if num_timesteps <= 0:
        raise ValueError(f"num_timesteps must be positive, got {num_timesteps}")
    return min(num_timesteps, TIMESTEP_BINS)


def timestep_bin_starts(num_timesteps: int) -> tuple[int, ...]:
    """First timestep of each bin; bin ``k`` holds ``t`` with ``t * n // T == k``."""
    n = timestep_bin_count(num_timesteps)
    return tuple((k * num_timesteps + n - 1) // n for k in range(n))


def timestep_columns(num_timesteps: int) -> tuple[str, ...]:
    """One column per bin, named by the bin's first timestep (``per_timestep_sqerr_t00063``)."""
    return tuple(f"{TIMESTEP_SQERR_PREFIX}{t:05d}" for t in timestep_bin_starts(num_timesteps))


def column_index(name: str, prefix: str) -> int | None:
    """The integer suffix of ``name`` after ``prefix``, or ``None`` if it is not that family."""
    if not name.startswith(prefix):
        return None
    suffix = name[len(prefix) :]
    return int(suffix) if suffix.isdigit() else None


__all__ = [
    "D_ACC_COLUMN",
    "GP_NORM_COLUMN",
    "KL_LATENT_PREFIX",
    "KL_LATENT_SLOTS",
    "TIMESTEP_BINS",
    "TIMESTEP_SQERR_PREFIX",
    "column_index",
    "kl_latent_columns",
    "timestep_bin_count",
    "timestep_bin_starts",
    "timestep_columns",
]
