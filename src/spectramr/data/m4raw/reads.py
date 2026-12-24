"""M4Raw k-space reads: one repetition, a NEX group with its unreadable-file census, the header
shape, and the acquired phase-encode support and per-scan ``Sigma_n`` fit read from them."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from spectramr.data.h5_kspace_decode import kspace_to_held_complex
from spectramr.data.io_strategies import read_h5_kspace_native
from spectramr.data.m4raw.noise_covariance_store import SIGMA_FIT_SLICES
from spectramr.data.readers.headers import hdf5_rows

logger = logging.getLogger(__name__)


def _pe_support(kspace: torch.Tensor) -> torch.Tensor:
    """1-D bool over the phase-encode (last) axis: the columns that were acquired.

    Derived from the DATA, not the header: M4Raw ships ~24 % of its phase-encode
    columns as exact zeros (partial phase FOV), and its ``encodingLimits`` report
    a COUNT where ISMRMRD specifies an INCLUSIVE maximum -- measured over all 52
    files on this host, ``kspace_encoding_step_1/maximum`` equals the number of
    sampled columns exactly (195 for T1/T2, 198 for FLAIR). Sampled columns always
    carry noise, so a zero column-sum discriminates them exactly.
    """
    if kspace.dim() < 3:
        raise ValueError(
            f"[M4Raw] a split target needs at least (C, H, W) k-space, got {tuple(kspace.shape)}."
        )
    support = kspace.abs().sum(dim=tuple(range(kspace.dim() - 1))) > 0
    if not bool(support.any()):
        raise ValueError(
            "[M4Raw] found no sampled phase-encode columns in this group (the whole "
            "k-space is zero). Splitting it would train on noise alone."
        )
    return support


def fit_scan_noise_covariance(
    kspace: torch.Tensor, *, support_policy: str = "band"
) -> tuple[torch.Tensor, int]:
    """One repetition's ``Sigma_n`` in raw units, fitted from its own coil null space.

    Fitted on the central :data:`SIGMA_FIT_SLICES` slices over the acquired
    columns (:func:`_pe_support`), corrected for the sampled phase-encode
    fraction (:mod:`~spectramr.infrastructure.physics.scan_coil_calibration`).
    The loader's per-scan fit and the predict path both call this, so a
    deployed self-calibrated arm draws from the matrix it was validated with.

    Returns:
        ``(covariance, slices_fitted)``: ``(C, C)`` complex and the slice count.
    """
    from spectramr.infrastructure.physics.scan_coil_calibration import (
        as_slice_batch,
        fit_scan_covariance,
    )

    support = _pe_support(kspace)
    slices = as_slice_batch(kspace)
    window = sigma_fit_window(slices.shape[0])
    central = slices[window.start : window.stop]
    return fit_scan_covariance(central, support, support_policy=support_policy), int(
        central.shape[0]
    )


def sigma_fit_window(num_slices: int) -> range:
    """The slices of a ``num_slices`` volume that :func:`fit_scan_noise_covariance` fits on.

    Owned here so the slice-level route reads the same central slices from disk
    that the per-group route slices out of a loaded volume.
    """
    lo = max(0, (int(num_slices) - SIGMA_FIT_SLICES) // 2)
    return range(lo, min(int(num_slices), lo + SIGMA_FIT_SLICES))


def load_sigma_fit_slices(path: Path | str, num_slices: int) -> torch.Tensor:
    """The :func:`sigma_fit_window` slices of ``path``, read one slice at a time.

    The slice route's fit input; ``scripts/precompute_m4raw_noise_covariance.py``
    reads through it too, so a stored ``Sigma_n`` is the fit the loader would run.
    """
    return torch.cat([_load_kspace(Path(path), s) for s in sigma_fit_window(num_slices)])


def _require_first_repetition(loaded: Sequence[int], context: str) -> None:
    """Refuse a group whose repetition 0 did not load when the input is fixed at it.

    Without this an unreadable repetition 0 makes ``kspace_reps[0]`` repetition 1, and
    the input silently becomes another acquisition than the one declared.
    """
    if not loaded or loaded[0] != 0:
        raise _SkipSampleError(
            f"[M4Raw] {context}: repetition 0 did not load, so the fixed input "
            "(repetition 0) cannot be served."
        )


class _SkipSampleError(Exception):
    """Raised internally when a sample is unrecoverable (e.g. all rep files corrupt).

    Caught in :meth:`M4RawRepetitionDataset.__getitem__` to transparently
    retry on the next index rather than crashing the DataLoader worker.
    """


def _load_reps_or_skip(
    rep_paths: list[Path],
    context: str,
    slice_index: int | None = None,
    loaded: list[int] | None = None,
) -> list[torch.Tensor]:
    """Load every repetition of a NEX group, or raise ``_SkipSampleError``.

    One helper for both the single-contrast and cross-contrast paths, which had
    drifted: the cross-contrast one raised ``_SkipSampleError`` (the retry protocol
    ``__getitem__`` implements) while the single-contrast one returned ``None``
    for "collate to filter". The collate m4raw actually selects is
    ``ImageCollateStrategy``, which has no ``_filter_none`` -- only
    ``RobustCollateStrategy`` and ``PhysicsCollateStrategy`` do -- so a ``None``
    sample reached it and died as ``TypeError: 'NoneType' object is not
    subscriptable``, naming neither the index nor the file (audit B14).

    Per-rep failures were logged at DEBUG and dropped (B8). That is the more
    expensive half: the target is the AVERAGE of the reps, so losing reps
    quietly lowers the SNR boost from sqrt(N) toward sqrt(1) while the config
    still says NEX denoising. Losses are now a counted WARNING, and the caller
    is handed the realised count so it can refuse the degenerate case.

    Args:
        rep_paths: The repetition files this group promises.
        context: Human-readable identifier for the log/error message.
        slice_index: ``None`` loads whole volumes; an int loads that one slice
            of every repetition (the slice-level route, #1757).
        loaded: when given, receives the ``rep_paths`` index of each returned
            repetition, so a caller can name the file behind ``result[i]``.

    Returns:
        The repetitions that loaded, in manifest order.

    Raises:
        _SkipSampleError: none of them loaded.
        IndexError: ``slice_index`` is outside a repetition's slice range. That
            is an index defect (the record promised a slice the file does not
            have), not an unreadable file, so it is never censused: dropping
            the repetition would serve the rest as a complete average.
    """
    kspace_reps: list[torch.Tensor] = []
    failures: list[str] = []
    for position, path in enumerate(rep_paths):
        try:
            if not path.exists():
                raise FileNotFoundError(f"No such file or directory: '{path}'")
            # The whole volume (the call shape the per-group path has always
            # made) or one slice of it on the slice-level route.
            kspace_reps.append(
                _load_kspace(path) if slice_index is None else _load_kspace(path, slice_index)
            )
            if loaded is not None:
                loaded.append(position)
        except IndexError:
            raise
        except Exception as exc:  # censused below, never silent
            failures.append(f"{path.name}: {type(exc).__name__}: {exc}")

    if failures and kspace_reps:
        logger.warning(
            "[M4Raw] %s: %d of %d repetitions unreadable — the NEX target is an "
            "average of %d, so its SNR boost is sqrt(%d)=%.2f, not sqrt(%d)=%.2f. "
            "Failures: %s",
            context,
            len(failures),
            len(rep_paths),
            len(kspace_reps),
            len(kspace_reps),
            len(kspace_reps) ** 0.5,
            len(rep_paths),
            len(rep_paths) ** 0.5,
            "; ".join(failures),
        )

    if not kspace_reps:
        raise _SkipSampleError(
            f"[M4Raw] {context}: all {len(rep_paths)} repetition files failed to "
            f"load. Failures: {'; '.join(failures)}"
        )
    return kspace_reps


def _load_kspace(path: Path, slice_index: int | None = None) -> torch.Tensor:
    """Load complex k-space tensor from an H5 file.

    Args:
        path: Path to ``.h5`` file.
        slice_index: ``None`` (default) reads the whole volume. An int reads
            that one slice along the leading axis (the slice-level route,
            ``data.slice_level_records``, #1757); the slice axis is kept at
            length 1 so every consumer sees the same ``(S, [C,] H, W)`` layout.

    Returns:
        Complex tensor in the held precision, of shape ``(Slices, [Coils,] H, W)``; ``Slices``
        is 1 when ``slice_index`` was given.

    Raises:
        KeyError: If the H5 file contains no ``kspace`` dataset.
        IndexError: ``slice_index`` is outside the file's slice range.
        ValueError: the store is neither complex nor real with a trailing axis of 2.
    """
    # A slice read drops the indexed axis; it is re-added as a length-1 leading dim.
    raw = read_h5_kspace_native(path, slice_index)
    return kspace_to_held_complex(raw if slice_index is None else raw[None])


def _read_kspace_shape(path: Path | str) -> tuple[int, ...] | None:
    """Return the effective complex k-space shape WITHOUT loading voxels.

    Reads only the HDF5 ``kspace`` dataset header (``.shape`` / ``.dtype``).
    Real storage with a trailing real/imag axis of size 2 (the layout
    :func:`_load_kspace` collapses via ``view_as_complex``) has that axis
    dropped, so the returned shape matches the complex tensor the loader yields:
    H/W are the trailing two axes and the slice/depth axis leads — exactly the
    convention :meth:`queue_guards.filter_patch_compatible_subjects`
    assumes for its no-voxel-load fast path.

    Returns ``None`` on any read error (missing file, no ``kspace`` key,
    unreadable header) so the caller falls back rather than crashes. This is
    the F1 fix for the queue-build host-OOM (the slow filter path materialised
    the whole 39 GB corpus); see ``project_queue_build_oom_patch_filter``.
    """
    try:
        rows = hdf5_rows(Path(path))
    except (OSError, KeyError, ValueError, TypeError):
        return None
    row = next((r for r in rows if r[0] == "kspace" and r[1] == "dataset"), None)
    if row is None:
        return None
    shape = tuple(int(d) for d in row[2])
    is_complex = row[3] is not None and np.issubdtype(row[3], np.complexfloating)
    if not is_complex and shape and shape[-1] == 2:
        shape = shape[:-1]
    return shape if len(shape) >= 2 else None
