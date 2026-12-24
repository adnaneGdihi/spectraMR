"""Precomputed self-calibrated ``Sigma_n`` for the M4Raw repetition route (#3117).

``r2r_covariance_source: self_calibrated`` and ``r2r_whitening: self_calibrated`` fit
each group's noise covariance from its coil null space (ESPIRiT on the central
slices of repetition 0). The fit lived in a per-process cache, so every DataLoader
worker repeated it for every group it touched: with four workers the first epoch
paid four fits per group and was bound by them. A store holds the fits once:
``<root>/noise_covariance.json``, keyed by the group (:func:`covariance_key`),
written by ``scripts/precompute_m4raw_noise_covariance.py`` with the same
:func:`~spectramr.data.m4raw.reads.fit_scan_noise_covariance` the loader
falls back to. The file, its header and its lock are ``spectramr_io``'s; a store made with
other settings is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from spectramr.data.m4raw.coil_maps import map_key
from spectramr.infrastructure.physics.native_noise_fit import (
    CovarianceSettingsMismatch,
    noise_fit,
)

__all__ = [
    "SIGMA_FIT_SLICES",
    "VALID_NOISE_COVARIANCE_MISSING",
    "NoiseCovarianceMismatchError",
    "NoiseCovarianceMissingError",
    "NoiseCovarianceStore",
    "covariance_key",
    "read_covariances",
    "write_covariances",
]

#: ``raise`` stops on a group absent from the store; ``fit`` runs the loader's own fit.
VALID_NOISE_COVARIANCE_MISSING: frozenset[str] = frozenset({"raise", "fit"})

#: Central slices the per-scan Sigma_n is fitted on. Sigma_n is a receive-chain
#: property, one slice already offers ~65,000 null-space observations (~1%
#: error), and ESPIRiT costs ~2.3 s per 256x256 slice in a one-thread loader
#: worker -- 42 s for an 18-slice volume, paid per group per epoch because the
#: Queue respawns its workers and their caches with them.
SIGMA_FIT_SLICES: int = 2

_FILENAME = "noise_covariance.json"


class NoiseCovarianceMismatchError(ValueError):
    """The store was fitted with other settings, or on another file, than the loader's."""


class NoiseCovarianceMissingError(KeyError):
    """A group the loader fits has no entry in the store."""


def covariance_key(fitted_file: str | Path) -> str:
    """The store key of a group, from the repetition its ``Sigma_n`` is fitted on."""
    return map_key(Path(fitted_file).stem)


def read_covariances(root: str | Path, support_policy: str) -> dict[str, tuple[str, torch.Tensor]]:
    """``{group key: (fitted file name, Sigma_n)}`` under ``root``; ``{}`` when none was written."""
    try:
        groups = noise_fit.read_covariances(root, support_policy, SIGMA_FIT_SLICES)
    except CovarianceSettingsMismatch as e:
        raise NoiseCovarianceMismatchError(str(e)) from None
    return {k: (f, torch.from_numpy(c.copy())) for k, (f, c) in groups.items()}


def write_covariances(
    root: str | Path, groups: Mapping[str, tuple[str, torch.Tensor]], support_policy: str
) -> Path:
    """Merge ``groups`` into the store under ``root``, published atomically under a lock."""
    return noise_fit.write_covariances(root, groups, support_policy, SIGMA_FIT_SLICES)


class NoiseCovarianceStore:
    """Read side of the store: one lookup per group, loaded once with the dataset."""

    def __init__(self, groups: Mapping[str, tuple[str, torch.Tensor]], missing: str) -> None:
        if missing not in VALID_NOISE_COVARIANCE_MISSING:
            raise ValueError(
                f"[M4Raw] Unknown noise_covariance_missing: {missing!r}. "
                f"Valid: {sorted(VALID_NOISE_COVARIANCE_MISSING)}"
            )
        self._missing = missing
        # One tensor, not one per group: every CPU tensor pickled into a forkserver
        # DataLoader worker costs a file descriptor, and the stdlib sends at most 256.
        self._rows = {key: (name, row) for row, (key, (name, _)) in enumerate(groups.items())}
        self._stack = torch.stack([c for _, c in groups.values()]) if groups else None

    @classmethod
    def declared(cls, root: str | Path, missing: str, support_policy: str) -> NoiseCovarianceStore:
        """The store under ``root``; an empty one is an error, not an empty cache."""
        groups = read_covariances(root, support_policy)
        if not groups:
            raise FileNotFoundError(
                f"[M4Raw] data.noise_covariance_root={str(root)!r} holds no {_FILENAME}; run "
                "scripts/precompute_m4raw_noise_covariance.py --out that directory."
            )
        return cls(groups, missing)

    def get(self, fitted_file: str | Path) -> torch.Tensor | None:
        """The group's ``Sigma_n``, or ``None`` under ``fit`` when it has none; raises under ``raise``."""
        key = covariance_key(fitted_file)
        entry = self._rows.get(key)
        if entry is None:
            if self._missing == "raise":
                raise NoiseCovarianceMissingError(
                    f"[M4Raw] no precomputed Sigma_n for group {key!r}; extend the store with "
                    "scripts/precompute_m4raw_noise_covariance.py or set "
                    "data.noise_covariance_missing: fit."
                )
            return None
        stored_file, row = entry
        if stored_file != Path(fitted_file).name:
            raise NoiseCovarianceMismatchError(
                f"[M4Raw] the store fitted group {key!r} on {stored_file}, the loader fits it "
                f"on {Path(fitted_file).name}."
            )
        return self._stack[row].clone()
