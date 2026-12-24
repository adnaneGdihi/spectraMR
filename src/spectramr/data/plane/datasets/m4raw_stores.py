"""What the plane's ``M4RawRepetitionDataset`` (``plane/datasets/m4raw.py``) reads from the
owner's stores once per group, at construction.

The three stores are served: coil maps (``coil_maps_root``, the tensor read in Rust, the owner's
file checks once per file in ``plane/datasets/coil_maps.py``), registration shifts
(``nex_shift_root``) and the published ``noise_covariance`` (``noise_covariance_root``), the last
two looked up once per group through the owner's stores. Their errors move from the first item
to construction. With no shift store declared, Rust estimates each group's shifts once and keeps
them in memory for the dataset's life (the owner's estimator, without its on-disk cache). What the owner computes when a declared store misses
(ESPIRiT, the shift estimate) or without a covariance store (the fit) is refused by name.

The cross-contrast route refuses at construction what the owner refuses only at the item (a split
target) or never reads there (``publish_noise_covariance``, ``phase_encode_axis`` under ``rss``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.m4raw.configuration import M4RawConfiguration
from spectramr.data.plane.datasets._refusal import planned


def _planned(what: str) -> NotImplementedError:
    return planned("M4RawRepetitionDataset", "m4raw_dataset.py", what)


def _stored(o: M4RawConfiguration, rec: dict[str, Any]) -> tuple[list, list]:
    """A group's stored ``Sigma_n`` stamp and registration shifts, read through the owner's stores.

    The stores raise their own errors (absent group under ``raise``, a mismatched file or shift
    count) here, at construction; the owner raises them at the group's first item. A group the
    store lacks under ``fit``/``estimate`` is refused by name: that work runs per worker.
    """
    paths = [Path(p) for p in rec["paths"]]
    covariance: list = []
    if o._publishes_noise_covariance():
        stored = o._noise_covariance_store.get(paths[0])
        if stored is None:
            raise _planned(
                f"noise_covariance_missing='fit' for {paths[0].name}, absent from the store"
            )
        covariance.append(("noise_covariance", torch.view_as_real(stored).numpy()))
    return covariance, _stored_shifts(o, paths, "nex_shifts")


def _stored_shifts(o: M4RawConfiguration, paths: list[Path], name: str) -> list:
    """A group's stored registration shifts as the derived value ``name``; with no store declared
    Rust estimates them (once per group), so nothing is passed."""
    if o.nex_registration == "none" or len(paths) < 2 or o._shift_store is None:
        return []
    shifts = o._shift_store.get(paths)
    if shifts is None:
        raise _planned(f"nex_shifts_missing='estimate' for {paths[0].name}, absent from the store")
    return [(name, np.asarray(shifts, dtype=np.float64))]
