"""Route -> the Rust dataset source that serves it: a kind, and the option that picks its member.

The plane shells and the plan builder read this module and nothing else. A kind that serves
several readers (``volume``, ``m4raw_group``) is always sent with its picking option, since
``spectramr_io`` refuses the old per-reader source names by name.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple


class PlaneSource(NamedTuple):
    """A Rust dataset kind and the ``(option, value)`` pair that picks its member (none for a
    one-family kind)."""

    kind: str
    pick: tuple[tuple[str, str], ...] = ()

    def options(self, options: Iterable[tuple[str, Any]]) -> list[tuple[str, Any]]:
        """``options`` behind the picking option, as ``DatasetIndex`` and the plan take them."""
        return [*self.pick, *options]


def _volume(layout: str) -> PlaneSource:
    return PlaneSource("volume", (("layout", layout),))


def _m4raw_group(group: str) -> PlaneSource:
    return PlaneSource("m4raw_group", (("group", group),))


#: Route (``data.dataset_type`` after ``route_for``) -> the source its plane shell builds. A route
#: not listed has no plane shell yet, or derives its source with its options (``SPLIT_FAMILIES``).
PLANE_SOURCES: dict[str, PlaneSource] = {
    "kspace": PlaneSource("universal_fastmri_h5"),
    "nifti": _volume("universal"),
    "nifti_paired": _volume("universal"),
    "dicom": PlaneSource("dicom_series"),
    "npy_slice": PlaneSource("slice_npy"),
    "m4raw": _m4raw_group("repetitions"),
    "m4raw_triplet": _m4raw_group("contrasts"),
    "cine": _volume("frames"),
    "contrast_aware_paired": _volume("contrast"),
    "quantitative": _volume("maps"),
    "preprocessed": PlaneSource("preprocessed"),
    # The family that reads one input, one target and one set of coil maps per record.
    "noncartesian_samples": PlaneSource("preprocessed"),
    # The shell reads every array its record names through ``data.readers`` and builds no index; the
    # plan names the family that serves files as they are.
    "solver_items": PlaneSource("preprocessed"),
    "bids_paired": _volume("images"),
    "png_paired": PlaneSource("png_paired"),
    "field_ref": _volume("images"),
    "oracle_bssfp": _volume("bssfp"),
    "fmri": _volume("series"),
}

#: ``m4raw_triplet`` with ``data.m4raw_triplet.raw_repetition_root`` set.
RAW_REPETITION_TRIPLETS = _m4raw_group("repetitions_x_contrasts")
#: The training side of ``contrast_aware_paired`` under ``data.pairing.unpaired_training``.
UNPAIRED_TRAINING = _volume("unpaired")
#: Sources no route selects; their shells are constructed directly.
FMRI_VOLUMES = _volume("fmri")
MERGED_KSPACE = _m4raw_group("merged")
