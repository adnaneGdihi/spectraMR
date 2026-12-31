"""The arm's own fit, tried before the run: its records' scan values and one small solve per distinct
set of them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import torch

from spectramr.data.index.quantitative_index import load_quantitative_manifest
from spectramr.data.index.scan_records import check_scan_values, record_images, record_series
from spectramr.infrastructure.solver_seats.fit_rules import holds_complex
from spectramr.models.generators.classical_recon_arrays import (
    ARRAY_OWNERS,
    SERIES_MAPS,
    arrays_to_collect,
    map_channels,
)
from spectramr.models.generators.classical_recon_axes import axis_owner, serves_images
from spectramr.models.generators.classical_recon_outputs import required_arrays
from spectramr.models.generators.classical_recon_scan import (
    field_strength_conflict,
    scan_values,
    with_scan_parameters,
)
from spectramr.models.generators.classical_recon_thermometry import (
    DRIFT_REFERENCE,
    post_solve_arrays,
)

__all__ = ["RecordScan", "fit_call_defects", "fit_data_defects", "manifest_scans"]

Defects = list[tuple[str, str]]
_SCAN = "data.acquisition_metadata.defaults"


class RecordScan(NamedTuple):
    """The scan values some records state for their own images, how many images each lists, and the
    subjects of those records."""

    batch: Mapping[str, torch.Tensor]
    images: int | None
    subjects: tuple[str, ...]


def fit_data_defects(
    settings: Any,
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    images: int | None,
    where: str = "model.model_kwargs.solver_params",
    drift: int | None = None,
) -> Defects:
    """What the scan values, the records and the library refuse of the arm; see
    :func:`fit_call_defects` for the arguments."""
    scans, out = manifest_scans(settings)
    try:
        conflict = field_strength_conflict(settings)
    except ValueError:
        conflict = None  # a value in another unit, which the call below names
    if conflict:
        out.append((_SCAN, conflict))
    out += _series_width_defects(settings, scans)
    return out + fit_call_defects(settings, meta, params, images, where, drift, scans)


def manifest_scans(settings: Any) -> tuple[list[RecordScan], Defects]:
    """The distinct scans of the manifest's records, and what the records contradict. The data build
    raises on the same; a manifest that is not on this machine is not judged."""
    data = settings.data
    path = getattr(getattr(data, "source", None), "index_path", None)
    if data.dataset_type != "quantitative" or not path or not Path(path).is_file():
        return [], []
    found: dict[Any, list[str]] = {}
    try:
        records = load_quantitative_manifest(path, list(data.quantitative.target_maps))
        check_scan_values(data.acquisition_metadata, records)
        for record in records:
            own = tuple((k, tuple(v)) for k, v in record_series(record).items())
            found.setdefault((own, record_images(record)), []).append(str(record.get("subject_id")))
    except (KeyError, ValueError) as exc:
        return [], [(_SCAN, str(exc))]
    return [
        RecordScan({k: torch.tensor(v) for k, v in own}, images, tuple(names))
        for (own, images), names in found.items()
    ], []


def _series_width_defects(settings: Any, scans: Sequence[RecordScan]) -> Defects:
    """Records whose images do not fill the channels of a map of the whole series."""
    maps, width = list(settings.data.quantitative.target_maps), settings.model.out_channels
    if not SERIES_MAPS & set(maps):
        return []
    return [
        (
            "model.out_channels",
            f"{maps} fill {map_channels(maps, scan.images)} channels for the {scan.images} images of "
            f"{_named(scan)}, and model.out_channels is {width}.",
        )
        for scan in scans
        if scan.images is not None and map_channels(maps, scan.images) != width
    ]


def _named(scan: RecordScan) -> str:
    return f"record {scan.subjects[0]!r} ({len(scan.subjects)} such in all)"


def fit_call_defects(
    settings: Any,
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    images: int | None,
    where: str = "model.model_kwargs.solver_params",
    drift: int | None = None,
    scans: Sequence[RecordScan] = (),
) -> Defects:
    """What the library refuses of the arm's own call: the number of images, the scan parameters
    beside them (one per image, distinct, in range) and the input maps the method does not read.

    One solve of a few constant voxels per scan, so its rules are asked for and not copied. Without
    ``scans``, an arm whose arrays only the records know is not tried. ``images`` is how many the
    solver is handed, ``None`` for as many as the records list or its scan values say; ``drift`` is
    the arm's ``drift_order``.
    """
    method, data = meta["name"], settings.data
    maps = [str(n) for n in data.quantitative.input_maps]
    after = post_solve_arrays(drift)
    read = sorted({*meta["arrays"], *after})
    if unread := [n for n in maps if n not in read]:
        said = f"{method} does not read the input map(s) {unread}; it reads {read}."
        return [("data.quantitative.input_maps", said)]
    if not set(after) <= set(maps):
        said = f"drift_order fits the drift over tissue that is not heated: add {DRIFT_REFERENCE}."
        return [("data.quantitative.input_maps", said)]
    if images is not None and holds_complex(data):
        if images % 2:
            said = (
                f"complex images are two channels each, and in_channels is {images}: make it even."
            )
            return [("model.in_channels", said)]
        images //= 2
    names = [n for n in arrays_to_collect(required_arrays(meta), data) if n not in after]
    owners = {n: owner for n in names if (owner := ARRAY_OWNERS.get(n)) and owner.declared(data)}
    if (
        not meta["voxelwise"]
        or not serves_images(meta, data)
        or not all(axis_owner(axis, meta["input_domain"]) for axis in meta["coupled"])
        or any(n not in owners or owners[n].trial is None for n in names)
    ):
        return []
    named = " / ".join(
        [*(["model.in_channels"] if images else []), where, *(o.key for o in owners.values())]
    )
    out = {}
    for scan in scans or [RecordScan({}, None, ())]:
        if refused := _refusal(meta, params, data, owners, scan, images):
            text = f"{refused} {_named(scan)}:" if scan.batch else refused
            out[f"{text} Check {named}."] = None
    return [(named, text) for text in out]


def _refusal(
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    data: Any,
    owners: Mapping[str, Any],
    scan: RecordScan,
    images: int | None,
) -> str | None:
    """What the library says of one solve of ``scan``, else ``None``."""
    from spectramr_io import solvers

    try:
        arrays = {name: owner.trial(data, scan.batch) for name, owner in owners.items()}
        if any(value is None for value in arrays.values()):
            return None
        stated = [t.numel() for t in arrays.values() if t.ndim == 1]
        count = images or scan.images or max(stated, default=None)
        if count is None:
            return None
        # A voxelwise method does not depend on the size of the plane.
        coils = (1,) if meta["input_domain"] == "coil_images" else ()
        series = torch.ones(1, count, *coils, 4, 4, dtype=torch.complex64)
        params = with_scan_parameters(meta, params, scan_values(data))
        solvers.solve(meta["name"], series, arrays=arrays, **params)
    except (TypeError, ValueError) as exc:
        return str(exc)
    return None
