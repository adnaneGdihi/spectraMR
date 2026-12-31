"""What ``spectramr_io`` is asked of ``data.scanner_twin.item: saturation`` when a config is loaded:
nothing is solved or played, and whatever the library would refuse later is raised here."""

from __future__ import annotations

import itertools
from typing import Any

from spectramr.config.schemas.data.scanner_twin_draw_patient import (
    class_row,
    class_spec,
    drawn_fields,
)
from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.config.schemas.data.scanner_twin_saturation_draw import scan_corners
from spectramr.core.saturation_scan import library, pools_of, scan_of
from spectramr.core.saturation_vary import poses_of

__all__ = ["ask_library", "readout_of"]


def readout_of(config: Any, protocol: Any) -> Any:
    """The library's ``Readout`` of ``protocol``, every line read."""
    options = protocol.options() | {"dwell_us": protocol.dwell_us}
    own = {name: options.pop(name) for name in ("tr_ms", "te_ms", "flip_deg")}
    return library("saturation_scan").Readout(
        protocol.family, pair(config.matrix), **own, sequence=options
    )


def ask_library(config: Any) -> None:
    """Let the library judge every scan with a patient of each class at each field, and at every
    corner of the drawn ranges with one class of each anatomy."""
    from spectramr.core.native_extension import extension_submodule

    user = "data.scanner_twin.item: saturation"
    patients = extension_submodule(
        user, "patient_twin", ("Disease", "PatientSpec", "render_patient")
    )
    engine = extension_submodule(user, "scanner_twin", ("ScannerCondition",))
    row, scans = config.saturation, library("saturation_scan")
    fields, judged = drawn_fields(config), set()
    for name in config.patients:
        anatomy, spec = class_row(name)[0], class_spec(patients, name)
        for field_t in fields:
            where = f"scanner_twin (item: saturation), {name} at {field_t:g} T"
            try:
                maps = patients.render_patient(
                    spec, matrix=config.matrix, fov_mm=fov_of(config, anatomy), field_t=field_t
                )
                held = pools_of(maps, row)
                scanner = engine.ScannerCondition(field_t, 1, coil_seed=0)
                for protocol in config.protocol_of[anatomy]:
                    corners = scan_corners(config.protocols[protocol], row)
                    # Whether a scan can be made of a timing does not depend on the disease.
                    if (anatomy, protocol, field_t) in judged:
                        corners = itertools.islice(corners, 1)
                    judged.add((anatomy, protocol, field_t))
                    for play, own, values in corners:
                        where = f"scanner_twin.protocols.{protocol} (item: saturation)"
                        where += f" at the drawn {values}" if values else ""
                        scans.check_saturation(
                            maps=maps, pools=held, scanner=scanner,
                            readout=readout_of(config, play), **scan_of(scans, own),
                            **poses_of(own, 0),
                        )  # fmt: skip
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
