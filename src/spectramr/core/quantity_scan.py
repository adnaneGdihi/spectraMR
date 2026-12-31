"""``data.scanner_twin.quantity.scan`` in the terms of ``spectramr_io``: one function per ``kind``, which
scans a patient with the library and returns the k-space, the true maps and what the library's own
analysis of a scan gives. SIMULATED."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.core.ranges import between

__all__ = [
    "Shot",
    "Taken",
    "disease_record",
    "drawn",
    "embolised_net",
    "library",
    "pixels",
    "quantity",
    "scan_of",
    "sequence_of",
    "site",
    "written",
]


class Shot(NamedTuple):
    """One scan of one patient. ``scan`` and ``protocol`` are blocks of the config; ``maps``, ``scanner``
    and ``sequence`` objects of the library; ``seed`` draws what differs between patients."""

    scan: Any
    protocol: Any
    maps: Any
    scanner: Any
    sequence: Any
    matrix: tuple[int, int]
    seed: int
    noise_seed: int | None
    #: The library's ``PatientSpec`` behind ``maps``, for a scan that draws the patient again.
    spec: Any = None

    def play(self, sequence: Any, maps: Any, scanner: Any, **options: Any) -> Any:
        """``scanner_twin.play`` at the accuracy that the protocol states."""
        engine = library("scanner_twin", "play")
        options.setdefault("matrix", self.matrix)
        return engine.play(
            sequence, maps, scanner, min_amplitude=self.protocol.min_amplitude, **options
        )

    def filled(self, signal: Any, k: Any) -> Any:
        """The centred ``[..., ny, nx]`` k-space of the ``signal`` of a play."""
        return library("sequence_encoding", "cartesian").cartesian(
            signal, k, self.matrix, self.maps.fov_mm
        )


def _nothing(kspace: Any) -> dict[str, Any]:
    return {}


class Taken(NamedTuple):
    #: ``[I, C, ny, nx]`` complex64, every line.
    kspace: Any
    #: ``name -> [K, ny, nx]``, the true maps on the image grid.
    truth: dict[str, Any]
    #: The place of each image along the scan: a time, a lock, an offset.
    axis: tuple[float, ...]
    #: What was drawn for this patient, for the record of the item.
    facts: Mapping[str, Any] = MappingProxyType({})
    #: The combined images ``[I, ny, nx]``, complex, and their scale to the input of a map; None: magnitudes.
    look: Callable[[Any, Any], Any] | None = None
    #: The library's analysis of a measured ``kspace``: some of the maps of ``truth``.
    analysis: Callable[[Any], dict[str, Any]] = _nothing


class _Row(NamedTuple):
    take: Callable[[Shot], Taken]
    #: The nucleus of the library's ``nuclei``.
    nucleus: str
    #: The writer's options in place of the protocol's; None: those of the protocol.
    options: Callable[[Any, Any], dict[str, Any]] | None


_SCANS: dict[str, _Row] = {}


def quantity(
    kind: str, *, nucleus: str = "PROTON", options: Callable[[Any, Any], dict[str, Any]] | None = None
) -> Callable[[Callable[[Shot], Taken]], Callable[[Shot], Taken]]:  # fmt: skip
    """Registers the function that takes the scan ``kind``."""

    def register(take: Callable[[Shot], Taken]) -> Callable[[Shot], Taken]:
        _SCANS[kind] = _Row(take, nucleus, options)
        return take

    return register


def scan_of(kind: str) -> _Row:
    """The registered row of ``kind``; an unknown one raises."""
    from spectramr.core import (  # noqa: F401  register
        quantity_gas,
        quantity_motion,
        quantity_tissue,
    )

    if kind not in _SCANS:
        raise ValueError(f"data.scanner_twin.quantity.scan.kind {kind!r}: known {sorted(_SCANS)}")
    return _SCANS[kind]


def library(module: str, *names: str) -> Any:
    """``spectramr_io.<module>``, refused by name where the installed library lacks ``names``."""
    user = f"data.scanner_twin.item: quantity needs a spectramr_io with {module}.{', '.join(names)}"
    return extension_submodule(user, module, names)


def disease_record(record: dict[str, Any], name: str) -> dict[str, Any] | None:
    """What the ``record`` of drawn maps says of the disease ``name``, alone in its patient or one of several."""
    return next((d for d in record.get("diseases", [record]) if d.get("pathology") == name), None)


def embolised_net(record: dict[str, Any], seed: int, jets: Any = ()) -> Any:
    """The arteries of the lungs of a patient with a pulmonary embolism, with its clot, as the library's
    ``DiseasedAorta``; None for any other. ``record``: of the patient's drawn maps."""
    if (held := disease_record(record, "pulmonary_embolism")) is None:
        return None
    net = library("aorta_anatomy", "pulmonary_net").pulmonary_net(record, seed, jets=jets)
    clot = library("pulmonary_embolism", "embolised")
    return clot.embolised(net, held["side"], held["severity"])


def written(protocol: Any, scan: Any, matrix: Any, fov_mm: Any, slice_mm: float) -> str:
    """The ``.seq`` text of the scan, within the gradients that its nucleus feels as the protocol's."""
    row = scan_of(scan.kind)
    options = row.options(protocol, scan) if row.options else protocol.options()
    if row.nucleus != "PROTON":
        limits = {k: v for k in ("max_grad_mt_m", "max_slew_t_m_s") if (v := options.pop(k, None))}
        options |= getattr(library("nuclei", row.nucleus), row.nucleus).limits(**limits)
    return library("sequence_library", "write_sequence").write_sequence(
        protocol.family, matrix=matrix, fov_mm=fov_mm, slice_mm=slice_mm, dwell_us=protocol.dwell_us,
        **options,
    )  # fmt: skip


def sequence_of(text: str, protocol: Any) -> Any:
    """The parsed sequence, spoiled as the protocol says."""
    read = library("pulseq", "read_pulseq").read_pulseq
    return read(text.encode(), ideal_spoiling=protocol.ideal_spoiling)


def drawn(values: Mapping[str, Any], gen: torch.Generator) -> dict[str, float]:
    """One number out of each range of ``values``, by the names in their order."""
    return {name: between(value, gen) for name, value in values.items()}


def site(maps: Any, gen: torch.Generator, tissues: tuple[str, ...]) -> tuple[float, float, float]:
    """``(x, y, z)`` mm of a drawn cell of ``tissues``; a patient without any of them is refused."""
    seed = int(torch.randint(0, 2**62, (1,), generator=gen))
    row, col = library("lesion_insert", "random_site").random_site(maps, seed, *tissues)
    z = float(maps.record.get("slice_z_mm") or 0.0)
    x, y, _ = (
        library("slice_layout", "cell_positions").cell_positions(maps, z)[:, row, col].tolist()
    )
    return x, y, z


def pixels(maps: Any, values: Any) -> Any:
    """``values`` ``[..., h, w]`` of the cells as means over the voxels."""
    return library("image_grid", "voxel_mean").voxel_mean(values.float(), maps.oversample)
