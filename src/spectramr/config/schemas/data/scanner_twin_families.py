"""The sequence families of ``data.scanner_twin.protocols`` whose options are those of the library's writer
(``family_options``), and the further options of every family (``protocols.*.sequence``)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple

from spectramr.config.schemas.data.scanner_twin_options import changed

__all__ = [
    "FAMILY_ROWS", "GRADIENT_ECHOES", "THINNING", "UNSERVED", "FamilyRow", "check_families", "check_sequence", "is_multislice",
    "reads_of", "refuse_unserved", "thinned", "written_with",
]  # fmt: skip

SLICE, VOLUME, BOTH = "a slice", "item: volume", "a slice or item: volume"


class FamilyRow(NamedTuple):
    #: What an item of the family is.
    where: str
    #: The label of the file that tells its images apart; ``image`` picks one.
    label: str | None = None
    #: Its echo is that of a gradient, from which T2' takes signal.
    gradient_echo: bool = True
    #: Nothing transverse need be left at an excitation, so it takes ``ideal_spoiling``.
    spoiled: bool = True
    #: Its pulses have frequency offsets or select nothing alone, so it needs ``pulses``.
    full_pulses: bool = False
    #: Timed by an R wave of its own.
    beats: bool = False
    #: Its readouts lie off the grid: ``spokes`` from the centre of k-space, or ``other``.
    off_grid: str | None = None


#: Every family below has one input image, the same image without errors as its target, and lines or
#: spokes as every other family.
FAMILY_ROWS: dict[str, FamilyRow] = {
    "mprage": FamilyRow(BOTH),
    "mp2rage": FamilyRow(BOTH, "SET"),
    "dixon": FamilyRow(BOTH, "ECO"),
    "diffusion_echo_planar": FamilyRow(SLICE, gradient_echo=False),
    "steam": FamilyRow(SLICE, gradient_echo=False),
    "ultrashort_echo": FamilyRow(SLICE, full_pulses=True, off_grid="spokes"),
    "zero_echo": FamilyRow(SLICE, off_grid="spokes"),
    "fingerprinting": FamilyRow(SLICE, "REP", off_grid="other"),
    "pseudo_continuous_labelling": FamilyRow(SLICE, spoiled=False, full_pulses=True),
    "late_gadolinium": FamilyRow(SLICE, "SET", beats=True),
    "molli": FamilyRow(SLICE, "SET", gradient_echo=False, spoiled=False, beats=True),
    "multislice_gradient_echo": FamilyRow(VOLUME, full_pulses=True),
    "multislice_spin_echo": FamilyRow(VOLUME, gradient_echo=False, full_pulses=True),
    "multislice_echo_planar": FamilyRow(VOLUME, full_pulses=True),
}
#: The families above that a slab plays, by the engine alone.
SLAB_FAMILIES = tuple(name for name, row in FAMILY_ROWS.items() if row.where != SLICE)
GRADIENT_ECHOES = frozenset(name for name, row in FAMILY_ROWS.items() if row.gradient_echo)

_LABEL = "the labelled blood of the twin (protocols.*.asl) is that of a pseudo-continuous label of every artery"
#: The families of the library that no item plays.
UNSERVED = {
    "vessel_encoded_labelling": f"{_LABEL}, not of single vessels",
    "velocity_selective_labelling": f"{_LABEL}, not one of velocity",
}

#: Options that leave out samples: the input is played with them, the target without.
THINNING = (
    "partial_fourier",
    "acceleration",
    "acs_lines",
    "edge_undersampling",
    "bands",
    "caipi_shift",
)
#: Options of a writer that another setting gives, to that setting.
_ELSEWHERE = {
    "matrix": "matrix",
    "dwell_us": "dwell_us",
    "fov_mm": "scanner_twin.fov_mm",
    "slice_mm": "the slice of the item",
    "partitions": "volume.partitions",
    "slices": "volume.partitions",
    "gap_mm": "volume, whose slices touch",
    "volume": "the item, which is a slice",
    "excitation": "pulses.excitation",
    "refocusing": "pulses.refocusing",
    "inversion": "pulses.inversion",
    "slice_offset_mm": "pulses.slice_offset_mm",
    "read_offset_mm": "scanners.*.head_offset_mm",
    "condition": "asl",
    "label_ms": "asl_label_s",
    "delay_ms": "asl_delay_s",
    "venc_cm_s": "scanner_twin.phase_contrast",
    "venc_axis": "scanner_twin.phase_contrast",
    "venc_state": "scanner_twin.phase_contrast",
    "venc_reference": "scanner_twin.phase_contrast",
    "lines": "scanners.*.acceleration",
}
_KEY = "scanner_twin.protocols"


def refuse_unserved(family: Any) -> Any:
    if why := UNSERVED.get(family):
        raise ValueError(f"{_KEY}.*.family {family}: {why}")
    return family


def _options(family: str) -> set[str]:
    from spectramr_io.sequence_library import family_options

    return set(family_options(family))


def reads_of(family: str, fields: Iterable[str]) -> tuple[set[str], set[str]]:
    """``(needs, reads)`` of a family of ``FAMILY_ROWS`` out of the ``fields`` of a protocol. The writer refuses what is
    missing, as an option may stand in ``sequence`` instead."""
    reads = (_options(family) - set(_ELSEWHERE)) & set(fields)
    return set(), reads | ({"ideal_spoiling"} if FAMILY_ROWS[family].spoiled else set())


def check_sequence(row: Any) -> None:
    """Refuse an entry of ``sequence`` that the writer of the family of ``row`` does not take, or that has its
    own place, and an ``image`` of a family that has one."""
    known = FAMILY_ROWS.get(row.family)
    if row.image and (row.file is not None or known is None or known.label is None):
        raise ValueError(f"{_KEY}: family {row.family} has one image, not image {row.image}")
    if not (given := row.sequence):
        return
    if row.file is not None:
        raise ValueError(f"{_KEY}.*.sequence: a file has its own sequence")
    if moved := sorted(set(given) & set(_ELSEWHERE)):
        raise ValueError(f"{_KEY}.*.sequence.{moved[0]} is set by {_ELSEWHERE[moved[0]]}")
    if unknown := sorted(set(given) - _options(row.family)):
        raise ValueError(f"{_KEY}.*.sequence: family {row.family} has no option {unknown}")
    fields = type(row).model_fields
    if twice := sorted(changed(row, [n for n in given if n in fields])):
        raise ValueError(f"{_KEY}.*.sequence: {twice} stand in the protocol too")
    if known is None and (own := sorted(n for n in given if n in fields)):
        raise ValueError(f"{_KEY}.*.sequence: {own} are settings of the protocol itself")


def is_multislice(row: Any) -> bool:
    """Whether ``row`` excites the slices of a slab one by one, or a few at a time."""
    known = FAMILY_ROWS.get(row.family)
    return row.file is None and known is not None and known.where == VOLUME


def thinned(row: Any) -> list[str]:
    """The options of ``row`` that leave out samples."""
    return [name for name in THINNING if name in row.sequence]


def written_with(row: Any, whole: bool) -> dict[str, Any]:
    """What ``sequence`` and the item give the writer beside the protocol's own fields; ``whole``: with
    every sample."""
    given = {k: v for k, v in row.sequence.items() if not (whole and k in THINNING)}
    if row.family == "zero_echo":
        given["volume"] = False
    if row.family == "pseudo_continuous_labelling":
        label, delay = row.asl_label_s * 1e3, row.asl_delay_s * 1e3
        given |= {"condition": row.asl, "label_ms": label, "delay_ms": delay}
    return given


def _check_family(config: Any, key: str, row: Any, known: FamilyRow) -> None:
    if known.where == VOLUME and config.volume is None:
        raise ValueError(f"{key}: an item of family {row.family} is {VOLUME}")
    if (bands := row.sequence.get("bands", 1)) % (shift := row.sequence.get("caipi_shift", 1)):
        raise ValueError(
            f"{key}.sequence.caipi_shift {shift} must divide bands {bands}, or a line lies between the kz of the slab"
        )
    if known.full_pulses and row.pulses is None:
        raise ValueError(f"{key}: family {row.family} needs pulses: {{}}, its pulses in full")
    if known.beats and config.physiology is not None:
        raise ValueError(
            f"{key}: family {row.family} beats every rr_ms of its own, not as scanner_twin.physiology"
        )
    if row.family == "pseudo_continuous_labelling" and row.asl is None:
        raise ValueError(f"{key}: family {row.family} needs asl: control or label")
    if row.family == "steam" and (config.ivim or config.diffusion_tensor):
        raise ValueError(
            f"{key}: ivim and diffusion_tensor weight the spin echo, not the stimulated echo of steam"
        )


def check_families(config: Any) -> None:
    """Refuse a family in an item it does not have, and two undersamplings of one scan."""
    for name, row in config.protocols.items():
        if row.file is not None:
            continue
        key = f"{_KEY}.{name}"
        if (known := FAMILY_ROWS.get(row.family)) is not None:
            _check_family(config, key, row, known)
        short = [f"sequence.{name}" for name in thinned(row)]
        if is_multislice(row):  # the lines of a preset are places in a k-space encoded along z
            short.append(f"family: {row.family}")
        if not short:
            continue
        for preset, scanner in config.scanners.items():
            if scanner.acceleration > 1 or (scanner.draw and scanner.draw.acceleration):
                raise ValueError(
                    f"{key}.{short[0]} undersamples by its own sequence: set scanners.{preset}.acceleration 1"
                )
