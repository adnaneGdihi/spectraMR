"""The tensor layout each dataset route yields (data SSOT).

One item of a route carries ``input`` as ``(lead, *axes)``. Every ``tio.Subject`` route stores
``(C, plane0, plane1, depth)`` in on-disk order with depth LAST; a batch is ``[B, C, H, W, D]`` and a
depth-1 batch is squeezed to 4-D at collation. The axes name roles, not scanner directions: which
in-plane axis is phase-encode is declared separately (``acquisition.phase_encode_axis``).

Complex data is carried natively (complex dtype) or channel-stacked: real channels
``[Re c0, Im c0, Re c1, ...]``, i.e. ``ComplexLayout.CHANNEL_STACKED``. A single combined complex
channel stored as ``[Re, Im]`` is the same layout with one channel, so there is no block layout.

``lead`` says what the leading axis counts; it is the one place the data layer folds a physical axis
(coil, time, contrast, field) into the channel slot with no tag, so a consumer must read it here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from spectramr.config.schemas.enums import ComplexLayout

__all__ = [
    "ROUTE_LAYOUTS",
    "Container",
    "Depth",
    "RouteLayout",
    "dataset_route_stamp",
    "layout_for",
]


class Depth(StrEnum):
    VOLUME = "volume"  # the last axis holds the slices of the volume
    ONE = "one"  # always length 1
    KNOB = "knob"  # the volume, or 1 under a per-record slice index or a patch depth
    ABSENT = "absent"  # no depth axis


class Container(StrEnum):
    SUBJECT = "subject"  # a tio.Subject of (C, plane0, plane1, depth) images
    DICT = "dict"  # a plain dict of tensors


@dataclass(frozen=True)
class RouteLayout:
    """What one route yields; ``complex`` is empty for real-valued ``input``."""

    container: Container
    lead: str
    axes: tuple[str, ...]
    depth: Depth
    complex: frozenset[ComplexLayout] = frozenset()
    #: Every item's ``input`` is complex-valued, so a channel-stacked ``C`` is always even.
    complex_always: bool = False
    #: Each item names its own axes, so validation hands it on as loaded: no flatten, no pad.
    names_its_axes: bool = False
    #: Slice mode finds the slice axis by the sizes, for files stored with it in the plane. DICOM
    #: states its slice axis.
    guesses_slice_axis: bool = True
    #: Every image carries the affine of its own file, which ``canonical_orientation`` turns by.
    file_affine: bool = False

    def stamp(self) -> dict[str, object]:
        """The layout as JSON-able provenance."""
        extra = {"complex_always": True} if self.complex_always else {}
        return {
            **extra,
            "container": self.container.value,
            "lead": self.lead,
            "axes": list(self.axes),
            "depth": self.depth.value,
            "complex": sorted(c.value for c in self.complex),
        }


_IMG = ("plane0", "plane1", "depth")
_NATIVE = ComplexLayout.NATIVE
_STACKED = ComplexLayout.CHANNEL_STACKED
_SUBJECT = Container.SUBJECT


def _subject(
    lead: str, depth: Depth, *complex_: ComplexLayout, always: bool = False, **more: bool
) -> RouteLayout:
    return RouteLayout(_SUBJECT, lead, _IMG, depth, frozenset(complex_), always, **more)


#: Route -> layout, for every registered route and the routes ``route_for`` resolves for
#: ``kspace`` / ``image`` (``kspace``, ``image_folder``).
ROUTE_LAYOUTS: dict[str, RouteLayout] = {
    # k-space: coil mode ``none`` keeps native complex (C = coils), ``flatten`` stacks (C = 2 x coils),
    # ``rss`` stacks one combined channel (C = 2), ``rss_image`` is a real magnitude (C = 1).
    "kspace": _subject("coils (x2 channel-stacked)", Depth.KNOB, _NATIVE, _STACKED),
    "m4raw": _subject(
        "coils x2 (channel-stacked); 2 once combined", Depth.KNOB, _STACKED, always=True
    ),
    "m4raw_triplet": _subject("contrasts (T1, T2, FLAIR)", Depth.ONE),
    # input / target are the reconstructed magnitude; the k-space rides under ``kspace``.
    "bart_kspace": _subject("echo, flip, frame, repetition, slice, map folded", Depth.ONE),
    "ismrmrd_kspace": _subject("1 (NUFFT magnitude)", Depth.ONE),
    "flow_synthetic": RouteLayout(
        Container.DICT,
        "coils",
        ("encoding", "frame", "pe0", "pe1"),
        Depth.ABSENT,
        frozenset({_NATIVE}),
    ),
    # Samples off the grid, in the trajectory's order.
    "noncartesian_samples": RouteLayout(
        Container.DICT, "coils", ("sample",), Depth.ABSENT, frozenset({_NATIVE})
    ),
    # Each item's record names its own axes; the lead is the first of them.
    "solver_items": RouteLayout(
        Container.DICT,
        "the record's first axis",
        ("the record's other axes",),
        Depth.ABSENT,
        frozenset({_NATIVE}),
        names_its_axes=True,
    ),
    # Magnitude images, the coil k-space of one simulated scan (domain.output), a session or a run.
    "scanner_twin": RouteLayout(
        Container.DICT,
        "1 | coils | contrasts | volumes in time",
        ("y", "x"),
        Depth.ABSENT,
        frozenset({_NATIVE}),
        names_its_axes=True,
    ),
    "oracle_bssfp": _subject(
        "2 x phase cycles (channel-stacked)", Depth.ONE, _STACKED, always=True
    ),
    # k-space keys: coils (x2, stacked, under domain.output kspace_2ch); image keys: by file rank.
    "preprocessed": _subject(
        "coils, or the image file's leading axis", Depth.KNOB, _NATIVE, _STACKED
    ),
    "synthetic": _subject("1", Depth.KNOB),
    "pde_synthetic": _subject("1", Depth.ONE),
    # NIfTI family: a 3-D file is (1, X, Y, Z); a 4-D file's trailing axis is folded into the
    # channel slot (the time / coil / contrast meaning is dropped there).
    "nifti": _subject("1, or the 4-D file's trailing axis", Depth.KNOB, file_affine=True),
    "dicom": _subject("1", Depth.KNOB, file_affine=True, guesses_slice_axis=False),
    "nifti_paired": _subject(
        "1, or the 4-D file's trailing axis", Depth.VOLUME, file_affine=True
    ),
    "contrast_aware_paired": _subject("1", Depth.VOLUME),
    "bids_paired": _subject("1, or the 4-D file's trailing axis", Depth.VOLUME),
    "quantitative": _subject("contrasts (input) / maps (target)", Depth.VOLUME),
    "field_ref": _subject("1", Depth.VOLUME),
    "cine": _subject("frames", Depth.VOLUME),
    "fmri": _subject("frames (BOLD volumes)", Depth.VOLUME, file_affine=True),
    "image_folder": _subject("1, or the file's trailing axis", Depth.KNOB),
    "npy_slice": _subject("1", Depth.ONE),
    "png_paired": _subject("1", Depth.ONE),
    # [C, H, W] under slice modes central / all_slices; [C, H, W, D] under ``volume``.
    "mrixfields": RouteLayout(
        Container.DICT, "contrasts or stacked fields", _IMG, Depth.KNOB, frozenset()
    ),
}


def layout_for(route: str) -> RouteLayout:
    """The layout ``route`` yields; an unknown route raises, naming the known ones."""
    try:
        return ROUTE_LAYOUTS[route]
    except KeyError:
        raise KeyError(
            f"no layout declared for dataset route {route!r}; declared: {sorted(ROUTE_LAYOUTS)}"
        ) from None


def dataset_route_stamp(route: str, expected_mismatches: dict[str, str]) -> dict[str, object]:
    """``data_split.dataset_route``: the route, its layout or ``undeclared``, and any waivers."""
    layout = ROUTE_LAYOUTS.get(route)
    stamp: dict[str, object] = {
        "name": route,
        "layout": layout.stamp() if layout is not None else "undeclared",
    }
    if expected_mismatches:
        stamp["expected_mismatches"] = dict(expected_mismatches)
    return stamp
