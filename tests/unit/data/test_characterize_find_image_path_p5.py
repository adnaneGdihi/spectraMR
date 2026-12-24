"""P5: the two ``_find_image_path`` copies, run on the same subjects (what each does today).

``acquisition_metadata`` reads ``source_path`` first, then every image; ``dwi_metadata`` reads the
named images first, then five recorded path keys. A merge must change exactly the DISAGREE rows.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from spectramr.data import plane as tio
from spectramr.data.scan_sidecars import acquisition_image_path as acquisition_find
from spectramr.data.scan_sidecars import dwi_image_path as dwi_find


def _image(path: str | None = None) -> tio.ScalarImage:
    image = tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 1))
    if path is not None:
        image.path = Path(path)  # type: ignore[attr-defined]
    return image


def _p(value: str | None) -> Path | None:
    return None if value is None else Path(value)


#: id -> (subject factory, acquisition_metadata result, dwi_metadata result)
_CASES: dict[str, tuple[Callable[[], tio.Subject], str | None, str | None]] = {
    "AGREE_source_path_only": (
        lambda: tio.Subject(input=_image(), source_path="/s.h5"),
        "/s.h5",
        "/s.h5",
    ),
    "AGREE_image_path_only": (lambda: tio.Subject(input=_image("/i.nii")), "/i.nii", "/i.nii"),
    "AGREE_nothing_recorded": (lambda: tio.Subject(input=_image()), None, None),
    "AGREE_named_image_order_input_before_target": (
        lambda: tio.Subject(target=_image("/t.nii"), input=_image("/i.nii")),
        "/i.nii",
        "/i.nii",
    ),
    "AGREE_non_string_source_path_is_ignored": (
        lambda: tio.Subject(input=_image(), source_path=7),
        None,
        None,
    ),
    "DISAGREE_both_image_path_and_source_path__acquisition_takes_source_dwi_takes_image": (
        lambda: tio.Subject(input=_image("/i.nii"), source_path="/s.h5"),
        "/s.h5",
        "/i.nii",
    ),
    "DISAGREE_input_path_key__only_dwi_reads_it": (
        lambda: tio.Subject(input=_image(), input_path="/ip.nii"),
        None,
        "/ip.nii",
    ),
    "DISAGREE_primary_path_key__only_dwi_reads_it": (
        lambda: tio.Subject(input=_image(), primary_path="/pp.nii"),
        None,
        "/pp.nii",
    ),
    "DISAGREE_target_path_key__only_dwi_reads_it": (
        lambda: tio.Subject(input=_image(), target_path="/tp.nii"),
        None,
        "/tp.nii",
    ),
    "DISAGREE_image_under_an_unnamed_key__only_acquisition_scans_all_images": (
        lambda: tio.Subject(other=_image("/o.nii")),
        "/o.nii",
        None,
    ),
    "DISAGREE_empty_source_path__acquisition_returns_dot_dwi_skips_it": (
        lambda: tio.Subject(input=_image(), source_path=""),
        ".",
        None,
    ),
    "DISAGREE_empty_source_path_with_image_path__acquisition_dot_dwi_image": (
        lambda: tio.Subject(input=_image("/i.nii"), source_path=""),
        ".",
        "/i.nii",
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_p5_both_copies_on_the_same_subject(case: str) -> None:
    factory, expected_acquisition, expected_dwi = _CASES[case]
    assert acquisition_find(factory()) == _p(expected_acquisition)
    assert dwi_find(factory()) == _p(expected_dwi)


def test_p5_the_copies_differ_on_at_least_the_disagree_rows() -> None:
    differing = {
        case
        for case, (factory, _, _) in _CASES.items()
        if acquisition_find(factory()) != dwi_find(factory())
    }
    assert differing == {c for c in _CASES if c.startswith("DISAGREE_")}
