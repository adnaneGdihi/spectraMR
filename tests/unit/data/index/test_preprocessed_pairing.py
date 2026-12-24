"""Contrast filtering on the preprocessed route: a declared contrast equals a file-name token."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.data.index.preprocessed_pairing import names_contrast

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["sub-01_T1CE.nii.gz", "sub-01_T1POST.nii.gz", "sub-01_T1w.nii"])
def test_a_contrast_does_not_select_a_name_it_is_only_a_substring_of(name: str) -> None:
    """Planted: the substring match let T1 select T1CE, T1POST and T1w."""
    assert not names_contrast(Path(name), ["T1"])


@pytest.mark.parametrize("name", ["sub-01_T1.nii.gz", "sub-01-t1_rss.pt", "T1_sub-01.h5"])
def test_a_contrast_selects_a_name_carrying_it_as_a_token(name: str) -> None:
    assert names_contrast(Path(name), ["t1"])


def test_no_filter_keeps_every_file() -> None:
    assert names_contrast(Path("anything.nii"), None)
    assert names_contrast(Path("anything.nii"), [])
