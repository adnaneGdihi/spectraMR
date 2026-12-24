"""``synthetic_marker`` produces the ``batch['marker']`` key PrivilegedLearningStrategy requires."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.registry import build_transform, transforms_producing
from spectramr.data.plane.project.synthetic_marker import SyntheticMarkerTransform

pytestmark = pytest.mark.usefixtures("plane_draws")



def _subject(
    c: int = 1, h: int = 32, w: int = 32, d: int = 1, file_id: str | None = "vol_a"
) -> tio.Subject:
    meta = {} if file_id is None else {"file_id": file_id, "slice_index": 0}
    return tio.Subject(input=tio.ScalarImage(tensor=torch.rand(c, h, w, d) * 4.0), **meta)


def test_registered_as_producer_of_marker() -> None:
    assert "synthetic_marker" in transforms_producing("marker")
    assert isinstance(build_transform("synthetic_marker", num_markers=3), SyntheticMarkerTransform)


def test_marker_matches_input_and_peaks_at_amplitude() -> None:
    subj = _subject(c=2, d=3)
    out = SyntheticMarkerTransform(num_markers=4, amplitude=0.5, seed=0)(subj)
    marker, inp = out["marker"].data, out["input"].data
    assert marker.shape == inp.shape
    assert marker.max().item() == pytest.approx(0.5 * inp.abs().max().item(), rel=0.05)
    assert (marker > 0.5 * marker.max()).float().mean() < 0.2  # sparse dots, not a flood


def test_seed_fixes_one_layout_for_every_sample() -> None:
    image = torch.rand(1, 32, 32, 1)
    a, b = (
        SyntheticMarkerTransform(seed=3)(
            tio.Subject(input=tio.ScalarImage(tensor=image.clone()), file_id=fid)
        )["marker"].data
        for fid in ("vol_a", "vol_b")
    )
    torch.testing.assert_close(a, b)


def test_unseeded_layout_is_a_function_of_the_sample() -> None:
    """The privileged teacher's marker is constant across epochs, and differs per sample."""
    subj = _subject()
    t = SyntheticMarkerTransform(run_seed=42)
    first, again = t(subj)["marker"].data, t(subj)["marker"].data
    torch.testing.assert_close(first, again, rtol=0, atol=0)
    other = t(_subject(file_id="vol_b"))["marker"].data
    assert not torch.equal(first, other)


def test_unseeded_without_file_id_raises() -> None:
    with pytest.raises(ValueError, match="file_id"):
        SyntheticMarkerTransform()(_subject(file_id=None))


def test_input_is_left_untouched() -> None:
    subj = _subject()
    before = subj["input"].data.clone()
    SyntheticMarkerTransform(seed=1)(subj)
    torch.testing.assert_close(subj["input"].data, before)


@pytest.mark.parametrize("kwargs", [{"num_markers": 0}, {"sigma_px": 0.0}, {"amplitude": -1.0}])
def test_bad_knobs_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SyntheticMarkerTransform(**kwargs)


def test_missing_input_raises() -> None:
    subj = tio.Subject(target=tio.ScalarImage(tensor=torch.rand(1, 8, 8, 1)))
    with pytest.raises(KeyError):
        SyntheticMarkerTransform().apply_transform(subj)
