"""``target_scanner``: what it serves, what it refuses, and that its two forms agree."""

from typing import Any

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.chain.registry import build_transform, get_transform
from spectramr.data.plane.project import TargetScanner

ARGS: dict[str, Any] = {
    "protocol": "hyperfine_rc8_axial", "tissue_contrast": "keep", "slice_mm": 5.0,
    "source_contrasts": ("T1",), "run_seed": 11,
}  # fmt: skip


def _step(**changed):
    return TargetScanner(**{**ARGS, **changed})


def _subject(seed=0, spacing=(0.9375, 0.9375), affine=None, **stamps):
    x = torch.rand(1, 64, 80, 2, generator=torch.Generator().manual_seed(seed))
    images = {k: plane.ScalarImage(tensor=x, affine=affine) for k in ("input", "target")}
    if spacing is not None:
        stamps["voxel_spacing_mm"] = torch.tensor(spacing)
    return plane.Subject(**images, **{"file_id": f"f{seed}", **stamps})


def test_the_input_is_converted_and_the_target_is_not():
    subject = _subject()
    before = subject["target"].data.clone()
    out = _step()(subject)
    assert torch.equal(out["target"].data, before)
    assert out["input"].data.shape == before.shape and out["input"].data.dtype == before.dtype
    assert not torch.allclose(out["input"].data, before, atol=0.05)


def test_the_noise_follows_the_seed_the_file_and_the_slice():
    def served(step=None, **stamps):
        return (step or _step())(_subject(**stamps))["input"].data

    first = served(slice_index=3)
    assert torch.equal(first, served(slice_index=3))
    assert not torch.equal(first, served(slice_index=4))
    assert not torch.equal(first, served(slice_index=3, file_id="other"))
    assert not torch.equal(first, served(_step(run_seed=12), slice_index=3))
    with pytest.raises(RuntimeError, match="run_seed"):
        served(_step(run_seed=None))


def test_the_batched_form_is_the_items_form():
    """Two voxel sizes in one batch: each item keeps its own grid."""
    sizes = [(0.9375, 0.9375), (0.8, 0.9375), (0.9375, 0.9375)]
    items = [_subject(i, s) for i, s in enumerate(sizes)]
    keys = ("input", "target")
    batch: dict[str, Any] = {
        k: {
            "data": torch.stack([s[k].data for s in items]),
            "affine": torch.eye(4, dtype=torch.float64).expand(3, 4, 4),
        }
        for k in keys
    }
    batch["file_id"] = [s["file_id"] for s in items]
    source = {"voxel_spacing_mm": torch.tensor(sizes)}
    out = _step().apply_device_batch({**batch, "voxel_spacing_mm": None}, source)
    alone = torch.stack([_step()(s)["input"].data for s in items])
    assert torch.allclose(out["input"]["data"], alone, atol=1e-6)
    assert out["target"] is batch["target"]


def test_the_voxel_size_has_exactly_one_source():
    scaled = torch.diag(torch.tensor([0.9375, 0.9375, 5.0, 1.0], dtype=torch.float64)).numpy()
    by_stamp = _step()(_subject())["input"].data
    assert torch.equal(_step()(_subject(spacing=None, affine=scaled))["input"].data, by_stamp)
    declared = _step(voxel_spacing_mm=(0.9375, 0.9375))
    assert torch.equal(declared(_subject(spacing=None))["input"].data, by_stamp)
    for step, subject in (
        (_step(), _subject(spacing=None)),
        (_step(), _subject(affine=scaled)),
        (declared, _subject()),
    ):
        with pytest.raises(ValueError, match="must have one source"):
            step(subject)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"protocol": "swoop"}, "unknown low-field protocol"),
        ({"tissue_contrast": "convert"}, "needs T1w, T2w and labels"),
        ({"source_contrasts": ("T1", "T2")}, "one contrast of"),
        ({"source_contrasts": ("FLAIR",)}, "one contrast of"),
        ({"slice_mm": 1.0}, "slices are not resampled"),
        ({"apodization": 1.5}, "apodization"),
        ({"noise_scale": -1.0}, "noise_scale"),
        ({"noise_scale": float("nan")}, "noise_scale"),
        ({"voxel_spacing_mm": (1.0,)}, "voxel_spacing_mm"),
    ],
)
def test_a_choice_it_cannot_serve_is_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        _step(**changed)


def test_an_unknown_option_and_a_complex_image_are_refused():
    with pytest.raises(TypeError, match="blur"):
        build_transform("target_scanner", **ARGS, blur=1)
    subject = _subject()
    subject["target"].set_data(subject["target"].data.to(torch.complex64))
    with pytest.raises(ValueError, match="one real channel"):
        _step()(subject)


def test_validation_keeps_the_step_and_the_record_says_what_is_left_out():
    assert get_transform("target_scanner").randomness == "per_sample_seeded"
    record = _step().applied_record()
    assert record["status"] == "SIMULATED" and record["field_t"] == 0.064
    assert record["contrast"] == "T1w" and "tissue contrast" in record["not_modelled"]
