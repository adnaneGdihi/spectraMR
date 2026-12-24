"""``resolution_degradation``: seeded k-space low-pass and slice-profile randomisation (D8)."""

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.registry import build_transform
from spectramr.data.plane.project.resolution_degradation import STAMP_KEY
from spectramr.infrastructure.physics.fft_ops import fft2c

pytestmark = pytest.mark.usefixtures("plane_draws")



def _subject(file_id: str = "f0") -> tio.Subject:
    g = torch.Generator().manual_seed(0)
    return tio.Subject(
        input=tio.ScalarImage(tensor=torch.randn(1, 16, 16, 5, generator=g)),
        file_id=file_id,
        slice_index=0,
    )


def _energy_outside_centre(x: torch.Tensor, half: int) -> float:
    k = fft2c(x.to(torch.complex64))
    h, w = k.shape[-2:]
    k[..., h // 2 - half : h // 2 + half, w // 2 - half : w // 2 + half] = 0
    return float(k.abs().pow(2).sum())




def test_the_draw_is_per_sample_seeded_and_stamped():
    t = build_transform("resolution_degradation", fractions=[0.25, 0.5, 0.75], run_seed=1)
    a, b = t(_subject()), t(_subject())
    assert torch.equal(a["input"].data, b["input"].data) and a[STAMP_KEY] == b[STAMP_KEY]
    fractions = {t(_subject(f"f{i}"))[STAMP_KEY].split(";")[0] for i in range(12)}
    assert len(fractions) > 1


def test_slice_thickness_choices_blur_along_the_slices_and_knobs_are_validated():
    t = build_transform(
        "resolution_degradation", fractions=[1.0], slice_thickness_mm_choices=[3.0], run_seed=1
    )
    out = t(_subject())
    assert "slice_thickness_mm=3.0" in out[STAMP_KEY]
    assert not torch.equal(out["input"].data, _subject()["input"].data)
    for bad in ([], [0.0], [1.5]):
        with pytest.raises(ValueError, match="fractions"):
            build_transform("resolution_degradation", fractions=bad)
    with pytest.raises(ValueError):
        build_transform("resolution_degradation", fractions=[1.0], slice_thickness_mm_choices=[0.0])
    with pytest.raises(ValueError, match="no 'missing'"):
        build_transform("resolution_degradation", fractions=[0.5], keys=["missing"], run_seed=1)(_subject())
