"""The converter on a two-tissue block whose low-field image has a closed form."""

from dataclasses import replace
from typing import Any, cast

import pytest
import torch

from spectramr.infrastructure.physics.low_field.convert import (
    HighFieldInputs,
    LowFieldOptions,
    convert_to_low_field,
    low_field_features,
)
from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol

PROTOCOL = replace(low_field_protocol("hyperfine_rc8_axial"), shape=(8, 24, 20))
GRID = torch.tensor(
    [[0, 0, 1.6, -15.2], [0, -1.6, 0, 18.4], [5.0, 0, 0, -17.5], [0, 0, 0, 1]], dtype=torch.float64
)
QUIET = LowFieldOptions(noise_scale=0.0, displacement="none")


def _inputs():
    """White matter for x < 0 and ventricle for x > 0, filling the grid, on a 1 mm source grid."""
    affine = torch.eye(4, dtype=torch.float64)
    affine[:3, 3] = -21.5
    labels = torch.full((44, 44, 44), 2)
    labels[22:] = 4
    white = labels == 2
    t1, t2 = torch.where(white, 300.0, 90.0), torch.where(white, 50.0, 200.0)
    return HighFieldInputs(t1, t2, affine, labels, affine)


def _convert(options, seed=3, contrast="T1w"):
    return convert_to_low_field(_inputs(), PROTOCOL, contrast, GRID, options=options, seed=seed)


def test_the_features_are_shares_and_images_over_white_matter():
    x = low_field_features(_inputs(), GRID, PROTOCOL.shape)
    inside = x[:, 2:-2, 4:-4]
    assert torch.allclose(inside[0, ..., :8], torch.ones(()), atol=1e-5)
    assert torch.allclose(inside[6, ..., 12:], torch.ones(()), atol=1e-5)
    assert torch.allclose(inside[8, ..., 12:], torch.tensor(0.3), atol=1e-5)
    assert torch.allclose(inside[9, ..., 12:], torch.tensor(4.0), atol=1e-5)


@pytest.mark.parametrize("contrast", ["T1w", "T2w"])
def test_without_noise_a_tissue_has_its_regression_value(contrast):
    made = _convert(QUIET, contrast=contrast)
    c = PROTOCOL.contrast(contrast).coefficients
    white, fluid = made["low_field"][4, 12, 4], made["low_field"][4, 12, 16]
    assert float(white) == pytest.approx(abs(c[0] + c[8] + c[9]), abs=1e-2)
    assert float(fluid) == pytest.approx(abs(c[6] + 0.3 * c[8] + 4.0 * c[9]), abs=1e-2)
    assert made["provenance"]["status"] == "SIMULATED"


def test_the_scalp_has_its_own_coefficients():
    """No label at x > 0: the images there count with the ``outside_*`` coefficients too."""
    x = _inputs()
    x = replace(x, labels=torch.where(x.labels == 4, 0, x.labels))
    made = convert_to_low_field(x, PROTOCOL, "T1w", GRID, options=QUIET, seed=1)
    c = PROTOCOL.contrast("T1w").coefficients
    expected = 0.3 * (c[8] + c[10]) + 4.0 * (c[9] + c[11])
    assert float(made["low_field"][4, 12, 16]) == pytest.approx(expected, abs=1e-2)


def test_the_target_is_the_own_contrast_of_the_3t_scan():
    assert float(_convert(QUIET)["target"][4, 12, 16]) == pytest.approx(0.3, abs=1e-4)
    assert float(_convert(QUIET, contrast="T2w")["target"][4, 12, 16]) == pytest.approx(
        4.0, abs=1e-3
    )


def test_the_target_grid_decides_whether_the_target_is_distorted():
    straight = _convert(QUIET)["target"]
    moved = replace(QUIET, displacement="random", displacement_rms_mm=3.0)
    scanner = _convert(moved)
    anatomy = _convert(replace(moved, target_grid="anatomy"))
    assert torch.equal(anatomy["target"], straight)
    assert not torch.allclose(scanner["target"], straight, atol=1e-2)
    assert torch.equal(scanner["low_field"], anatomy["low_field"])
    assert scanner["provenance"]["displacement_rms_mm"] == pytest.approx(3.0)
    assert anatomy["provenance"]["target_grid"] == "anatomy"


def test_a_seed_names_one_volume_and_the_noise_scale_its_size():
    noisy = replace(QUIET, noise_scale=1.0)
    clean, a, b = _convert(QUIET), _convert(noisy), _convert(noisy)
    assert torch.equal(a["low_field"], b["low_field"])
    assert not torch.equal(a["low_field"], _convert(noisy, seed=4)["low_field"])
    half = _convert(replace(QUIET, noise_scale=0.5))
    inner = (slice(None), slice(None), slice(2, 8))
    full_sd, half_sd = (
        float((v["low_field"] - clean["low_field"])[inner].std()) for v in (a, half)
    )
    assert half_sd == pytest.approx(0.5 * full_sd, rel=0.05)


def test_kspace_sampling_keeps_the_tissue_values_and_differs_at_the_edge():
    area = _convert(QUIET)["low_field"]
    cut = _convert(replace(QUIET, sampling="kspace"))["low_field"]
    assert float(cut[4, 12, 4]) == pytest.approx(float(area[4, 12, 4]), rel=0.03)
    assert not torch.allclose(cut, area, atol=1e-3)


def test_the_fitted_map_serves_its_own_protocol_only():
    fitted = replace(QUIET, displacement="fitted", displacement_protocol=PROTOCOL.name)
    record = _convert(fitted)["provenance"]
    assert record["displacement_people"] == PROTOCOL.people
    assert 1.5 < record["displacement_rms_mm"] < 3.0
    with pytest.raises(ValueError, match="does not transfer"):
        _convert(replace(fitted, displacement_protocol="another"))


@pytest.mark.parametrize(
    "bad",
    [
        {"sampling": "sinc"},
        {"displacement": "elastic"},
        {"target_grid": "both"},
        {"apodization": 0.5},
        {"sampling": "kspace", "apodization": 2.0},
        {"noise_scale": -1.0},
        {"noise_scale": float("nan")},
        {"displacement": "none", "displacement_rms_mm": 2.0},
        {"displacement_rms_mm": 0.0},
        {"displacement": "fitted"},
        {"displacement_protocol": "hyperfine_rc8_axial"},
    ],
)
def test_an_unknown_or_unread_option_raises(bad):
    with pytest.raises(ValueError):
        LowFieldOptions(**bad)


def test_a_label_map_without_white_matter_or_a_grid_off_the_head_raises():
    x = _inputs()
    with pytest.raises(ValueError, match="white matter"):
        low_field_features(replace(x, labels=torch.zeros_like(x.labels)), GRID, PROTOCOL.shape)
    # 12 mm still leaves voxels of pure white matter in view, too few of them.
    for shift in (12.0, 500.0):
        off = GRID.clone()
        off[0, 3] += shift
        with pytest.raises(ValueError, match="affines"):
            low_field_features(x, off, PROTOCOL.shape)


class _Step:
    """Doubles the image; provides what it is told to."""

    def __init__(self, *provides):
        self.provides = provides

    def refuse_use(self, *, contrast, protocol):
        self.use = (contrast, protocol)

    def __call__(self, volume, *, seed, brain):
        self.seen = volume
        return 2.0 * volume

    def stamp(self):
        return {"step": "double", "status": "SIMULATED"}


def _with(step, options=QUIET, contrast="T1w"):
    return convert_to_low_field(
        _inputs(), PROTOCOL, contrast, GRID, options=options, seed=3, learned=step
    )


def test_a_learned_contrast_replaces_the_regression_and_the_blur_stays():
    step = _Step("contrast")
    made = _with(step)
    assert step.use == ("T1w", PROTOCOL.name)
    assert float(made["low_field"][4, 12, 16]) == pytest.approx(0.6, abs=1e-2)
    assert float(made["low_field"][4, 12, 4]) == pytest.approx(2.0, abs=1e-2)
    record = made["provenance"]
    assert record["converter"]["step"] == "double" and record["contrast_fit"] is None
    assert record["blur_mm"] == PROTOCOL.contrast("T1w").blur_mm


def test_a_learned_blur_sees_the_regression_and_no_other_blur():
    step = _Step("resolution")
    made = _with(step)
    assert torch.equal(made["low_field"], 2.0 * step.seen)
    assert made["provenance"]["blur_mm"] is None and made["provenance"]["contrast_fit"]
    assert not torch.allclose(2.0 * step.seen, 2.0 * _convert(QUIET)["low_field"], atol=1e-3)


def test_noise_or_distortion_on_top_of_a_step_that_provides_it_raises():
    with pytest.raises(ValueError, match="already provides noise"):
        _with(_Step("noise"), LowFieldOptions(displacement="none"))
    with pytest.raises(ValueError, match="already provides geometry"):
        _with(_Step("geometry"), LowFieldOptions(noise_scale=0.0))
    _with(_Step("noise", "geometry"))


def test_without_a_step_the_record_has_no_trace_of_one():
    assert "converter" not in _convert(QUIET)["provenance"]


def test_the_47mt_protocol_says_what_it_lacks_and_refuses_an_unmeasured_distortion():
    protocol = replace(low_field_protocol("osi2one_47mt_tse"), shape=(8, 24, 20))

    def convert(options):
        return convert_to_low_field(_inputs(), protocol, "T2w", GRID, options=options, seed=1)

    record = convert(QUIET)["provenance"]
    assert record["field_t"] == 0.0466 and record["contrast_fit"]["people"] == 0
    assert "signal equation" in record["contrast_fit"]["kind"]
    assert {"blur", "displacement"} <= set(record["not_measured"])
    for lacking in (
        {"displacement": "random"},
        {"displacement": "fitted", "displacement_protocol": protocol.name},
    ):
        with pytest.raises(ValueError, match="no measured displacement"):
            convert(LowFieldOptions(noise_scale=0.0, **cast(dict[str, Any], lacking)))
    chosen = convert(replace(QUIET, displacement="random", displacement_rms_mm=1.0))
    assert chosen["provenance"]["displacement_rms_mm"] == pytest.approx(1.0)
