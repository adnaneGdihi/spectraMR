"""``KeptMeasurementCheck`` against ``data/transforms/kept_measurement.py``: a valid subject
passes unchanged, and each refusal raises the owner's exception and message."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.kept_measurement")

H, W, D = 12, 10, 2


def _valid(coils=3):
    g = torch.Generator().manual_seed(0)
    mask = torch.zeros(1, H, W, D)
    mask[:, H // 2 - 3 : H // 2 + 3] = 1
    return {
        "measured_kspace": ("scalar", torch.randn(2 * coils, H, W, D, generator=g)),
        "mask": ("label", mask),
        "sensitivity_complex": (
            "scalar",
            torch.randn(coils, H, W, D, generator=g, dtype=torch.complex64),
        ),
        "measurement_grid": torch.tensor([H, W]),
        "coil_maps_calibration": "kernel=6;acs_size=4;thresh=0.02",
        "kspace_log_scaled": False,
    }


def _both(entries):
    errors = []
    for mod, tio in ((owner, owner_tio), (P, T)):
        try:
            mod.KeptMeasurementCheck()(build(tio, entries))
            errors.append(None)
        except Exception as e:
            errors.append((type(e), str(e)))
    return errors


def test_a_valid_subject_passes_unchanged():
    entries = _valid()
    want = owner.KeptMeasurementCheck()(build(owner_tio, entries))
    got = P.KeptMeasurementCheck()(build(T, entries))
    assert_same(want, got)


def _variant(name):
    e = _valid()
    if name == "absent":
        del e["mask"]
    elif name == "no_grid":
        del e["measurement_grid"]
    elif name == "log":
        e["kspace_log_scaled"] = True
    elif name == "odd":
        e["measured_kspace"] = ("scalar", torch.randn(5, H, W, D))
    elif name == "one_coil":
        e["measured_kspace"] = ("scalar", torch.randn(2, H, W, D))
    elif name == "real_maps":
        e["sensitivity_complex"] = ("scalar", torch.randn(3, H, W, D))
    elif name == "off_grid":
        e["mask"] = ("label", torch.ones(1, H, W - 2, D))
    elif name == "depth":
        e["mask"] = ("label", torch.ones(1, H, W, D + 1))
    elif name == "window":
        e["coil_maps_calibration"] = "acs_size=8"
    elif name == "no_acs":
        e["coil_maps_calibration"] = "kernel=6"
    elif name == "bad_tag":
        e["coil_maps_calibration"] = "acs_size"
    elif name == "bad_int":
        e["coil_maps_calibration"] = "acs_size=four"
    elif name == "zero_acs":
        e["coil_maps_calibration"] = "acs_size=0"
    return e


@pytest.mark.parametrize(
    "name",
    [
        "absent",
        "no_grid",
        "log",
        "odd",
        "one_coil",
        "real_maps",
        "off_grid",
        "depth",
        "window",
        "no_acs",
        "bad_tag",
        "bad_int",
        "zero_acs",
    ],
)
def test_each_refusal_is_the_owners(name):
    want, got = _both(_variant(name))
    assert want == got
