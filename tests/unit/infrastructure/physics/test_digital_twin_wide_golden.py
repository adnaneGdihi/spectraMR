"""Wide characterisation golden: the twin branches ``test_digital_twin_simulator_golden`` skips.

Multi-coil embedding, the water-only marker, per-channel priors, stacks, a scanner profile,
an external B0 map, registry-only axes, ``isolated`` / ``at_acceleration``, local severity
axes, the ``last_*`` captures, ``realised_levels`` and seed replay, so the split of
``digital_twin_simulator`` reproduces them. Floats use ``assert_close`` (other SIMD lanes).
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, regenerating

GOLDEN = GOLDEN_ROOT / "digital_twin" / "outputs_wide.pt"
H = W = 16
SNR_DB = 30.0
SEED = 3
_OFF = {"enable_motion": False, "enable_b0": False, "enable_b1": False}
_ALL_ON = {
    "enable_motion": True,
    "enable_b0": True,
    "enable_b1": True,
    "enable_undersampling": True,
    "enable_gibbs": True,
    "enable_chemical_shift": True,
    "enable_eddy_current": True,
    "enable_spike_noise": True,
    "enable_rf_zipper": True,
    "enable_rf_crosstalk": True,
    "enable_b0_distortion": True,
    "enable_gradient_nonlinearity": True,
    "enable_magic_angle": True,
    "mask_axis": "phase",
    "phase_encode_axis": -1,
    "acceleration": 4.0,
}
_CART = {"cartesian_undersamp": {"start": 2, "end": 16, "schedule": "log"}}


def _twin_cls():
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    return DigitalTwinSimulator


def _noise(*shape: int, seed: int = 11) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _geom(mode: str):
    from spectramr.infrastructure.physics.degradations.geometry import (
        AcquisitionGeometry,
        AcquisitionMode,
    )

    return AcquisitionGeometry(mode=AcquisitionMode(mode), voxel_mm=None)


def _twin(off=False, **kw):
    return _twin_cls()(im_size=(H, W), **{**(_OFF if off else {}), **kw})


def _run(twin, x, **kw):
    kw.setdefault("snr_target", SNR_DB)
    kw.setdefault("seed", SEED)
    return twin(x, **kw)


def _forward_cases(out: dict[str, torch.Tensor]) -> None:
    x1, x3, smaps = _noise(2, 1, H, W), _noise(2, 3, H, W), _noise(1, 3, H, W, seed=5)
    vol = _noise(2, 1, 3, H, W, seed=4)
    for name, twin, x, kw in (
        ("allon_single", _twin(**_ALL_ON), x1, {}),
        ("allon_markers_cf05", _twin(**_ALL_ON), x1, {"corruption_factor": 0.5}),
        ("multicoil_markers", _twin(**_ALL_ON), x3, {"coil_sensitivities": smaps}),
        ("multicoil_degonly", _twin(**_ALL_ON), x3, {"coil_sensitivities": smaps}),
        ("multicontrast", _twin(**_ALL_ON, per_channel_marker_prior=True), x3, {}),
        (
            "water_only",
            _twin(off=True, enable_chemical_shift=True, marker_is_water_only=True),
            x1,
            {},
        ),
        (
            "water_only_multicoil",
            _twin(off=True, marker_is_water_only=True),
            x3,
            {"coil_sensitivities": smaps},
        ),
        ("elastic", _twin(off=True, enable_motion=True, motion_type="elastic"), x1, {}),
        (
            "composite_motion",
            _twin(off=True, enable_motion=True, motion_composite=["rigid", "periodic"]),
            x1,
            {},
        ),
        ("registry_axes", _twin(off=True, progressive_degradations=["bias", "rician"]), x1, {}),
        (
            "severity_axes",
            _twin(
                off=True,
                progressive_degradations=list(_CART),
                severity_axes=_CART,
                mask_axis="phase",
                phase_encode_axis=-1,
            ),
            x1,
            {},
        ),
        (
            "multislice_native",
            _twin(off=True, enable_motion=True, enable_b0=True, enable_gibbs=True),
            vol,
            {"geometry": _geom("multislice_2d")},
        ),
        (
            "multislice_coherent",
            _twin(off=True, enable_motion=True, coherent_3d_motion=True),
            vol,
            {"geometry": _geom("multislice_2d")},
        ),
        ("volume_noise", _twin(off=True), vol, {"geometry": _geom("volume_3d")}),
    ):
        deg = name not in (
            "allon_markers_cf05",
            "multicoil_markers",
            "water_only",
            "water_only_multicoil",
            "multicontrast",
        )
        res = _run(twin, x, degradation_only=deg, **kw)
        for label, t in zip(("corrupted", "marker", "clean"), res, strict=True):
            out[f"forward|{name}|{label}"] = t
        for attr in (
            "last_undersampling_mask",
            "last_b0_field",
            "last_pe_shift_field",
            "last_elastic_displacement_px",
        ):
            if getattr(twin, attr) is not None:
                out[f"forward|{name}|{attr}"] = getattr(twin, attr).float()


def _profile_cases(out: dict[str, torch.Tensor]) -> None:
    from spectramr.infrastructure.physics.scanner_presets import FASTMRI_3T

    x, field = _noise(2, 1, H, W), torch.full((1, 1, H, W), 40.0)
    twin = _twin(
        off=True, enable_b0_distortion=True, enable_chemical_shift=True, scanner_profile=FASTMRI_3T
    )
    out["profile|forward"] = _run(twin, x, degradation_only=True)[0]
    twin = _twin(
        off=True, enable_b0_distortion=True, enable_b0=True, scanner_profile=replace(FASTMRI_3T)
    )
    out["profile|external_b0"] = _run(twin, x, degradation_only=True, external_b0_field=field)[0]
    out["profile|b0_field"] = twin.last_b0_field.float()
    twin = _twin(off=True, enable_b0_distortion=True)
    out["external_b0|no_profile"] = _run(twin, x, degradation_only=True, external_b0_field=field)[0]


def _scope_cases(out: dict[str, torch.Tensor]) -> None:
    x = _noise(2, 1, H, W)
    axes = ["motion", "b0", "noise", "undersampling"]
    kw = {
        **_OFF,
        "enable_motion": True,
        "enable_b0": True,
        "enable_undersampling": True,
        "acceleration": 4.0,
        "mask_axis": "y",
    }
    twin = _twin(
        **kw, progressive_degradations=axes, degradation_ranges=dict.fromkeys(axes, (0.1, 1.0))
    )
    with twin.isolated("motion"):
        out["scope|isolated_motion"] = _run(twin, x, degradation_only=True, corruption_factor=0.5)[
            0
        ]
    with twin.at_acceleration(8.0):
        out["scope|at_acceleration8"] = _run(twin, x, degradation_only=True)[0]
    out["scope|degrade_at"] = twin.degrade_at(x, 3, 10, snr_target=SNR_DB, seed=SEED)
    a = _run(twin, x, degradation_only=True, seed=9)[0]
    out["scope|seed_replay"] = a
    assert torch.equal(a, _run(twin, x, degradation_only=True, seed=9)[0])


def _records() -> dict[str, object]:
    twin = _twin(**_ALL_ON, progressive_degradations=["motion", "bias"], severity_axes=None)
    rec = twin.realised_levels(ood_accelerations=[8.0, 16.0])
    sev = _twin(
        off=True,
        progressive_degradations=list(_CART),
        severity_axes=_CART,
        mask_axis="phase",
        phase_encode_axis=-1,
    )
    return {
        "realised_levels": json.loads(json.dumps(rec, sort_keys=True)),
        "severity_axes_provenance": json.loads(
            json.dumps(sev.severity_axes_provenance(), sort_keys=True)
        ),
        "state_dict_keys": sorted(twin.state_dict()),
        "undersampling_line_count": twin.undersampling_line_count,
    }


def _cases() -> dict[str, object]:
    tensors: dict[str, torch.Tensor] = {}
    _forward_cases(tensors)
    _profile_cases(tensors)
    _scope_cases(tensors)
    return {
        "tensors": {k: v.detach().clone().contiguous() for k, v in tensors.items()},
        "records": _records(),
    }


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def expected() -> dict[str, object]:
    if regenerating():
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_cases(), GOLDEN)
        pytest.skip(f"regenerated {GOLDEN}")
    if not Path(GOLDEN).is_file():
        pytest.fail(f"golden fixture {GOLDEN} is missing. {REGEN_HINT}")
    return torch.load(GOLDEN, weights_only=True)


def _compare(got: dict[str, object], want: dict[str, object]) -> list[str]:
    assert sorted(got["tensors"]) == sorted(want["tensors"]), f"case set changed. {REGEN_HINT}"
    drift = [f"records.{k}" for k in want["records"] if got["records"][k] != want["records"][k]]
    for name, ref in want["tensors"].items():
        try:
            torch.testing.assert_close(got["tensors"][name], ref, rtol=1e-5, atol=1e-6)
        except AssertionError as exc:
            drift.append(f"{name}: {str(exc).splitlines()[0]}")
    return drift


def test_wide_outputs_match_golden(expected) -> None:
    drift = _compare(_cases(), expected)
    assert not drift, f"twin outputs drifted: {drift}. {REGEN_HINT}"


def _drifted(expected, patch) -> list[str]:
    with pytest.MonkeyPatch.context() as mp:
        patch(mp)
        return _compare(_cases(), expected)


def test_dropped_receiver_noise_turns_it_red(expected) -> None:
    def patch(mp):
        mp.setattr(_twin_cls(), "_add_receiver_noise", lambda self, kspace, *a, **k: kspace)

    assert _drifted(expected, patch)


def test_a_reordered_noise_draw_turns_it_red(expected) -> None:
    cls = _twin_cls()
    original = cls._add_receiver_noise

    def patch(mp):
        def noise_after_a_draw(self, *a, **k):
            torch.rand(1)
            return original(self, *a, **k)

        mp.setattr(cls, "_add_receiver_noise", noise_after_a_draw)

    assert any(d.startswith("forward|allon_single") for d in _drifted(expected, patch))


def test_a_dropped_water_only_branch_turns_it_red(expected) -> None:
    cls = _twin_cls()
    original = cls.__init__

    def patch(mp):
        def init(self, *a, **k):
            k["marker_is_water_only"] = False
            original(self, *a, **k)

        mp.setattr(cls, "__init__", init)

    assert any(d.startswith("forward|water_only") for d in _drifted(expected, patch))
