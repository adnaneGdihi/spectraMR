"""A rectangular grid: items of ``(ny, nx)``, with lines along ``ny``. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SEEDS = {
    "patient_class": "brain/healthy", "preset": "a", "patient_seed": 3, "item_seed": 5,
    "coil_seed": 1,
}  # fmt: skip


@pytest.mark.parametrize("item", ["scan", "session"])
@pytest.mark.parametrize("played", [False, True])
def test_the_item_has_the_declared_grid(item, played):
    names = ["t1w"] if item == "scan" else ["t1w", "pdw"]
    protocols = {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}}
    scanner = {"snr0": {"brain": 6.0}, "acceleration": 2.0, "center_fraction": 0.2}
    if played:
        scanner["concomitant"] = True
    config = ScannerTwinConfigSchema.model_validate(
        {
            "matrix": [48, 64], "fov_mm": {"brain": [180, 240]}, "patients": ["brain/healthy"],
            "n_coils": 2, "item": item, "protocols": {n: protocols[n] for n in names},
            "protocol_of": {"brain": names}, "scanners": {"a": scanner},
        }
    )  # fmt: skip
    built = TwinScanner(config, serves_kspace=item == "scan").build(
        "t1w" if item == "scan" else item, **SEEDS
    )
    assert built["input"].shape[-2:] == built["target"].shape[-2:] == (48, 64)
    assert torch.isfinite(built["input"].abs()).all() and built["input"].abs().max() > 0
    if item == "scan":
        assert built["mask"].shape == (1, 48, 64)
        rows = built["mask"][0].any(-1)
        assert rows.sum() < 48 and torch.equal(
            built["mask"][0], rows[:, None].float().expand(48, 64)
        )


def _scan(matrix, fov, family="spin_echo", anatomy="brain", **scanner):
    protocol = {"family": family, "tr_ms": 4000, "te_ms": 15}
    if family == "inversion_recovery":
        protocol["ti_ms"] = 500
    if family == "gradient_echo":
        protocol |= {"tr_ms": 200, "flip_deg": 30}
    return ScannerTwinConfigSchema.model_validate(
        {
            "matrix": matrix, "fov_mm": fov, "patients": [f"{a}/healthy" for a in fov],
            "n_coils": 2, "protocols": {"p": protocol}, "protocol_of": {a: ["p"] for a in fov},
            "scanners": {"a": {"snr0": dict.fromkeys(fov, 12.0), "acceleration": 1.0} | scanner},
        }
    )  # fmt: skip


@pytest.mark.parametrize("matrix", [32, [32, 48]])
@pytest.mark.parametrize("family", ["spin_echo", "gradient_echo", "inversion_recovery"])
def test_the_centre_line_is_read_in_the_pose_of_the_target(matrix, family, monkeypatch):
    from spectramr.data.plane.datasets import _scanner_twin_conditions as conditions

    motion = {"kind": "jitter", "translation_mm": 4.0, "reference_pose": "kspace_centre"}
    config = _scan(matrix, {"brain": [160, 240]}, family, errors={"motion": motion})
    seen, errors = [], conditions.input_errors

    def spy(condition, seq, seed, code):
        out = errors(condition, seq, seed, code)
        seen.append((out.errors.motion, code))
        return out

    monkeypatch.setattr(conditions, "input_errors", spy)
    TwinScanner(config, serves_kspace=True).build("p", **SEEDS)
    moved, code = seen[0]
    still = [i for i, d in enumerate(moved.translation_mm) if not any(d)]
    events = code.sequence.timeline()
    central = min(events, key=lambda e: float((e.k**2).sum(1).min()))
    first = events[0].repetition
    dummies = len(moved.translation_mm) - len(events)
    assert still == [central.repetition - first + dummies]


def test_the_coils_of_one_anatomy_are_not_those_of_another_width():
    coils = {"kind": "loop_ring", "radius_mm": 160.0, "loop_radius_mm": 60.0}
    config = _scan(32, {"brain": [200, 160], "knee": [200, 260]}, coils=coils, field_t=0.5)
    knee = SEEDS | {"patient_class": "knee/healthy"}
    cold = TwinScanner(config, serves_kspace=True).build("p", **knee)
    warm = TwinScanner(config, serves_kspace=True)
    warm.build("p", **SEEDS)
    assert torch.equal(warm.build("p", **knee)["input"], cold["input"])
