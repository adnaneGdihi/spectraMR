"""Characterisation goldens for what ``check_mask_golden`` misses (G2, G3, G4).

The gate hashes ``(1, 256, 256)`` CPU masks only. These pin multi-channel and non-square
masks, the schedule inverse, the centre-floor tables, the
registry resolution and the ``LearnedPatternAccelerator`` file branches. Regenerate with
``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended behaviour change.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.sampling import (
    SUPPORTED_ACCELERATION_TYPES,
    family_nests_by_construction,
    family_reads_density_power,
    family_reads_line_axis,
    guaranteed_core_kind,
    kwarg_vocabulary,
)
from spectramr.infrastructure.physics.sampling import registry as registry_mod
from tests.fixtures.golden_compare import check_golden, golden_mismatch

from ._sampling_golden import build, mask_record, outcome

SCHEDULES = ("linear", "polynomial", "exponential", "step", "power_law")
PATH_G2 = "sampling/accelerator_extras.json"
PATH_G3 = "sampling/registry_snapshot.json"


def _g2() -> dict:
    out: dict = {"masks": {}, "inverse": {}, "factor": {}, "center": {}, "core": {}}
    for name in SUPPORTED_ACCELERATION_TYPES:
        for shape in ((2, 96, 80), (1, 64, 48)):
            for t in (0, 3, 7):
                key = f"{name}|{'x'.join(map(str, shape))}|t{t}"
                out["masks"][key] = outcome(
                    lambda name=name, shape=shape, t=t: mask_record(
                        build(
                            name, center_fraction=0.08, min_center_fraction=0.02
                        ).get_acceleration_mask(shape, t)
                    )
                )
    for sched in SCHEDULES:
        acc = build("variable_density", acceleration_schedule=sched, schedule_power=3.0).accelerator
        out["factor"][sched] = [acc.get_acceleration_factor(t) for t in range(8)]
        out["inverse"][sched] = {
            f"R{r:g}": outcome(lambda r=r, acc=acc: acc.timestep_for_acceleration(r))
            for r in (1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 40.0)
        }
        out["center"][sched] = {
            "core": acc._guaranteed_core_fraction(0.08),
        }
    out["center"]["floor_raises"] = outcome(
        lambda: build("variable_density", max_acceleration=32.0, min_center_fraction=0.5)
    )
    for axis in (None, "y", "x"):
        out["core"][f"density_nested|{axis}"] = outcome(
            lambda axis=axis: mask_record(
                build(
                    "density_nested", center_fraction=0.08, line_axis=axis
                ).accelerator.guaranteed_core_lines(96, 80, torch.device("cpu"))
            )
        )
    return out


def test_accelerator_extras_match_the_golden() -> None:
    check_golden(PATH_G2, _g2())


def test_the_extras_golden_goes_red_on_a_changed_mask_or_inverse() -> None:
    """Rule 15: a flipped channel mask and a moved inverse rung are caught."""
    record = _g2()
    key = next(k for k, v in record["masks"].items() if "sha" in v and "|2x96x80|" in k)
    masks = {**record["masks"], key: {**record["masks"][key], "sha": "0"}}
    assert golden_mismatch(PATH_G2, {**record, "masks": masks})
    inverse = {**record["inverse"], "linear": {**record["inverse"]["linear"], "R2": 99}}
    assert golden_mismatch(PATH_G2, {**record, "inverse": inverse})


def _g3() -> dict:
    registry = registry_mod._ACCELERATOR_REGISTRY
    resolved = {}
    for name in sorted(registry):
        entry = registry[name]
        if isinstance(entry, dict):
            cls = entry["class"]
            resolved[name] = cls if isinstance(cls, str) else cls.__qualname__
        else:
            resolved[name] = entry.__qualname__
    return {
        "supported": list(SUPPORTED_ACCELERATION_TYPES),
        "classes": resolved,
        "queries": {
            n: [
                outcome(lambda n=n, q=q: q(n))
                for q in (
                    family_reads_line_axis,
                    family_reads_density_power,
                    guaranteed_core_kind,
                    family_nests_by_construction,
                )
            ]
            for n in SUPPORTED_ACCELERATION_TYPES
        },
        "vocabulary": sorted(kwarg_vocabulary._accelerator_kwarg_vocabulary()),
        "accepted": {
            n: sorted(
                kwarg_vocabulary._accepted_accelerator_kwargs(
                    registry_mod._resolve_accelerator_cls(registry[n], n)
                )
            )
            for n in SUPPORTED_ACCELERATION_TYPES
            if n != "multi_mask"
        },
    }


def test_registry_snapshot_matches_the_golden() -> None:
    check_golden(PATH_G3, _g3())


def test_the_registry_golden_goes_red_on_a_retargeted_family_or_a_dropped_name() -> None:
    """Rule 15: a family resolving to another class and a missing name are both caught."""
    record = _g3()
    classes = {**record["classes"], "radial": "UniformCartesianKSpaceAccelerator"}
    assert golden_mismatch(PATH_G3, {**record, "classes": classes})
    assert golden_mismatch(PATH_G3, {**record, "supported": record["supported"][1:]})


@pytest.fixture
def pattern_dir(tmp_path):
    full = torch.zeros(1, 16, 12, dtype=torch.bool)
    full[:, ::3, :] = True
    torch.save(full, tmp_path / "p.pt")
    np.save(tmp_path / "p.npy", full.numpy())
    small = torch.zeros(1, 8, 6, dtype=torch.bool)
    small[:, ::2, ::2] = True
    torch.save(small, tmp_path / "small.pt")
    (tmp_path / "bad.pt").write_bytes(b"not a tensor")
    (tmp_path / "p.txt").write_text("x")
    return tmp_path


def _learned(path: str):
    return build("learned_pattern", pattern_path=path).get_acceleration_mask((1, 16, 12), 2)


def test_learned_pattern_file_branches(pattern_dir) -> None:
    pt, npy = _learned(str(pattern_dir / "p.pt")), _learned(str(pattern_dir / "p.npy"))
    assert torch.equal(pt, npy) and int(pt.sum()) == 6 * 12
    resized = _learned(str(pattern_dir / "small.pt"))
    assert resized.shape == (1, 16, 12) and resized.dtype == torch.bool
    assert (
        mask_record(resized)["ones"] == 48
    )  # 12 set bins of the 8x6 grid, each doubled in both axes
    for bad in ("bad.pt", "p.txt"):
        with pytest.raises(ValueError, match="learned_pattern"):
            _learned(str(pattern_dir / bad))
    with pytest.raises(ValueError, match="needs pattern_path"):
        build("learned_pattern").get_acceleration_mask((1, 16, 12), 2)
