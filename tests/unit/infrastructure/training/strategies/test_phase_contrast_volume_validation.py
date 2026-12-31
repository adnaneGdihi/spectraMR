"""FlowVolumeAccumulator: streaming per-subject volume metrics from validation slices."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets.flow_synthetic import FlowSyntheticDataset
from spectramr.data.plane_spec.family_options import flow_synthetic_pair
from spectramr.infrastructure.training.strategies.phase_contrast_volume_validation import (
    PROJECTED_SUFFIX,
    FlowVolumeAccumulator,
)

GRID = (12, 16, 14)


def _val_slices():
    cfg = DataConfigSchema(
        dataset_type="flow_synthetic",
        phase_contrast={"enabled": True, "venc": 1.5},
        flow_synthetic={
            "enabled": True,
            "train_subjects": 1,
            "val_subjects": 2,
            "grid": GRID,
            "voxel_size_mm": (1.0, 1.0, 1.0),
            "frames": 3,
            "coils": 2,
            "noise_std": 0.0,
            "center_fraction": 0.2,
            "acceleration": 2.0,
        },
    )
    return flow_synthetic_pair(FlowSyntheticDataset, cfg, SeedPlan(master=0))[1]


def _stack(chunk: list[dict], key: str) -> torch.Tensor:
    return torch.stack([i[key] for i in chunk])


def _feed(
    acc: FlowVolumeAccumulator,
    items: list[dict],
    velocity_offset: float = 0.0,
    noise_std: float = 0.0,
    phases: bool = False,
) -> None:
    noise = torch.Generator().manual_seed(0)
    for start in range(0, len(items), 4):
        chunk = items[start : start + 4]

        def stack(key: str, chunk: list[dict] = chunk) -> torch.Tensor:
            return _stack(chunk, key)

        def mask(key: str, lead: int) -> torch.Tensor:
            """With a phase axis behind ``lead`` axes, as moving walls serve it."""
            held, frames = stack(key), stack("velocity").shape[2]
            return held.unsqueeze(lead).repeat_interleave(frames, lead) if phases else held

        acc.add(
            [i["subject_id"] for i in chunk],
            torch.tensor([i["slice_index"] for i in chunk]),
            torch.tensor([i["n_slices"] for i in chunk]),
            stack("voxel_size_mm"),
            {
                "velocity": stack("velocity")
                + velocity_offset
                + noise_std * torch.randn(stack("velocity").shape, generator=noise),
                "velocity_true": stack("velocity"),
                "vessel_mask": mask("vessel_mask", 1),
                "inlet_mask": mask("inlet_mask", 2),
                "outlet_mask": mask("outlet_mask", 2),
            },
        )


def test_complete_subjects_are_scored_and_freed() -> None:
    val = _val_slices()
    acc = FlowVolumeAccumulator()
    _feed(acc, [val[i] for i in range(len(val))])
    out = acc.finalize()
    assert out["val_velocity_rmse_roi_volume"] == pytest.approx(0.0, abs=1e-6)
    assert out["val_mass_conservation"] < 10.0
    assert out["val_divergence_normalised"] < 0.2
    assert acc.finalize() == {}  # finalize resets


def test_a_velocity_offset_shows_in_the_volume_rmse() -> None:
    val = _val_slices()
    acc = FlowVolumeAccumulator()
    _feed(acc, [val[i] for i in range(len(val))], velocity_offset=0.1)
    assert acc.finalize()["val_velocity_rmse_roi_volume"] == pytest.approx(0.1, rel=1e-4)


def test_masks_of_every_phase_that_are_the_same_score_as_one_mask() -> None:
    val = _val_slices()
    items = [val[i] for i in range(len(val))]
    one, each = FlowVolumeAccumulator(100.0), FlowVolumeAccumulator(100.0, moving=True)
    _feed(one, items, noise_std=0.1)
    _feed(each, items, noise_std=0.1, phases=True)
    want, got = one.finalize(), each.finalize()
    assert len(want) == 8 and set(got) == set(want)
    for name, value in want.items():
        assert got[name] == pytest.approx(value, rel=1e-5), name


def test_an_incomplete_subject_raises_at_finalize() -> None:
    val = _val_slices()
    acc = FlowVolumeAccumulator()
    _feed(acc, [val[i] for i in range(GRID[0] + 5)])  # subject 1 is cut after 5 slices
    with pytest.raises(RuntimeError, match=r"val-001.*5/12"):
        acc.finalize()


def test_reference_free_slices_are_not_scored() -> None:
    acc = FlowVolumeAccumulator()
    items = [_val_slices()[i] for i in range(GRID[0])]
    for item in items:
        acc.add(
            [item["subject_id"]],
            torch.tensor([item["slice_index"]]),
            torch.tensor([item["n_slices"]]),
            item["voxel_size_mm"][None],
            dict.fromkeys(
                ("velocity", "velocity_true", "vessel_mask", "inlet_mask", "outlet_mask")
            ),
        )
    assert acc.finalize() == {}


def test_the_projected_family_is_published_only_when_declared() -> None:
    val = _val_slices()
    items = [val[i] for i in range(len(val))]
    off, on = FlowVolumeAccumulator(), FlowVolumeAccumulator(projection_weight_mm2=100.0)
    _feed(off, items, noise_std=0.1)
    _feed(on, items, noise_std=0.1)
    plain, both = off.finalize(), on.finalize()
    assert not [k for k in plain if k.endswith(PROJECTED_SUFFIX)]
    assert {k + PROJECTED_SUFFIX for k in plain} == {k for k in both if k.endswith(PROJECTED_SUFFIX)}
    assert {k: both[k] for k in plain} == plain  # the primary numbers are untouched


def test_projecting_noisy_velocity_lowers_the_divergence_and_the_error() -> None:
    val = _val_slices()
    acc = FlowVolumeAccumulator(projection_weight_mm2=100.0)
    _feed(acc, [val[i] for i in range(len(val))], noise_std=0.1)
    out = acc.finalize()
    for name in ("val_divergence_normalised", "val_velocity_rmse_roi_volume"):
        assert out[name + PROJECTED_SUFFIX] < 0.9 * out[name]


def test_projecting_the_truth_does_not_raise_its_divergence() -> None:
    """The phantom's vessels cross the X faces; the projection must grade them as the metric does."""
    val = _val_slices()
    acc = FlowVolumeAccumulator(projection_weight_mm2=100.0)
    _feed(acc, [val[i] for i in range(len(val))])
    out = acc.finalize()
    assert out["val_divergence_normalised" + PROJECTED_SUFFIX] <= out["val_divergence_normalised"] + 1e-6
    assert out["val_velocity_rmse_roi_volume" + PROJECTED_SUFFIX] < 0.01


def test_a_single_slice_is_scored_on_flow_and_not_on_divergence() -> None:
    velocity = torch.zeros(1, 3, 2, 8, 8)
    velocity[:, 2, :, 2:6, 2:6] = 0.5
    lumen = (velocity[:, :, 0] > 0).float() * 4.0  # mm^2
    acc = FlowVolumeAccumulator()
    acc.add(
        ["p"], torch.tensor([0]), torch.tensor([1]), torch.tensor([[8.0, 2.0, 2.0]]),
        {
            "velocity": velocity * 1.5, "velocity_true": velocity, "vessel_mask": lumen[:, 2] > 0,
            "inlet_mask": lumen, "outlet_mask": None,
        },
    )  # fmt: skip
    out = acc.finalize()
    assert set(out) == {"val_velocity_rmse_roi_volume", "val_net_flow_error"}
    assert out["val_net_flow_error"] == pytest.approx(0.25 * 16 * 4)  # m/s x mm^2 = mL/s


def test_the_cut_ends_of_a_vessel_are_not_divergence() -> None:
    """A plug that ends inside the grid: its true velocity steps at the ends, and a source inside still shows."""

    def score(source: float) -> float:
        n = 12
        velocity = torch.zeros(1, 3, 1, n, n, n)
        ramp = 1.0 + source * torch.arange(n) + 0.1 * torch.arange(n)[:, None]
        velocity[0, 2, 0, 3:9, 3:9, 2:10] = ramp[3:9, None, 2:10].expand(6, 6, 8)
        acc = FlowVolumeAccumulator()
        fields = {"velocity": velocity, "velocity_true": velocity, "vessel_mask": velocity[:, 2, 0] != 0}
        for x in range(n):
            one = {k: v.select(v.ndim - 3, x) for k, v in fields.items()}
            one |= {"inlet_mask": None, "outlet_mask": None}
            acc.add(["p"], torch.tensor([x]), torch.tensor([n]), torch.ones(1, 3), one)
        return acc.finalize()["val_divergence_normalised"]

    assert score(0.0) == pytest.approx(0.0, abs=1e-6)
    assert score(0.1) == pytest.approx(0.5, abs=1e-5)


def test_velocity_error_of_the_reference_against_itself_is_zero() -> None:
    from spectramr.infrastructure.training.strategies.phase_contrast_volume_validation import (
        velocity_error,
    )

    images = torch.randn(1, 4, 2, 4, 4, dtype=torch.complex64)
    assert not velocity_error(images, images, torch.ones(1, 3)).any()
