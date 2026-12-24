"""The run's patch plan: loader patch, post-twin crop, slice size and auto resolution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.data.plane_spec.patch_plan import (
    PatchPlan,
    largest_slice,
    plan_patch,
    resolved_loader_patch,
    twin_enabled,
)


def _sampling(patch=(256, 256, 1), slice_size=None, truncation=None):
    return SimpleNamespace(patch_size=patch, slice_size=slice_size, kspace_truncation=truncation)


def _kspace(h, w, slices=18):
    return {"primary_path": "a.h5", "shape": [slices, 4, h, w]}


def test_without_a_twin_the_loader_samples_the_declared_patch() -> None:
    plan = plan_patch(_sampling((64, 64, 1)), twin=False, records=[_kspace(256, 256)])
    assert plan == PatchPlan(
        (64, 64, 1), None, "declared", (256, 256), "records", declared_patch=(64, 64, 1)
    )
    assert not plan.pads_smaller_slices


def test_the_plan_record_holds_only_what_the_config_declares() -> None:
    plan = plan_patch(_sampling((64, 64, 1)), twin=False, records=[_kspace(256, 256)])
    assert plan.plan_record() == plan_patch(_sampling((64, 64, 1)), twin=False).plan_record()
    assert set(plan.plan_record()).isdisjoint(plan.resolution())
    assert plan.record() == {**plan.plan_record(), **plan.resolution()}


def test_a_twin_patch_equal_to_the_slice_is_unchanged() -> None:
    plan = plan_patch(_sampling(), twin=True, records=[_kspace(256, 256)] * 3)
    assert plan.loader_patch == (256, 256, 1) and plan.post_twin_crop is None
    assert plan.pads_smaller_slices


def test_a_twin_patch_below_the_slice_crops_after_the_twin() -> None:
    plan = plan_patch(_sampling((192, 192, 1)), twin=True, records=[_kspace(204, 204)])
    assert plan.loader_patch == (204, 204, 1) and plan.post_twin_crop == (192, 192)


def test_a_twin_serves_the_largest_slice_of_varying_sizes() -> None:
    records = [_kspace(256, 240), _kspace(240, 256)]
    assert largest_slice(records) == (256, 256)
    plan = plan_patch(_sampling((128, 128, 1)), twin=True, records=records)
    assert plan.loader_patch == (256, 256, 1) and plan.post_twin_crop == (128, 128)


def test_a_twin_without_shapes_needs_a_declared_slice() -> None:
    no_shape = [{"stack": "a.nii.gz", "b0_map": "b.nii.gz"}]
    with pytest.raises(ValueError, match=r"declare data\.sampling\.slice_size"):
        plan_patch(_sampling(), twin=True, records=no_shape)
    plan = plan_patch(_sampling(slice_size=(240, 240)), twin=True, records=no_shape)
    assert plan.loader_patch == (256, 256, 1) and plan.slice_source == "declared"


def test_a_declared_slice_that_disagrees_with_the_records_is_refused() -> None:
    with pytest.raises(ValueError, match="disagrees"):
        plan_patch(_sampling(slice_size=(200, 200)), twin=True, records=[_kspace(256, 256)])


def test_auto_takes_the_resolver_choice_and_records_it() -> None:
    seen = []

    def resolver(slice_hw):
        seen.append(slice_hw)
        return (96, 96), {"budget_bytes": 7}

    plan = plan_patch(_sampling("auto"), twin=True, records=[_kspace(256, 256)], auto=resolver)
    assert seen == [(256, 256)]
    assert plan.loader_patch == (256, 256, 1) and plan.post_twin_crop == (96, 96)
    assert plan.record()["auto"] == {"budget_bytes": 7} and plan.source == "auto"
    plan = plan_patch(_sampling("auto"), twin=False, records=[_kspace(256, 256)], auto=resolver)
    assert plan.loader_patch == (96, 96, 1)


def test_auto_without_a_resolver_or_a_slice_is_refused() -> None:
    with pytest.raises(ValueError, match="needs a resolver"):
        plan_patch(_sampling("auto"), twin=False, records=[_kspace(64, 64)])
    with pytest.raises(ValueError, match="patch_size: auto"):
        plan_patch(_sampling("auto"), twin=False, records=[], auto=lambda s: ((16, 16), {}))


def test_a_loader_without_a_plan_refuses_auto() -> None:
    assert resolved_loader_patch(_sampling((32, 32, 1))) == (32, 32, 1)
    assert resolved_loader_patch(_sampling("auto"), (64, 64, 1)) == (64, 64, 1)
    with pytest.raises(ValueError, match="patch plan"):
        resolved_loader_patch(_sampling("auto"))


def test_a_reader_outside_the_plan_refuses_auto_by_name() -> None:
    from spectramr.data.plane_spec.patch_plan import declared_patch_size

    assert declared_patch_size(_sampling((32, 32, 1)), "x") == (32, 32, 1)
    with pytest.raises(ValueError, match="the PINN strategy does not read"):
        declared_patch_size(_sampling("auto"), "the PINN strategy")


def test_truncation_is_the_slice_and_is_in_the_record():
    plan = plan_patch(
        _sampling(patch=(64, 64, 1), truncation=(64, 48)), twin=True, records=[_kspace(256, 256)]
    )
    assert plan.slice_size == (64, 48) and plan.slice_source == "kspace_truncation"
    assert plan.record()["kspace_truncation"] == [64, 48]


def test_a_truncation_and_a_patch_of_the_same_w_h_are_the_same_matrix():
    plan = plan_patch(
        _sampling(patch=(64, 32, 1), truncation=(64, 32)), twin=True, records=[_kspace(256, 256)]
    )
    assert (
        plan.slice_size == (64, 32)
        and plan.loader_patch == (64, 32, 1)
        and plan.post_twin_crop is None
    )


def test_truncation_beyond_the_records_slice_raises():
    with pytest.raises(ValueError, match="exceeds the largest slice"):
        plan_patch(_sampling(truncation=(300, 64)), twin=False, records=[_kspace(256, 256)])


@pytest.mark.parametrize(
    ("settings", "enabled"),
    [
        (SimpleNamespace(), False),
        (SimpleNamespace(physics=SimpleNamespace(digital_twin=None)), False),
        (
            SimpleNamespace(physics=SimpleNamespace(digital_twin=SimpleNamespace(enabled=True))),
            True,
        ),
    ],
)
def test_the_twin_is_on_only_when_physics_digital_twin_enables_it(settings, enabled):
    assert twin_enabled(settings) is enabled
