"""``data/layout_check.py``: a real batch against the route's declared layout, report mode."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data.layout_check import LayoutCheckConfigSchema
from spectramr.data.layout import ROUTE_LAYOUTS, Container, Depth
from spectramr.data.layout_check import CollationPlan, check_batch_layout
from spectramr.data.layout_check_session import BatchLayoutCheck, plan_from_loader, strict_refusal

pytestmark = pytest.mark.unit

_SQUEEZE = CollationPlan(
    squeeze_depth=True, flatten_3d_to_2d=False, slab=False, loader_patch_depth=1
)
_KEEP = CollationPlan(squeeze_depth=False, flatten_3d_to_2d=False, slab=False, loader_patch_depth=8)


def _conforming(route: str) -> tuple[dict, CollationPlan]:
    layout = ROUTE_LAYOUTS[route]
    channels = 2 if layout.complex_always else 1
    dtype = (
        torch.complex64 if layout.container is Container.DICT and layout.complex else torch.float32
    )
    if layout.depth is Depth.VOLUME:
        shape, plan = (2, channels, 4, 4, 3), _KEEP
    elif "depth" in layout.axes:
        shape, plan = (2, channels, 4, 4), _SQUEEZE
    else:
        shape, plan = (2, channels, *([4] * len(layout.axes))), _KEEP
    return {"input": torch.zeros(shape, dtype=dtype), "target": torch.zeros(shape)}, plan


@pytest.mark.parametrize("route", sorted(ROUTE_LAYOUTS))
def test_a_conforming_batch_has_no_mismatch_on_every_route(route):
    batch, plan = _conforming(route)
    report = check_batch_layout(ROUTE_LAYOUTS[route], batch, plan=plan)
    assert report.mismatch_count == 0, report.checks


def _verdict(route, batch, plan=_SQUEEZE, name="rank", **kw):
    return check_batch_layout(ROUTE_LAYOUTS[route], batch, plan=plan, **kw).checks[name]["verdict"]


def _x(*shape, dtype=torch.float32):
    return torch.zeros(shape, dtype=dtype)


PLANTED = [
    ("rank", "nifti", {"input": _x(1, 1, 2, 2, 2, 2), "target": _x(1)}, _KEEP),
    ("depth", "pde_synthetic", {"input": _x(1, 1, 4, 4, 4), "target": _x(1)}, _KEEP),
    (
        "complex_dtype",
        "nifti",
        {"input": _x(1, 1, 4, 4, dtype=torch.complex64), "target": _x(1)},
        _SQUEEZE,
    ),
    ("channel_parity", "m4raw", {"input": _x(1, 3, 4, 4), "target": _x(1)}, _SQUEEZE),
    (
        "container",
        "mrixfields",
        {"input": {"data": _x(1, 1, 4, 4), "affine": _x(4, 4)}, "target": _x(1)},
        _SQUEEZE,
    ),
    ("keys", "nifti", {"input": _x(1, 1, 4, 4)}, _SQUEEZE),
    (
        "kspace_scale_rows",
        "nifti",
        {"input": _x(1, 1, 4, 4), "target": _x(1), "kspace_scale": _x(2)},
        _SQUEEZE,
    ),
]


@pytest.mark.parametrize(("name", "route", "batch", "plan"), PLANTED, ids=[p[0] for p in PLANTED])
def test_a_planted_violation_is_a_mismatch(name, route, batch, plan):
    assert _verdict(route, batch, plan, name) == "mismatch"


@pytest.mark.parametrize(("name", "route", "batch", "plan"), PLANTED, ids=[p[0] for p in PLANTED])
def test_a_waiver_turns_the_mismatch_into_waived(name, route, batch, plan):
    report = check_batch_layout(ROUTE_LAYOUTS[route], batch, plan=plan, waived={name: "expected"})
    assert report.checks[name]["verdict"] == "waived"
    assert report.mismatch_count == 0


def test_scale_of_subject_length_on_folded_rows_is_tagged():
    fold = CollationPlan(False, True, False, None)
    batch = {"input": _x(6, 1, 4, 4), "target": _x(6), "kspace_scale": _x(2)}
    detail = check_batch_layout(ROUTE_LAYOUTS["nifti"], batch, plan=fold).checks[
        "kspace_scale_rows"
    ]
    assert detail["verdict"] == "mismatch" and "per_subject_on_folded_rows" in detail["detail"]


def test_a_native_complex_route_may_carry_complex_and_a_real_one_may_not_be_flagged_for_real():
    batch = {"input": _x(1, 1, 4, 4, dtype=torch.complex64), "target": _x(1)}
    assert _verdict("preprocessed", batch, name="complex_dtype") == "pass"
    assert (
        _verdict("kspace", {"input": _x(1, 2, 4, 4), "target": _x(1)}, name="complex_dtype")
        == "pass"
    )


def test_expand_depth_makes_rank_and_depth_not_decidable():
    batch = {"input": _x(1, 1, 4, 4), "target": _x(1)}
    for name in ("rank", "depth"):
        assert (
            _verdict("nifti_paired", batch, _KEEP, name, wrappers=("expand_depth",))
            == "not_decidable"
        )


def test_an_unqualified_plan_or_route_is_not_decidable_not_wrong():
    batch = {"input": _x(1, 1, 4, 4), "target": _x(1)}
    assert (
        check_batch_layout(None, batch, plan=_SQUEEZE).checks["rank"]["verdict"] == "not_decidable"
    )
    assert _verdict("nifti", batch, None) == "not_decidable"


@pytest.mark.parametrize("garbage", [None, [1, 2], "x", 3])
def test_garbage_is_a_checker_error_and_never_raises(garbage):
    check = BatchLayoutCheck("nifti")
    check.observe("train", garbage)
    assert check.record("train")["status"] == "checker_error"


def test_the_record_carries_declared_applied_and_observed():
    check = BatchLayoutCheck("nifti", {"depth": "reason"})
    check.observe(
        "val", {"input": _x(2, 1, 4, 4), "target": _x(2)}, wrappers=("split_padded_batches",)
    )
    rec = check.record("val")
    assert (
        rec["status"] == "ok" and rec["route"] == "nifti" and rec["waived"] == {"depth": "reason"}
    )
    assert rec["observed"]["input"] == {"shape": [2, 1, 4, 4], "dtype": "torch.float32"}
    assert rec["applied"] is None and rec["declared"]["container"] == "subject"
    assert set(rec["checks"]) >= {"rank", "depth", "keys"}


def test_a_second_observe_for_the_same_split_is_ignored():
    check = BatchLayoutCheck("nifti")
    check.observe("train", {"input": _x(2, 1, 4, 4), "target": _x(2)})
    first = check.record("train")
    check.observe("train", {"input": _x(9, 9, 9, 9, 9, 9)})
    assert check.record("train") is first and check.record("val") is None


def test_an_undeclared_route_is_recorded_as_such():
    check = BatchLayoutCheck("plugin_route")
    check.observe("train", {"input": _x(1, 1, 4, 4), "target": _x(1)})
    rec = check.record("train")
    assert rec["declared"] == "undeclared" and rec["mismatch_count"] == 0


def test_the_plan_is_read_from_the_collate_function_the_loader_runs():
    from torch.utils.data import DataLoader, TensorDataset

    from spectramr.data.plane.collation.image import ImageCollateStrategy, SlabCollateStrategy
    from spectramr.data.plane.collation.precision_guard import guard_collate

    data = TensorDataset(torch.zeros(1))
    image = guard_collate(ImageCollateStrategy(squeeze_depth_dim=True).collate)
    assert plan_from_loader(DataLoader(data, collate_fn=image), 1) == CollationPlan(
        True, False, False, 1
    )
    slab = guard_collate(SlabCollateStrategy(flat_input=True).collate)
    assert plan_from_loader(DataLoader(data, collate_fn=slab), 8) == CollationPlan(
        False, False, True, 8
    )
    assert plan_from_loader(DataLoader(data), 1) is None


def test_schema_refuses_an_unknown_invariant_and_an_empty_reason():
    assert LayoutCheckConfigSchema(expected_mismatches={"rank": "why"}).waivers() == {"rank": "why"}
    for bad in ({"no_such_check": "x"}, {"rank": ""}):
        with pytest.raises(ValueError):
            LayoutCheckConfigSchema(expected_mismatches=bad)
    with pytest.raises(ValueError):
        LayoutCheckConfigSchema(unknown=1)


def test_strict_hook_refuses_only_a_listed_invariant(monkeypatch):
    from spectramr.data import layout_check_session as mod

    trace = {
        "train": {"batch_layout": {"checks": {"rank": {"verdict": "mismatch", "detail": "d"}}}}
    }
    assert strict_refusal(trace) is None
    monkeypatch.setattr(mod, "STRICT_INVARIANTS", frozenset({"rank"}))
    assert "rank" in strict_refusal(trace)
    check = BatchLayoutCheck("nifti")
    check._plans["train"] = _KEEP
    with pytest.raises(Exception, match="rank"):
        check.observe("train", {"input": _x(1, 1, 2, 2, 2, 2), "target": _x(1)})


def test_a_director_build_with_a_waiver_hands_it_to_the_check(tmp_path):
    # Reads the record through the check, not through split_provenance, whose type differs by PR.
    from tests.unit.infrastructure.builders.directors.test_data_pipeline_director_unapplied_knobs import (
        _build,
        _settings,
    )

    settings = _settings(tmp_path, "  layout_check: {expected_mismatches: {rank: why}}\n")
    director = _build(settings)
    assert director.batch_layout_check.waived == {"rank": "why"}
