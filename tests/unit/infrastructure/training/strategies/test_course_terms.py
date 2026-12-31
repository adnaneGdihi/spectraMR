import torch

from spectramr.infrastructure.training.strategies.course_terms import (
    baselines,
    changed_voxels,
    course_state,
    maps_of,
    scan_error,
)


def _state(t1=800.0, lesion=0.0):
    maps = torch.tensor([t1, 80.0, 0.7, 8e-4]).reshape(1, 4, 1, 1)
    return course_state(maps, torch.full((1, 1, 1, 1), lesion))


def test_state_round_trips_the_maps():
    maps = torch.tensor([800.0, 80.0, 0.7, 8e-4]).reshape(1, 4, 1, 1)
    assert torch.allclose(maps_of(_state()), maps)


def test_linear_extrapolates_the_log_change_by_the_ratio_of_the_intervals():
    before, now = _state(400.0), _state(800.0)
    out = baselines(now, before, torch.tensor([[60.0]]), torch.tensor([[30.0]]))
    assert torch.equal(out["nochange"], now)
    assert torch.allclose(maps_of(out["linear"])[0, 0], torch.tensor(3200.0))


def test_changed_voxels_and_scan_error():
    mask = torch.ones(1, 1, 1, 1)
    assert changed_voxels(_state(), _state(), mask).sum() == 0
    assert changed_voxels(_state(), _state(1200.0), mask).sum() == 1
    assert changed_voxels(_state(), _state(lesion=1.0), mask).sum() == 1
    protocols = [(500, 15, 0), (4000, 90, 1000)]
    assert scan_error(_state(), _state(), mask, protocols) == 0
    assert scan_error(_state(1200.0), _state(), mask, protocols) > 0


def test_a_course_reads_its_own_maps_whatever_else_has_a_unit():
    from spectramr.data.plane.datasets import _scanner_twin_course
    from spectramr.infrastructure.training.strategies.course_terms import COURSE_MAPS
    from spectramr.infrastructure.training.strategies.multi_param_terms import MAP_UNITS

    assert len(MAP_UNITS) > len(COURSE_MAPS)
    assert tuple(name.removesuffix("_ms") for name in _scanner_twin_course.MAPS) == COURSE_MAPS
