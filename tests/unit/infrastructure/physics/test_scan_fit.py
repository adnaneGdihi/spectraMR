"""Planted faults are found from noisy k-space within their error bars, and what no scan tells is said."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from spectramr.infrastructure.physics.differentiable_scan import (
    Faults,
    NotPlayableError,
    Readouts,
    scan_kspace,
)
from spectramr.infrastructure.physics.scan_fit import (
    MeasuredScan,
    fit_scans,
    probabilities,
)
from spectramr.infrastructure.physics.scan_fit_model import Layout, Stage
from spectramr.infrastructure.physics.scan_lines import shot_groups
from spectramr.infrastructure.physics.scan_unknowns import UNKNOWNS, ScanState
from tests.unit.infrastructure.physics._small_scanner import (
    FIELD_T,
    FOV,
    N,
    sequence,
    small_slice,
)  # fmt: skip

TRUE = {
    "b0": torch.tensor([0.0, 15.0, -10.0, 5.0, 4.0, 0.0]),
    "gradient_delay": torch.tensor([4.0]),
    "motion": torch.tensor([0.5, 0.0, -1.0, 1.5, -1.0, 2.0]),
}


def measured(family: str, gen: torch.Generator, **true: torch.Tensor) -> MeasuredScan:
    reads = Readouts.of(sequence(family), FIELD_T, FOV / N)
    groups = shot_groups(reads, 2)
    state = ScanState(small_slice(1), reads, (N, N), Faults(groups=groups))
    for name, value in true.items():
        state = UNKNOWNS[name].apply(state, value)
    k = scan_kspace(state.one, state.reads, state.faults, matrix=(N, N))
    size = k.abs().max() / 200

    def noise(*shape: int) -> torch.Tensor:
        parts = [torch.randn(shape, generator=gen) for _ in range(2)]
        return size * torch.complex(*parts)

    gain = 0.7 + 0.4j  # of the receiver, unknown to the fit
    return MeasuredScan((k + noise(*k.shape)) * gain, reads, float(size) * abs(gain), groups)


def test_it_finds_the_fields_the_delay_and_the_movement_together():
    gen = torch.Generator().manual_seed(0)
    scans = [measured(f, gen, **TRUE) for f in ("spin_echo", "gradient_echo")]
    found = fit_scans(scans, small_slice(1), list(TRUE), matrix=(N, N))
    assert found.misfit[0] > 5.0 and found.misfit[1] == pytest.approx(1.0, abs=0.15)
    assert [len(found.estimates[n]) for n in TRUE] == [1, 1, 2]
    for name, true in TRUE.items():
        for one in found.estimates[name]:
            assert ((one.value.flatten() - true).abs() < 4.0 * one.error.flatten()).all(), name
    assert found.estimates["gradient_delay"][0].told.all()
    assert found.estimates["gradient_delay"][0].error.item() < 0.3
    assert found.states[0].one.b0_hz.shape == (N, N)


def test_an_unknown_that_no_scan_tells_keeps_its_error_bar():
    # A constant phase per time is lost in the free gain when every line is alike: a drift of the
    # field does nothing to the centre of a spin echo but blur, and with a short readout not even that.
    scan = measured("spin_echo", torch.Generator().manual_seed(1))
    reads = replace(scan.reads, dephasing=scan.reads.dephasing * 1e-3)
    scan = replace(scan, reads=reads)
    still = replace(small_slice(1), b0_hz=torch.zeros(N, N))
    found = fit_scans([scan], still, ["drift"], matrix=(N, N), iterations=2)
    (drift,) = found.estimates["drift"]
    assert not drift.told.any()
    assert (drift.error > 0.9 * 10.0).all()


def test_the_right_object_is_the_probable_one():
    gen = torch.Generator().manual_seed(2)
    scans = [measured("spin_echo", gen)]
    one = small_slice(1)
    wrong = replace(one, t1_ms=torch.full_like(one.t1_ms, 900.0))
    fits = [fit_scans(scans, o, ["b1"], matrix=(N, N), iterations=4) for o in (one, wrong)]
    assert probabilities(fits)[0] > 0.999
    assert probabilities([fits[1], fits[1]]) == pytest.approx([0.5, 0.5])


def test_wrong_requests_are_refused():
    scan = measured("spin_echo", torch.Generator().manual_seed(3))
    with pytest.raises(ValueError, match="not of"):
        fit_scans([scan], small_slice(1), ["shim"], matrix=(N, N))
    with pytest.raises(ValueError, match="twice"):
        fit_scans([scan], small_slice(1), ["b1", "b1"], matrix=(N, N))
    with pytest.raises(NotPlayableError, match="'ti'"):
        fit_scans([scan], small_slice(1), ["ti"], matrix=(N, N))
    empty = replace(small_slice(1), t2_ms=torch.zeros(N, N))
    with pytest.raises(NotPlayableError, match="no T1 or T2"):
        fit_scans([scan], empty, ["b1"], matrix=(N, N))
    broken = replace(scan, kspace=scan.kspace * float("nan"))
    with pytest.raises(ValueError, match="not finite"):
        fit_scans([broken], small_slice(1), ["b1"], matrix=(N, N))


def test_a_patient_who_lies_elsewhere_but_still_has_not_moved():
    away = torch.tensor([4.0, 0.0, 0.0, 4.0, 0.0, 0.0])
    scan = measured("spin_echo", torch.Generator().manual_seed(5), motion=away)
    (found,) = fit_scans([scan], small_slice(1), ["motion"], matrix=(N, N)).estimates["motion"]
    assert found.value[:, 0].tolist() == pytest.approx([4.0, 4.0], abs=0.4)


def test_a_setting_is_fitted_only_where_a_scan_has_it():
    gen = torch.Generator().manual_seed(6)
    scans = [measured(f, gen) for f in ("spin_echo", "fast_spin_echo")]
    found = fit_scans(scans, small_slice(1), ["te", "ti"], matrix=(N, N), iterations=2).estimates
    assert [one is None for one in found["te"]] == [False, True]
    assert [one is None for one in found["ti"]] == [True, False]


def test_outer_lines_start_from_the_pose_of_their_neighbours():
    # Read from one edge to the other, the first and the last group hold no line of the centre.
    poses = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 1.0], [5.0, -3.0, 4.0], [5.5, -4.0, 5.0]])
    one, reads = small_slice(1), Readouts.of(sequence("spin_echo"), FIELD_T, FOV / N)
    groups = shot_groups(reads, 4)
    k = scan_kspace(one, reads, Faults(poses=poses, groups=groups), matrix=(N, N))
    scan = MeasuredScan(k, reads, float(k.abs().max()) / 1000, groups)
    layout = Layout(["b1", "motion"], [(reads, 4)])
    sizes, cells = layout.sizes(one.t1_ms), one.pd.flatten().nonzero()[:, 0]
    early, late = (Stage([scan], one, layout, sizes, cells, (N, N), s) for s in (0.25, 1.0))
    assert [len(g) > 0 for g in early.parts[0].base.faults.groups] == [False, True, True, False]
    v = torch.cat([torch.ones(4), torch.arange(12.0)])
    told = late.carried(v, early)
    assert told[:4].tolist() == [1.0] * 4
    assert told[4:].view(4, 3)[:, 0].tolist() == [3.0, 3.0, 6.0, 6.0]
    assert late.carried(v, None).tolist() == v.tolist()
    (found,) = fit_scans([scan], one, ["motion"], matrix=(N, N)).estimates["motion"]
    torch.testing.assert_close(found.value, poses, atol=0.15, rtol=0)
