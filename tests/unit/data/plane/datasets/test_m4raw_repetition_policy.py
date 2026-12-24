"""The plane ``M4RawRepetitionDataset``'s construction-time contracts: an unknown coil mode or
``nex_fallback`` raises, leave-one-out refuses a group with fewer than three repetitions unless
``all_reps`` is declared, and ``use_repetitions=False`` or no leave-one-out has nothing to refuse."""

from __future__ import annotations

import pytest

from tests.unit.data.plane.datasets.test_m4raw import _write

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)


def _build(tmp_path, *, n_reps: int, **kw):
    files = [_write(tmp_path / f"2022_T1{rep:02d}.h5", rep) for rep in range(1, n_reps + 1)]
    return plane_mod.M4RawRepetitionDataset(
        files, single_contrast=True, coil_processing_mode="none", **kw
    )


@pytest.mark.parametrize("bad", ["bad_mode", "rss_kspace", "magnitude", "RSS", "auto"])
def test_an_unknown_coil_processing_mode_raises(bad):
    with pytest.raises(ValueError, match="coil_processing_mode"):
        plane_mod.M4RawRepetitionDataset([], coil_processing_mode=bad)


@pytest.mark.parametrize("mode", ["none", "rss", "flatten"])
def test_every_served_coil_mode_constructs_over_an_empty_list(mode):
    assert len(plane_mod.M4RawRepetitionDataset([], coil_processing_mode=mode)) == 0


def test_a_split_target_refuses_the_acquired_support_field():
    kw = {
        "single_contrast": True,
        "coil_processing_mode": "rss",
        "target_mode": "r2r",
        "n2n_pairing": "ordered",
    }
    with pytest.raises(ValueError, match="split derivative"):
        plane_mod.M4RawRepetitionDataset([], phase_encode_axis=-1, **kw)
    plane_mod.M4RawRepetitionDataset([], **kw)


def test_an_unknown_nex_fallback_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown nex_fallback"):
        _build(tmp_path, n_reps=3, nex_target_exclude_input=True, nex_fallback="warn")


@pytest.mark.parametrize("mode", [None, "phase_aligned_mean"])
def test_leave_one_out_refuses_a_two_repetition_group_at_construction(tmp_path, mode):
    kw = {} if mode is None else {"target_mode": mode}
    with pytest.raises(ValueError, match=r"fewer than 3 repetitions"):
        _build(tmp_path, n_reps=2, nex_target_exclude_input=True, **kw)


def test_leave_one_out_constructs_when_every_group_has_three_repetitions(tmp_path):
    ds = _build(tmp_path, n_reps=3, nex_target_exclude_input=True)
    assert len(ds) == 1


def test_the_declared_all_reps_fallback_accepts_the_two_repetition_group(tmp_path):
    ds = _build(tmp_path, n_reps=2, nex_target_exclude_input=True, nex_fallback="all_reps")
    assert ds[0] is not None


def test_without_leave_one_out_a_two_repetition_group_serves_as_before(tmp_path):
    assert _build(tmp_path, n_reps=2, nex_target_exclude_input=False)[0] is not None


def test_use_repetitions_false_skips_the_leave_one_out_check(tmp_path):
    ds = _build(tmp_path, n_reps=2, use_repetitions=False, nex_target_exclude_input=True)
    assert ds[0] is not None
