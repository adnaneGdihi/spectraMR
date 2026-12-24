"""Parity of the plane ``M4RawRepetitionDataset`` (single-contrast route) with its owner on small
synthetic repetition groups: length, index records and order, and per item the same keys in the
same order, image classes, tensor sharing, dtypes, shapes, bytes (allclose where a phase rotation
or the RSS combine runs) and affines; the owner's errors and skips; refusals of what is not
ported."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.core import snapshot_trace
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import bits
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")

S, C, H, W = 4, 3, 8, 6
GROUPS = {("1001", "T1"): 3, ("1001", "FLAIR"): 2, ("1002", "T2"): 3}


def _write(path: Path, seed: int, real: bool = False, shape=(S, C, H, W)) -> Path:
    g = np.random.default_rng(seed)
    k = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
    with h5fx.File(path, "w") as f:
        f["kspace"] = np.stack([k.real, k.imag], -1) if real else k
    return path


@pytest.fixture
def files(tmp_path) -> list[Path]:
    out, seed = [], 0
    for (patient, contrast), reps in GROUPS.items():
        for r in range(1, reps + 1):
            seed += 1
            out.append(_write(tmp_path / f"{patient}_{contrast}{r:02d}.h5", seed, real=seed == 4))
    return out


def _corrupt(path: Path) -> None:
    # a new inode: the reader cache holds open handles by file identity, so unlinking would not reach it
    junk = path.with_name(path.name + ".junk")
    junk.write_bytes(b"not hdf5")
    junk.replace(path)


def _close(g: torch.Tensor, w: torch.Tensor) -> bool:
    # float32 FFTs, a float32 RSS root and a phase rotation summed in a different order
    scale = max(float(w.abs().max()), 1.0) if w.numel() else 1.0
    return torch.allclose(g, w, rtol=0, atol=2e-5 * scale)


def assert_same_item(got, want, exact: bool) -> None:
    assert list(got.keys()) == list(want.keys())
    for k, w in want.items():
        g = got[k]
        if hasattr(w, "affine"):
            assert type(g).__name__ == type(w).__name__, k
            assert (g.data.dtype, tuple(g.data.shape)) == (w.data.dtype, tuple(w.data.shape)), k
            ok = torch.equal(bits(g.data), bits(w.data)) if exact else _close(g.data, w.data)
            assert ok, f"{k}: values differ"
            assert np.array_equal(np.asarray(g.affine), np.asarray(w.affine)), k
        elif isinstance(w, torch.Tensor):
            assert (g.dtype, tuple(g.shape)) == (w.dtype, tuple(w.shape)), k
            assert torch.equal(bits(g), bits(w)), k
        else:
            assert type(g) is type(w) and g == w, k
    images = [k for k, v in want.items() if hasattr(v, "affine")]
    for a in images:
        for b in images:
            shared = want[a].data.data_ptr() == want[b].data.data_ptr()
            assert (got[a].data.data_ptr() == got[b].data.data_ptr()) == shared, (a, b)
            assert (got[a] is got[b]) == (want[a] is want[b]), (a, b)


def _pair(files, **kw):
    kw = {"single_contrast": True, **kw}
    return owner_mod.M4RawRepetitionDataset(files, **kw), plane_mod.M4RawRepetitionDataset(
        files, **kw
    )


@pytest.fixture(autouse=True)
def _owner_shift_cache(tmp_path, monkeypatch):
    # The owner memoises estimated shifts on disk under the cache root; keep it in scratch.
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "nex_cache"))


CASES = [
    ({"coil_processing_mode": "none", "nex_registration": "translation"}, False),
    (
        {
            "coil_processing_mode": "none",
            "target_mode": "phase_aligned_mean",
            "nex_registration": "translation",
        },
        False,
    ),
    ({"coil_processing_mode": "none"}, True),
    ({"coil_processing_mode": "flatten", "use_repetitions": False}, True),
    ({"coil_processing_mode": "none", "target_mode": "same_repetition"}, True),
    ({"coil_processing_mode": "rss"}, False),
    ({"coil_processing_mode": "none", "target_mode": "phase_aligned_mean"}, False),
    (
        {
            "coil_processing_mode": "rss",
            "target_mode": "phase_aligned_mean",
            "emit_alternate_input": True,
        },
        False,
    ),
    (
        {
            "coil_processing_mode": "none",
            "target_mode": "rep_pair",
            "nex_target_exclude_input": True,
        },
        False,
    ),
    (
        {
            "coil_processing_mode": "rss",
            "nex_target_exclude_input": True,
            "nex_fallback": "all_reps",
        },
        False,
    ),
    ({"coil_processing_mode": "none", "emit_heldout_repetitions": True}, False),
    (
        {
            "coil_processing_mode": "rss",
            "target_mode": "rep_pair",
            "nex_target_exclude_input": True,
            "emit_target_alt": True,
        },
        False,
    ),
    (
        {
            "coil_processing_mode": "none",
            "target_mode": "rep_pair",
            "nex_target_exclude_input": True,
            "n2n_pairing": "random_pair",
        },
        False,
    ),
]


@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("kw, exact", CASES)
def test_items_match_the_owner(files, kw, exact, sliced):
    want, got = _pair(files, slice_level_records=sliced, **kw)
    assert len(got) == len(want) == (len(GROUPS) * (S if sliced else 1))
    assert got.index == want.index
    for i in range(len(want)):
        assert_same_item(got[i], want[i], exact)
    assert got.provenance_counts() == want.provenance_counts()
    assert [s["file_id"] for s in got.dry_iter()] == [s["file_id"] for s in want.dry_iter()]


def test_digest_is_stable_order_sensitive_and_ships_by_pickle(files):
    a = plane_mod.M4RawRepetitionDataset(files, single_contrast=True)
    b = plane_mod.M4RawRepetitionDataset(list(files), single_contrast=True)
    assert a.digest == b.digest
    assert a._core.groups() == [("1001", 2), ("1002", 1)]
    c = plane_mod.M4RawRepetitionDataset(files, single_contrast=True, use_repetitions=False)
    assert c.digest != a.digest
    back = pickle.loads(pickle.dumps(a))
    assert back.digest == a.digest
    assert_same_item(back[1], a[1], exact=True)


def test_a_partial_group_is_served_and_warned_as_the_owner(files, caplog):
    want, got = _pair(files, coil_processing_mode="none")
    files[2].unlink()

    def warned() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]

    w = want[1]
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        g = got[1]
        lines = warned()
    assert_same_item(g, w, exact=True)
    assert [line.split("Failures:")[0] for line in lines] == [
        "[M4Raw] idx=1 contrast=T1: 1 of 3 repetitions unreadable \u2014 the NEX target is an "
        "average of 2, so its SNR boost is sqrt(2)=1.41, not sqrt(3)=1.73. "
    ]


@pytest.mark.parametrize("drop", [[0], [0, 1, 2]])
def test_unreadable_groups_raise_the_owners_error(files, drop):
    want, got = _pair(files, coil_processing_mode="none")
    for i in drop:
        files[i].unlink()
    with pytest.raises(RuntimeError) as w:
        want[1]
    with pytest.raises(RuntimeError) as g:
        got[1]
    assert str(g.value) == str(w.value)


def test_substitution_serves_the_next_group_and_logs_the_skip(files, caplog):
    kw = {"coil_processing_mode": "none"}
    ref = plane_mod.M4RawRepetitionDataset(files, single_contrast=True, **kw)
    want = ref[1]
    _corrupt(files[3])
    _corrupt(files[4])
    sub = plane_mod.M4RawRepetitionDataset(
        files, single_contrast=True, substitute_unreadable_groups=True, **kw
    )
    with caplog.at_level(logging.WARNING):
        got = sub[0]
    assert any("Skipping idx=" in r.getMessage() for r in caplog.records)
    assert_same_item(got, want, exact=True)


def test_an_unreadable_group_raises_naming_the_file_without_substitution(files):
    kw = {"coil_processing_mode": "none"}
    _corrupt(files[3])
    _corrupt(files[4])
    got = plane_mod.M4RawRepetitionDataset(files, single_contrast=True, **kw)
    with pytest.raises(RuntimeError, match=files[3].name):
        got[0]


def test_an_out_of_range_slice_raises_index_error(files):
    _, got = _pair(files, slice_level_records=True)
    with h5fx.File(files[1], "w") as f:
        f["kspace"] = np.zeros((1, C, H, W), np.complex64)
    with pytest.raises(IndexError):
        got[S + 3]


def test_slice_records_look_their_group_up_once(files, monkeypatch):
    looked_up: list[str] = []
    real = plane_mod._stored
    monkeypatch.setattr(
        plane_mod, "_stored", lambda o, rec: looked_up.append(rec["paths"][0]) or real(o, rec)
    )
    ds = plane_mod.M4RawRepetitionDataset(files, single_contrast=True, slice_level_records=True)
    assert len(ds) == S * len(GROUPS) and len(looked_up) == len(set(looked_up)) == len(GROUPS)
    assert [e[1] for e in ds._entries] == list(range(S)) * len(GROUPS)


def test_leave_one_out_on_a_two_repetition_group_raises_the_owners_error(files):
    kw = {"nex_target_exclude_input": True, "nex_fallback": "error", "coil_processing_mode": "none"}
    with pytest.raises(ValueError) as w:
        owner_mod.M4RawRepetitionDataset(files, single_contrast=True, **kw)
    with pytest.raises(ValueError) as g:
        plane_mod.M4RawRepetitionDataset(files, single_contrast=True, **kw)
    assert str(g.value) == str(w.value)


@pytest.mark.parametrize(
    "kw, name",
    [
        (
            {"single_contrast": True, "target_mode": "r2r", "n2n_pairing": "ordered"}
            | {"r2r_covariance_source": "self_calibrated"},
            "noise_covariance",
        ),
        (
            {"single_contrast": True, "coil_processing_mode": "none", "coil_maps_root": "maps"}
            | {"coil_maps_missing": "estimate"},
            "coil_maps_missing",
        ),
    ],
)
def test_unported_options_raise_by_name(files, kw, name):
    with pytest.raises(NotImplementedError, match=name):
        plane_mod.M4RawRepetitionDataset(files, **kw)


def test_owner_refusals_come_first_with_the_owners_text(files):
    with pytest.raises(ValueError) as w:
        owner_mod.M4RawRepetitionDataset(files, target_mode="bogus")
    with pytest.raises(ValueError) as g:
        plane_mod.M4RawRepetitionDataset(files, target_mode="bogus")
    assert str(g.value) == str(w.value)
    plane_mod.M4RawRepetitionDataset.refuse_unbuilt(files, single_contrast=True)


@pytest.mark.parametrize(
    ("kw", "name"),
    [
        ({"num_virtual_coils": 2}, "num_virtual_coils=2"),
        ({"kspace_percentile": 0.95}, "kspace_percentile=0.95"),
        ({"log_scaling": True}, "log_scaling=True"),
    ],
)
def test_chain_owned_options_nothing_reads_raise_by_name(files, kw, name):
    owner_mod.M4RawRepetitionDataset(files, single_contrast=True, open_files=False, **kw)
    with pytest.raises(ValueError, match=name):
        plane_mod.M4RawRepetitionDataset(files, single_contrast=True, **kw)


@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("axis", [-1, -2])
def test_the_acquired_support_label_matches_the_owner(tmp_path, axis, sliced):
    paths = []
    for r in range(1, 4):
        g = np.random.default_rng(r)
        k = (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype(
            np.complex64
        )
        k[..., ::3] = 0 if axis == -1 else k[..., ::3]
        k[..., ::3, :] = 0 if axis == -2 else k[..., ::3, :]
        k[1, ..., 1] = 0  # a slice that lost one more line
        paths.append(tmp_path / f"1001_T1{r:02d}.h5")
        with h5fx.File(paths[-1], "w") as f:
            f["kspace"] = k
    kw = {"coil_processing_mode": "rss", "phase_encode_axis": axis, "slice_level_records": sliced}
    want, got = _pair(paths, **kw)
    for i in range(len(want)):
        w, g = want[i], got[i]
        assert_same_item(g, w, exact=False)
        assert type(g["acquired_pe_support"]).__name__ == "LabelMap"
        assert torch.equal(g["acquired_pe_support"].data, w["acquired_pe_support"].data)


def test_rss_with_a_phase_encode_axis_and_no_coil_axis_raises_by_name(tmp_path):
    g = np.random.default_rng(0)
    paths = []
    for r in (1, 2):
        k = (g.standard_normal((S, H, W)) + 1j * g.standard_normal((S, H, W))).astype(np.complex64)
        paths.append(tmp_path / f"1001_T1{r:02d}.h5")
        with h5fx.File(paths[-1], "w") as f:
            f["kspace"] = k
    want, got = _pair(paths, coil_processing_mode="rss", phase_encode_axis=-1)
    assert "acquired_pe_support" not in want[0]  # the owner's silent drop
    with pytest.raises(ValueError, match="has no coil axis"):
        got[0]


def test_the_transform_runs_on_a_private_item(files):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    # input/measured_kspace and target/kspace share a tensor: the write must stay on input
    assert_runs_on_a_private_item(_pair(files, coil_processing_mode="none")[1])


def _traced(ds, i=0):
    trace = snapshot_trace.SnapshotTrace(phase="train", step=0, batched=False)
    with snapshot_trace.active(trace):
        item = ds[i]
    return item, {s.name: s for s in trace.stages}


@pytest.mark.parametrize("mode", ["none", "rss"])
def test_a_snapshot_step_records_the_owners_stages_and_serves_the_same_item(files, mode):
    _, ds = _pair(
        files, single_contrast=True, coil_processing_mode=mode, target_mode="complex_mean"
    )
    got, stages = _traced(ds)
    assert_same_item(got, ds[0], exact=True)
    want = {
        "m4raw_repetitions": (
            ["rep0", "rep1"],
            {"slice_index": None, "input_repetition": 0, "target_repetition": None},
        ),
        "m4raw_input_and_target": (
            ["input", "target"],
            {"target_mode": "complex_mean", "registered": False, "nex_shift_source": None},
        ),
    }
    if mode == "rss":
        want["m4raw_coil_processing"] = (["input", "target"], {"coil_processing_mode": "rss"})
    else:
        assert "m4raw_coil_processing" not in stages
    assert list(stages) == list(want)
    for name, stage in stages.items():
        tensors, params = want[name]
        assert (stage.group, list(stage.tensors)) == ("loader", tensors), name
        assert {k: stage.params[k] for k in params} == params, name
    reps = stages["m4raw_repetitions"]
    for r, path in enumerate(reps.params["files"]):
        with h5fx.File(path, "r") as f:
            raw = torch.from_numpy(f["kspace"][S // 2])
        raw = torch.view_as_complex(raw.contiguous()) if raw.shape[-1] == 2 else raw
        assert torch.equal(reps.tensors[f"rep{r}"], raw), path
    assert stages["m4raw_input_and_target"].tensors["input"].shape == (C, H, W)


def test_the_cross_contrast_route_records_no_dataset_stage_as_the_owner(files):
    _, ds = _pair(files, single_contrast=False, coil_processing_mode="none")
    assert _traced(ds)[1] == {}
