"""The cross-contrast route (``single_contrast=False``) of the plane ``M4RawRepetitionDataset``
against its owner on synthetic patients with several contrasts: the pairs, their order and length,
and per item the keys, sharing, dtypes, shapes and values under every source layout, both coil
modes, both record routes and both splits' constructor arguments; a source shared by two pairs
registers the same from one dataset as from fresh ones; the owner's skips, warnings and errors;
what the owner never reads on this route is refused."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import _write, assert_same_item
from tests.unit.data.plane.datasets.test_m4raw_stores import _covariances

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")

#: 1001 pairs T1 with FLAIR and T2 (one source, two targets); 1003 has no T1 and forms no pair.
GROUPS = {
    ("1001", "T1"): 3,
    ("1001", "T2"): 3,
    ("1001", "FLAIR"): 2,
    ("1002", "T1"): 2,
    ("1002", "T2"): 3,
    ("1003", "T2"): 2,
}
#: The constructor arguments each split adds (``m4raw_split``).
SPLITS = {
    "train": {"substitute_unreadable_groups": True},
    "validation": {"emit_heldout_repetitions": False, "emit_target_alt": False},
}
PAM = {"target_mode": "phase_aligned_mean"}
REG = {**PAM, "nex_registration": "translation"}
CASES = [
    ({"coil_processing_mode": "none"}, True),
    ({"coil_processing_mode": "none", **REG}, False),
    ({"coil_processing_mode": "rss", **REG}, False),
    ({"coil_processing_mode": "none", "source_layout": "separate", **REG}, False),
    ({"coil_processing_mode": "rss", "source_layout": "separate"}, False),
    ({"coil_processing_mode": "none", "source_layout": "target_only"}, True),
    ({"coil_processing_mode": "rss", "stacked_combine": "per_contrast", **REG}, False),
    ({"coil_processing_mode": "none", "target_contrasts": ("FLAIR",)}, True),
    (
        {
            "coil_processing_mode": "none",
            "nex_target_exclude_input": True,
            "nex_fallback": "all_reps",
            **PAM,
        },
        False,
    ),
]


@pytest.fixture
def files(tmp_path) -> list[Path]:
    out, seed = [], 100
    for (patient, contrast), reps in GROUPS.items():
        for r in range(1, reps + 1):
            seed += 1
            out.append(_write(tmp_path / f"{patient}_{contrast}{r:02d}.h5", seed))
    return out


@pytest.fixture(autouse=True)
def _owner_shift_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "nex_cache"))


def _pair(files, **kw):
    kw = {"single_contrast": False, **kw}
    return owner_mod.M4RawRepetitionDataset(files, **kw), plane_mod.M4RawRepetitionDataset(
        files, **kw
    )


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("kw, exact", CASES)
def test_pairs_match_the_owner(files, kw, exact, sliced, split):
    want, got = _pair(files, slice_level_records=sliced, **SPLITS[split], **kw)
    assert len(got) == len(want) > 0
    assert got.index == want.index
    for i in range(len(want)):
        assert_same_item(got[i], want[i], exact)
    assert got.provenance_counts() == want.provenance_counts()
    assert [s["file_id"] for s in got.dry_iter()] == [s["file_id"] for s in want.dry_iter()]


def test_the_pairs_are_the_owners(files):
    _, got = _pair(files, coil_processing_mode="none")
    assert [(g["patient_id"], g["target_contrast"]) for g in got.index] == [
        ("1001", "FLAIR"),
        ("1001", "T2"),
        ("1002", "T2"),
    ]
    assert got[0]["input"].data.shape[0] == 2 * 2 * 3  # both sides' coils, re/im
    assert int(got[0]["federated_target_channel_start"]) == 6


@pytest.mark.parametrize("sliced", [False, True])
def test_a_shared_source_registers_from_one_dataset_as_from_fresh_ones(files, sliced):
    kw = {"coil_processing_mode": "none", "slice_level_records": sliced, **REG}
    n = len(plane_mod.M4RawRepetitionDataset(files, **kw))
    fresh = [plane_mod.M4RawRepetitionDataset(files, **kw)[i] for i in range(n)]
    shared = plane_mod.M4RawRepetitionDataset(files, **kw)
    for i in reversed(range(n)):
        assert_same_item(shared[i], fresh[i], exact=True)


def _warned(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_partial_side_is_served_and_warned_as_the_owner(files, caplog):
    want, got = _pair(files, coil_processing_mode="none")
    files[4].unlink()  # 1001_T2 repetition 2 of 3 (repetition 1 is the input)
    w = want[1]
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        g = got[1]
        lines = _warned(caplog)
    assert_same_item(g, w, exact=True)
    assert len(lines) == 1 and "the NEX target is an average of 2" in lines[0], lines


@pytest.mark.parametrize("drop", [[0, 1, 2], [3, 4, 5], [0]])
def test_an_unreadable_side_raises_the_owners_error(files, drop):
    want, got = _pair(files, coil_processing_mode="none", source_layout="target_only")
    for i in drop:
        files[i].unlink()
    with pytest.raises(RuntimeError) as w:
        want[1]
    with pytest.raises(RuntimeError) as g:
        got[1]
    assert str(g.value) == str(w.value)


def test_an_unreadable_source_is_substituted_with_a_note(files, caplog):
    kw = {"coil_processing_mode": "none", "substitute_unreadable_groups": True}
    want, got = _pair(files, **kw)
    for i in (0, 1, 2):  # the 1001 source: both of its pairs skip, 1002's pair is served
        files[i].unlink()
    w = want[0]
    with caplog.at_level(logging.WARNING):
        g = got[0]
    assert_same_item(g, w, exact=True)
    assert sum("Skipping idx=" in line for line in _warned(caplog)) == 2


def test_a_split_target_mode_is_refused_at_construction(files):
    kw = {"target_mode": "r2r", "n2n_pairing": "ordered", "coil_processing_mode": "none"}
    owner_mod.M4RawRepetitionDataset(files, **kw)
    with pytest.raises(ValueError, match="cross-contrast route"):
        plane_mod.M4RawRepetitionDataset(files, **kw)


@pytest.mark.parametrize(
    "kw, name",
    [
        ({"coil_processing_mode": "rss", "phase_encode_axis": -1}, "'phase_encode_axis'"),
        ({"publish_noise_covariance": True}, "'publish_noise_covariance'"),
    ],
)
def test_what_the_owner_reads_nowhere_on_this_route_is_refused_by_name(files, tmp_path, kw, name):
    if "publish_noise_covariance" in kw:
        kw = {**kw, "noise_covariance_root": _covariances(tmp_path / "cov", files)}
    owner_mod.M4RawRepetitionDataset(files, open_files=False, **kw)
    with pytest.raises(NotImplementedError, match=f"cross-contrast route with {name}"):
        plane_mod.M4RawRepetitionDataset(files, **kw)
