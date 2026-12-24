"""M4Raw's shift store (``nex_registration: translation``) and noise-covariance store (the
published ``noise_covariance``) on the plane, against the owner on stores its own writers made:
items match (bitwise where no phase rotation runs), the stores' refusals keep their texts and move
to construction, the work the owner does per worker on a store miss is refused by name."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.m4raw.nex_shift_store import shift_key, write_shift_groups
from spectramr.data.m4raw.noise_covariance_store import covariance_key, write_covariances
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import _pair, assert_same_item
from tests.unit.data.plane.datasets.test_m4raw import files as files
from tests.unit.data.plane.datasets.test_m4raw_draw import ROOT, _Injected

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
from spectramr.data.plane.draws import draw_scope  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")

SHIFTS = [(0.0, 0.0), (0.4, -0.7), (1.25, 0.3)]
ONE = {"single_contrast": True}


def _first_raise(ds, kind):
    """The first error of type ``kind`` the owner raises over its items."""
    for i in range(len(ds)):
        try:
            ds[i]
        except kind as e:
            return e
    pytest.fail(f"the owner raised no {kind.__name__}")


def _groups(files):
    out: dict[str, list] = {}
    for f in files:
        out.setdefault(f.stem[:-2], []).append(f)
    return list(out.values())


@pytest.fixture
def shift_root(tmp_path, files):
    root = tmp_path / "shifts"
    write_shift_groups(root, {shift_key(g): SHIFTS[: len(g)] for g in _groups(files) if len(g) > 1})
    return root


REG = {"nex_registration": "translation"}
# Never bitwise: the shift's complex multiply differs from torch's by up to 2 ulp (test_shift.py).
REG_CASES = [
    ({"coil_processing_mode": "none"}, False),
    ({"coil_processing_mode": "none", "emit_heldout_repetitions": True}, False),
    ({"coil_processing_mode": "rss", "target_mode": "phase_aligned_mean"}, False),
    (
        {
            "coil_processing_mode": "none",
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
@pytest.mark.parametrize("kw, exact", REG_CASES)
def test_registered_items_match_the_owner(files, shift_root, kw, exact, sliced):
    want, got = _pair(files, nex_shift_root=shift_root, slice_level_records=sliced, **REG, **kw)
    for i in range(len(want)):
        assert_same_item(got[i], want[i], exact)


def test_registration_moves_the_target(files, shift_root):
    _, plain = _pair(files, coil_processing_mode="none")
    _, reg = _pair(files, coil_processing_mode="none", nex_shift_root=shift_root, **REG)
    assert not torch.equal(plain[0]["target"].data, reg[0]["target"].data)
    assert torch.equal(plain[0]["input"].data, reg[0]["input"].data)


def test_a_drawn_input_is_registered_onto(files, shift_root):
    kw = {"input_repetition": "random", "target_mode": "phase_aligned_mean", **REG}
    want, got = _pair(files, coil_processing_mode="none", nex_shift_root=shift_root, **kw)
    for p in range(2):
        inj = _Injected(kw, p)
        if want._draw_pair is not None:
            want._draw_pair = inj
        current = {"i": 0}
        want._draw_input = lambda n, inj=inj, c=current: inj(n, c["i"])[0]
        for i in range(len(want)):
            current["i"] = i
            with draw_scope(i, pass_index=p, seed=ROOT):
                g = got[i]
            assert_same_item(g, want[i], exact=False)


def test_a_group_absent_from_the_store_raises_the_owners_text_at_construction(
    tmp_path,
    files,
):
    root = tmp_path / "partial"
    groups = [g for g in _groups(files) if len(g) > 1]
    write_shift_groups(root, {shift_key(groups[0]): SHIFTS[: len(groups[0])]})
    owner = owner_mod.M4RawRepetitionDataset(files, nex_shift_root=root, **ONE, **REG)
    w = _first_raise(owner, KeyError)
    with pytest.raises(KeyError) as g:
        plane_mod.M4RawRepetitionDataset(files, nex_shift_root=root, **ONE, **REG)
    assert str(g.value) == str(w)
    with pytest.raises(NotImplementedError, match="nex_shifts_missing='estimate'"):
        plane_mod.M4RawRepetitionDataset(
            files, nex_shift_root=root, nex_shifts_missing="estimate", **ONE, **REG
        )


def test_registration_without_a_store_is_served_by_estimation(files):
    got = plane_mod.M4RawRepetitionDataset(files, **ONE, **REG)
    assert got[0]["nex_shift_source"] == "computed"


def test_a_store_with_estimate_for_its_misses_is_refused_by_name(files, shift_root):
    with pytest.raises(NotImplementedError, match="nex_shifts_missing='estimate' with a shift store"):
        plane_mod.M4RawRepetitionDataset(
            files, **ONE, **REG, nex_shift_root=shift_root, nex_shifts_missing="estimate"
        )


def test_a_partially_loaded_group_raises_under_registration(files, shift_root):
    got = plane_mod.M4RawRepetitionDataset(
        files, nex_shift_root=shift_root, coil_processing_mode="none", **ONE, **REG
    )
    files[2].unlink()
    with pytest.raises(KeyError, match="2 of 3 repetitions loaded"):
        got[1]


def _covariances(root, files, missing=()):
    cov = {}
    for i, g in enumerate(_groups(files)):
        if g[0].stem in missing:
            continue
        gen = torch.Generator().manual_seed(i)
        a = torch.randn(3, 3, generator=gen, dtype=torch.complex64)
        cov[covariance_key(g[0])] = (g[0].name, a @ a.conj().T)
    write_covariances(root, cov, "band")
    return root


@pytest.mark.parametrize(
    "kw",
    [
        {"publish_noise_covariance": True},
        {"publish_noise_covariance": True, "coil_processing_mode": "rss"},
        {"r2r_whitening": "self_calibrated", "target_mode": "phase_aligned_mean"},
    ],
)
@pytest.mark.parametrize("sliced", [False, True])
def test_the_published_covariance_matches_the_owner(tmp_path, files, kw, sliced):
    root = _covariances(tmp_path / "cov", files)
    kw = {"coil_processing_mode": "none", **kw}
    want, got = _pair(files, noise_covariance_root=root, slice_level_records=sliced, **kw)
    for i in range(len(want)):
        w, g = want[i], got[i]
        assert g["noise_covariance"].dtype == torch.complex64
        # The complex64 product differs in its last bit between CPU types.
        ref = w["noise_covariance"]
        atol = 1e-6 * ref.abs().max().item()
        torch.testing.assert_close(g["noise_covariance"], ref, rtol=0, atol=atol)
        assert_same_item({**g, "noise_covariance": ref}, w, exact=False)


def test_a_covariance_store_miss(tmp_path, files):
    root = _covariances(tmp_path / "cov", files, missing={_groups(files)[-1][0].stem})
    kw = {"publish_noise_covariance": True, **ONE}
    owner = owner_mod.M4RawRepetitionDataset(files, noise_covariance_root=root, **kw)
    w = _first_raise(owner, KeyError)
    with pytest.raises(KeyError) as g:
        plane_mod.M4RawRepetitionDataset(files, noise_covariance_root=root, **kw)
    assert str(g.value) == str(w)
    with pytest.raises(NotImplementedError, match="noise_covariance_missing='fit'"):
        plane_mod.M4RawRepetitionDataset(
            files, noise_covariance_root=root, noise_covariance_missing="fit", **kw
        )
