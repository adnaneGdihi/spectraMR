"""Parity of the plane ``UnpairedDomainDataset`` with its owner. Given the same B record (the
owner's draw injected), each item is the owner's bitwise: keys, image classes, dtypes, shapes,
bytes and affines, for NIfTI pools of every stored kind in every precision mode, with the
field-strength pair, through the NaN skip. The B draw itself is keyed on (scope root, pass, item),
uniform over the B pool as the owner's, and refused outside a draw scope. The owner's pool
refusals; another strategy or format refused by name; a transform runs per side."""

from __future__ import annotations

import warnings
from collections import Counter

import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_contrast_aware import HF, ULF, _index
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.unpaired", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402
from spectramr.data.plane.draws import draw_scope  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.unpaired_domain_pair")

KW = {"input_contrast": ULF, "target_contrast": HF}


def _pair(index, **kw):
    kw = {**KW, **kw}
    return owner_mod.UnpairedDomainDataset(index, **kw), plane_mod.UnpairedDomainDataset(
        index, **kw
    )


def _served(got, idx: int, **scope):
    """The plane item and the B record it drew (read back through the core's stamps)."""
    with draw_scope(f"s{idx}", **scope):
        item = got._core.get(idx % len(got), P.ScalarImage, P.Subject, lambda *a: None)
        b = got.b_pool[item["b_entry"]]
        return got[idx], b


def _owner_item(want, idx: int, b_rec: dict, monkeypatch):
    monkeypatch.setattr(want, "_draw_b", lambda: b_rec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return want[idx]


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
def test_items_match_the_owner_given_its_draw(tmp_path, monkeypatch, mode):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        want, got = _pair(_index(tmp_path), expose_field_strength_pair=True)
        assert len(got) == len(want) and got.a_pool == want.a_pool and got.b_pool == want.b_pool
        for idx in range(len(want) + 2):
            item, b_rec = _served(got, idx, pass_index=1, seed=7)
            assert_same_item(item, _owner_item(want, idx, b_rec, monkeypatch), exact=True)
    finally:
        configure_precision(PrecisionPlan())


def test_the_nan_skip_lands_on_the_owners_record(tmp_path, monkeypatch):
    want, got = _pair(_index(tmp_path, nan=(1,)))
    item, b_rec = _served(got, 1, seed=3)
    assert_same_item(item, _owner_item(want, 1, b_rec, monkeypatch), exact=True)


def test_the_draw_is_keyed_and_uniform_over_the_b_pool(tmp_path):
    index = _index(tmp_path)[:1] + [{"target_path": r["target_path"]} for r in _index(tmp_path)]
    got = _pair(index)[1]
    drawn = Counter()
    for p in range(700):
        with draw_scope("x", pass_index=p, seed=11):
            item = got._core.get(0, P.ScalarImage, P.Subject, lambda *a: None)
        drawn[item["b_entry"]] += 1
    with draw_scope("other sample", pass_index=0, seed=11):
        again = got._core.get(0, P.ScalarImage, P.Subject, lambda *a: None)["b_entry"]
    with draw_scope("x", pass_index=0, seed=11):
        assert got._core.get(0, P.ScalarImage, P.Subject, lambda *a: None)["b_entry"] == again
    n = len(got.b_pool)
    assert len(drawn) == n
    # 87.5 expected per record; 40 is above four standard deviations (sqrt(700 / 8 * 7 / 8) = 8.8).
    assert n == 8 and all(abs(c - 700 / n) < 40 for c in drawn.values())


def test_a_draw_outside_a_draw_scope_raises(tmp_path):
    _, got = _pair(_index(tmp_path))
    with pytest.raises(RuntimeError, match=r"no spectramr\.data\.plane\.draw_scope is active"):
        got[0]


def test_the_owners_refusals_and_the_plane_refusals_by_name(tmp_path):
    index = _index(tmp_path)
    no_b = [{k: v for k, v in r.items() if k != "target_path"} for r in index]
    for records, kw in ((index, {"exclude_subjects": ["s0"]}), (no_b, {})):
        with pytest.raises(ValueError) as want:
            owner_mod.UnpairedDomainDataset(records, **KW, **kw)
        with pytest.raises(ValueError) as got:
            plane_mod.UnpairedDomainDataset(records, **KW, **kw)
        assert str(got.value) == str(want.value)
    with pytest.raises(NotImplementedError, match="io_strategy='dicom'"):
        plane_mod.UnpairedDomainDataset(index, **KW, io_strategy="dicom")
    odd = [dict(index[0], primary_path=str(tmp_path / "x_64mt.npy")), *index[1:]]
    with pytest.raises(NotImplementedError, match=r"a '\.npy' file"):
        plane_mod.UnpairedDomainDataset(odd, **KW)


def test_a_transform_runs_on_each_side(tmp_path):
    _, got = _pair(_index(tmp_path))
    plain = plane_mod.UnpairedDomainDataset(_index(tmp_path), **KW, transform=P.RescaleIntensity())
    for idx in range(3):
        with draw_scope(f"s{idx}", seed=5):
            raw, out = got[idx], plain[idx]
        for key in ("input", "target"):
            side = P.RescaleIntensity()(P.Subject(input=raw[key]))
            assert list(out.keys()) == ["input", "target"]
            assert out[key].data.equal(side["input"].data), key


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    # the transform runs once per side, each side's image served as its "input"
    ds = _pair(_index(tmp_path))[1]
    assert_runs_on_a_private_item(ds, changed=frozenset({"input", "target"}))


_RECORDS = [
    {
        "subject_id": f"sub-000{i}",
        "primary_path": f"/a/ulf{i}.nii.gz",
        "target_path": f"/b/hf{i}.nii.gz" if i <= 4 else None,
        "file_id": f"sub-000{i}_T1w",
    }
    for i in range(1, 6)
]


def test_the_pools_hold_each_domain_and_the_disjoint_split_keeps_them_apart():
    ds = plane_mod.UnpairedDomainDataset(_RECORDS, **KW)
    assert len(ds.a_pool) == 5 and len(ds.b_pool) == 4  # every ULF record; only those with an HF
    apart = plane_mod.UnpairedDomainDataset(_RECORDS, **KW, disjoint_subjects=True)
    assert {r["subject_id"] for r in apart.a_pool} == {"sub-0001", "sub-0003", "sub-0005"}
    assert {r["subject_id"] for r in apart.b_pool} == {"sub-0002", "sub-0004"}


def test_a_held_out_subject_or_a_missing_domain_is_refused_before_any_file_is_read():
    with pytest.raises(ValueError, match="held-out subjects"):
        plane_mod.UnpairedDomainDataset(_RECORDS, **KW, exclude_subjects={"sub-0002"})
    with pytest.raises(ValueError, match="needs both domains"):
        plane_mod.UnpairedDomainDataset([dict(r, target_path=None) for r in _RECORDS], **KW)
    with pytest.raises(ValueError, match="held-out subjects"):
        plane_mod.UnpairedDomainDataset.refuse_unbuilt(
            index=_RECORDS, **KW, exclude_subjects={"sub-0001"}
        )
