"""The ``datasets`` golden inputs of ``ContrastAwarePairedDataset`` and ``UnpairedDomainDataset``
give the owner's items on the plane, bitwise, in every precision mode. The unpaired owner is given
the B record the plane drew under the golden's literal scope. Bucket C."""

from __future__ import annotations

import tempfile
import warnings

import pytest

import tests.unit.data.plane._golden_ds_cine as C
import tests.unit.data.plane._golden_ds_pairs as G
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane._golden_ds_common import MODES, precision
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item


def _contrast(records, **kw):
    owner = twin(__name__, "spectramr.data.datasets.contrast_aware")
    from spectramr.data.plane.datasets.contrast_aware import ContrastAwarePairedDataset

    kw = {**G.contrasts(), **kw}
    got = ContrastAwarePairedDataset(records, **kw)
    want = owner.ContrastAwarePairedDataset(records, **kw)
    assert len(got) == len(want) == len(got.dry_iter())
    for i in range(len(want)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = want[i]
        assert_same_item(got[i], w, exact=True)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("direction", G.DIRECTIONS)
def test_contrast_aware(mode, direction):
    with tempfile.TemporaryDirectory() as root, precision(mode):
        _contrast(G.pair_index(root), bidirectional_mode=direction)


@pytest.mark.parametrize("expose", [False, True])
def test_contrast_aware_unpaired(expose):
    with tempfile.TemporaryDirectory() as root:
        index = G.pair_index(root, unpaired=True)
        _contrast(index, allow_unpaired=True, expose_field_strength_pair=expose)


@pytest.mark.parametrize("skip", [True, False])
def test_contrast_aware_nan_skip(skip):
    with tempfile.TemporaryDirectory() as root:
        _contrast(G.pair_index(root, nan=G.NAN), skip_nan_samples=skip)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("axis", C.CINE_AXES)
@pytest.mark.parametrize("source", C.CINE_SOURCES)
def test_cine(mode, axis, source):
    owner = twin(__name__, "spectramr.data.datasets.cine_dataset")
    from spectramr.data.plane.datasets.cine import CineMRIDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        index, cfg = C.cine_index(root, source == "sibling"), C.cine_config(source, axis)
        got, want = CineMRIDataset(index, cfg), owner.CineMRIDataset(index, cfg)
        assert len(got) == len(want) and got.split_records() == want.split_records()
        assert [list(s) for s in got.dry_iter()] == [list(s) for s in want.dry_iter()]
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
            assert_same_item(got[i], w, exact=True)


def test_cine_refusals():
    owner = twin(__name__, "spectramr.data.datasets.cine_dataset")
    from spectramr.data.plane.datasets.cine import CineMRIDataset

    with tempfile.TemporaryDirectory() as root:
        for exc, records, cfg in C.cine_refusals(root):
            with pytest.raises(exc) as want:
                owner.CineMRIDataset(records, cfg)[0]
            with pytest.raises(exc) as got:
                CineMRIDataset(records, cfg)[0]
            assert str(got.value) == str(want.value)


def _unpaired_same(ds, want, idx, monkeypatch, **scope):
    item, entry = G.unpaired_served(ds, idx, **scope)
    monkeypatch.setattr(want, "_draw_b", lambda: ds.b_pool[entry])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_same_item(item, want[idx], exact=True)


@pytest.mark.parametrize("mode", MODES)
def test_unpaired(mode, monkeypatch):
    owner = twin(__name__, "spectramr.data.datasets.unpaired_domain_pair")
    from spectramr.data.plane.datasets.unpaired import UnpairedDomainDataset

    kw = {**G.contrasts(), "expose_field_strength_pair": True}
    with tempfile.TemporaryDirectory() as root, precision(mode):
        index = G.pair_index(root)
        got, want = UnpairedDomainDataset(index, **kw), owner.UnpairedDomainDataset(index, **kw)
        assert len(got) == len(want) and got.a_pool == want.a_pool and got.b_pool == want.b_pool
        for idx in range(len(want) + 2):
            _unpaired_same(got, want, idx, monkeypatch, **G.UNPAIRED_SCOPE)


def test_unpaired_nan_skip(monkeypatch):
    owner = twin(__name__, "spectramr.data.datasets.unpaired_domain_pair")
    from spectramr.data.plane.datasets.unpaired import UnpairedDomainDataset

    with tempfile.TemporaryDirectory() as root:
        index = G.pair_index(root, nan=(1,))
        got = UnpairedDomainDataset(index, **G.contrasts())
        _unpaired_same(
            got, owner.UnpairedDomainDataset(index, **G.contrasts()), 1, monkeypatch, seed=3
        )
