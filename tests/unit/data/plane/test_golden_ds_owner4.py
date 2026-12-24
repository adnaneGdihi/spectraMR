"""The ``datasets`` golden inputs of ``QuantitativeMapDataset`` and ``PreprocessedMRIDataset`` give
the owner's items on the plane, bitwise, in every precision mode, and the owner's refusal texts.
Bucket C."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import pytest
import torch

import tests.unit.data.plane._golden_ds_bart as B
import tests.unit.data.plane._golden_ds_qp as Q
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane._golden_ds_common import MODES, precision
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item


def _owner_item(ds, i):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ds[i]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("units", ["physical", "normalized"])
def test_quantitative(mode, units):
    owner = twin(__name__, "spectramr.data.datasets.quantitative_dataset")
    from spectramr.data.plane.datasets.quantitative import QuantitativeMapDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        index, cfg = Q.q_index(root, scaled=mode in ("single", "header")), Q.q_config(units)
        got, want = QuantitativeMapDataset(index, cfg), owner.QuantitativeMapDataset(index, cfg)
        assert len(got) == len(want) and got.split_records() == want.split_records()
        assert [list(s) for s in got.dry_iter()] == [list(s) for s in want.dry_iter()]
        for i in range(len(want)):
            if mode == "half" and units == "normalized":
                continue  # the plane refuses by name; the golden pins that text
            assert_same_item(got[i], _owner_item(want, i), exact=True)


def test_quantitative_refusals():
    owner = twin(__name__, "spectramr.data.datasets.quantitative_dataset")
    from spectramr.data.plane.datasets.quantitative import QuantitativeMapDataset

    with tempfile.TemporaryDirectory() as root:
        for exc, records in Q.q_refusals(root):
            with pytest.raises(exc) as want:
                owner.QuantitativeMapDataset(records, Q.q_config())[0]
            with pytest.raises(exc) as got:
                QuantitativeMapDataset(records, Q.q_config())[0]
            assert str(got.value) == str(want.value)


def _same(got, want) -> None:
    graph_w, graph_g = want.get("graph"), got.get("graph")
    if graph_w is not None:
        assert list(graph_g) == list(graph_w)
        for k, w in graph_w.items():
            g = graph_g[k]
            if isinstance(w, torch.Tensor):
                assert (g.dtype, g.shape) == (w.dtype, w.shape) and torch.equal(g, w), k
            else:
                assert g == w, k
        got = {k: v for k, v in got.items() if k != "graph"}
        want = {k: v for k, v in want.items() if k != "graph"}
    assert_same_item(got, want, exact=True)


def _pp_pair(root, **kw):
    owner = twin(__name__, "spectramr.data.datasets.preprocessed_dataset")
    from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset

    return PreprocessedMRIDataset(root, **kw), owner.PreprocessedMRIDataset(root, **kw)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k", range(len(Q.PP_CASES)))
def test_preprocessed(mode, k):
    with tempfile.TemporaryDirectory() as root, precision(mode):
        Q.pp_corpus(root, scaled=mode != "double")
        got, want = _pp_pair(root, load_statistics=True, **Q.PP_CASES[k])
        assert len(got) == len(want) and got.split_records() == want.split_records()
        assert got.get_statistics() == want.get_statistics()
        assert len(got.dry_iter()) == len(want.dry_iter())
        for i in range(len(want)):
            _same(got[i], want[i])


@pytest.mark.parametrize("mode", MODES)
def test_preprocessed_hdf5(mode):
    with tempfile.TemporaryDirectory() as root, precision(mode):
        Q.pp_corpus(root, kspace=".h5")
        got, want = _pp_pair(root, output_domain="kspace_complex")
        for i in range(len(want)):
            _same(got[i], want[i])


def test_preprocessed_strided_graph():
    owner = twin(__name__, "spectramr.data.datasets.preprocessed_dataset")

    with tempfile.TemporaryDirectory() as root:
        Q.pp_corpus(root, scaled=True)
        got, _ = _pp_pair(root, task_type="super_resolution", output_domain="graph")
        image = owner.PreprocessedMRIDataset(root, task_type="super_resolution")
        for i in range(len(got)):
            want = owner.image_to_graph(image[i]["input"].data.contiguous())
            _same({"graph": got[i]["graph"]}, {"graph": want})


def test_preprocessed_refusals():
    owner = twin(__name__, "spectramr.data.datasets.preprocessed_dataset")
    from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset

    def same(build):
        with pytest.raises(ValueError) as want:
            build(owner.PreprocessedMRIDataset)
        with pytest.raises(ValueError) as got:
            build(PreprocessedMRIDataset)
        assert str(got.value) == str(want.value)

    with tempfile.TemporaryDirectory() as root:
        Q.pp_corpus(root)
        for kw in Q.PP_REFUSALS:
            same(lambda cls, kw=kw: cls(root, **kw))
        kw = {
            "task_type": "super_resolution",
            "output_domain": "graph",
            "graph_type": "patch_graph",
        }
        same(lambda cls: cls(root, **kw)[0])
        torch.save(torch.zeros(3, 6, 5), Path(root) / "kspace" / "sub-01_64mT_T1w_compressed.pt")
        same(lambda cls: cls(root, output_domain="kspace_complex")[0])
        stack = torch.zeros(1, 1, 3, 6, 5, dtype=torch.complex64)
        torch.save(stack, Path(root) / "kspace" / "sub-01_64mT_T1w_compressed.pt")
        same(lambda cls: cls(root)[0])


#: Largest |plane - owner| over max |owner| for the recon (FFT) keys, and of ``b1_map`` (absolute).
RECON_TOL = {torch.float32: 1e-5, torch.float64: 1e-12, torch.float16: 1e-3}
B1_TOL = {torch.float32: 1e-3, torch.float64: 1e-9, torch.float16: 2e-3}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", list(B.BART_CASES))
def test_bart(mode, case):
    import numpy as np

    owner = twin(__name__, "spectramr.data.datasets.bart_dataset")
    from spectramr.data.plane.datasets.bart import BartKspaceDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        index = B.bart_index(root, case)
        assert index == owner.build_bart_index(root)
        cfg = B.bart_config(B.BART_CASES[case][1], **B.bart_kw(case))
        got_ds, want_ds = BartKspaceDataset(index, cfg), owner.BartKspaceDataset(index, cfg)
        assert got_ds.split_records() == want_ds.split_records() and len(got_ds) == len(want_ds)
        for i in range(len(want_ds)):
            want, got = want_ds[i], got_ds[i]
            assert list(got.keys()) == list(want.keys())
            for key, w in want.items():
                g = got[key]
                assert (g.data.dtype, g.data.shape) == (w.data.dtype, w.data.shape), key
                assert np.array_equal(np.asarray(g.affine), np.asarray(w.affine)), key
                if key == "kspace":
                    assert torch.equal(g.data, w.data)
                    continue
                err = float((g.data.double() - w.data.double()).abs().max())
                top = float(w.data.double().abs().max())
                tol = B1_TOL[w.data.dtype] if key == "b1_map" else RECON_TOL[w.data.dtype] * top
                assert err <= tol, (key, err, top)


def test_bart_errors():
    owner = twin(__name__, "spectramr.data.datasets.bart_dataset")
    from spectramr.data.plane.datasets.bart import BartKspaceDataset

    with tempfile.TemporaryDirectory() as root:
        for name, exc, index in B.bart_errors(root):
            with pytest.raises(exc) as want:
                owner.BartKspaceDataset(index, B.bart_canonical())[0]
            with pytest.raises(exc) as got:
                BartKspaceDataset(index, B.bart_canonical())[0]
            if name == "wide":
                assert str(got.value) == str(want.value)
