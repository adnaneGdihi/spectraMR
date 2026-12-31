"""The ``datasets`` golden inputs of ``FieldRefDataset``, ``OracleBssfpDataset`` and
``CorticalSurfaceDataset`` give the owner's items on the plane, bitwise, in every precision mode;
the golden's records are the owners' index. Bucket C."""

from __future__ import annotations

import tempfile
import warnings

import numpy as np
import pytest
import torch

import tests.unit.data.plane._golden_ds_misc as M
import tests.unit.data.plane._golden_ds_nifti as N
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane._golden_ds_common import MODES, precision
from tests.unit.data.plane.test_golden_ds_owner import _bits, _same_dataset


def _same_dict(g: dict, w: dict) -> None:
    assert list(g) == list(w)
    for k in w:
        assert type(g[k]) is type(w[k]), k
        if isinstance(w[k], torch.Tensor):
            assert (g[k].dtype, g[k].shape) == (w[k].dtype, w[k].shape), k
            assert torch.equal(_bits(g[k]), _bits(w[k])), k
        else:
            assert g[k] == w[k], k


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("b0, b1", N.FR_MAPS)
def test_field_ref(mode, b0, b1):
    owner = twin(__name__, "spectramr.data.datasets.field_ref_dataset")
    from spectramr.data.plane.datasets.field_ref import FieldRefDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        records = N.fr_tree(root, b0, b1)
        assert records == owner.build_field_ref_index(root, "anat_*", b0, b1)
        _same_dataset(FieldRefDataset(records), owner.FieldRefDataset(records), 7)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("b0", N.OB_B0)
def test_oracle_bssfp(mode, b0):
    owner = twin(__name__, "spectramr.data.datasets.oracle_bssfp_dataset")
    from spectramr.data.plane.datasets.oracle_bssfp import OracleBssfpDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        records = N.ob_tree(root, b0)
        assert records == owner.build_oracle_bssfp_index(root, "stack_*", "b0.nii")
        _same_dataset(OracleBssfpDataset(records), owner.OracleBssfpDataset(records), 5)


@pytest.mark.parametrize("shape", N.OB_BAD)
def test_oracle_bssfp_bad_stack(shape):
    owner = twin(__name__, "spectramr.data.datasets.oracle_bssfp_dataset")
    from spectramr.data.plane.datasets.oracle_bssfp import OracleBssfpDataset

    with tempfile.TemporaryDirectory() as root:
        records = N.ob_bad(root, shape)
        with pytest.raises(ValueError) as want:
            owner.OracleBssfpDataset(records)[0]
        with pytest.raises(ValueError) as got:
            OracleBssfpDataset(records)[0]
        assert str(got.value) == str(want.value)


@pytest.mark.parametrize("mode", MODES)
def test_meta_eval_clean_refs(mode):
    owner = twin(__name__, "spectramr.data.sources.meta_eval_clean_refs")
    from spectramr.data.plane.datasets.meta_eval_clean_refs import MetaEvalCleanRefsDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        M.me_dir(root, M.me_files())
        want = owner.MetaEvalCleanRefsDataset(root, max_subjects=7)
        got = MetaEvalCleanRefsDataset(root, max_subjects=7)
        assert len(got) == len(want) == 7
        for i in range(-1, len(want)):
            w, g = want[i], got[i]
            if w is None:
                assert g is None
                continue
            assert g[0] == w[0] and (g[1].dtype, g[1].shape) == (w[1].dtype, w[1].shape)
            assert torch.equal(_bits(g[1]), _bits(w[1])), w[0]


@pytest.mark.parametrize("k", range(5))
def test_meta_eval_clean_refs_refusals(k):
    owner = twin(__name__, "spectramr.data.sources.meta_eval_clean_refs")
    from spectramr.data.plane.datasets.meta_eval_clean_refs import MetaEvalCleanRefsDataset

    with tempfile.TemporaryDirectory() as root:
        M.me_dir(root, {"z": M.me_refused()[k]})
        with pytest.raises(ValueError) as want:
            owner.MetaEvalCleanRefsDataset(root)[0]
        with pytest.raises(ValueError) as got:
            MetaEvalCleanRefsDataset(root)[0]
        assert str(got.value) == str(want.value)


@pytest.mark.parametrize("mode", MODES)
def test_fmri_bold_series(mode):
    owner = twin(__name__, "spectramr.data.datasets.fmri_bold_series_dataset")
    from spectramr.data.plane.datasets.fmri_bold_series import FMRIBoldSeriesDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        index = M.bold_index(root)
        want = owner.FMRIBoldSeriesDataset(index, **M.BOLD_KW)
        got = FMRIBoldSeriesDataset(index, **M.BOLD_KW)
        for path in [p for pair in got._pairs for p in pair]:
            # The recording has the identity; the header's own is pinned in test_fmri_bold_series.
            got._affines[path] = np.eye(4)
        _same_dataset(got, want, len(index))


def test_fmri_bold_series_errors():
    owner = twin(__name__, "spectramr.data.datasets.fmri_bold_series_dataset")
    from spectramr.data.plane.datasets.fmri_bold_series import FMRIBoldSeriesDataset

    with tempfile.TemporaryDirectory() as root:
        index = M.bold_index(root, (6, 5, 4))
        for i in range(len(index)):
            with pytest.raises(ValueError) as want:
                owner.FMRIBoldSeriesDataset(index, **M.BOLD_KW)[i]
            with pytest.raises(ValueError) as got:
                FMRIBoldSeriesDataset(index, **M.BOLD_KW)[i]
            assert str(got.value) == str(want.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape, target_shape", M.VOL_CASES)
def test_fmri_volume(mode, shape, target_shape):
    owner = twin(__name__, "spectramr.data.datasets.fmri_volume_dataset")
    from spectramr.data.plane.datasets.fmri_volume import FMRIVolumeDataset

    with tempfile.TemporaryDirectory() as parent, precision(mode):
        root = M.vol_root(parent, shape)
        want = owner.FMRIVolumeDataset(root, target_shape=target_shape, **M.VOL_KW)
        got = FMRIVolumeDataset(root, target_shape=target_shape, **M.VOL_KW)
        assert got.files == want.files and len(got) == len(want) == len(M.VOL_FILES)
        for i in range(-1, len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
            _same_dict(got[i], w)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("suffix", N.CS_SUFFIXES)
def test_cortical_surface(mode, suffix):
    owner = twin(__name__, "spectramr.data.datasets.cortical_surface_dataset")
    from spectramr.data.plane.datasets.cortical_surface import CorticalSurfaceDataset

    with tempfile.TemporaryDirectory() as parent, precision(mode):
        root = N.cs_root(parent, suffix)
        want = owner.CorticalSurfaceDataset(root, grid_suffix=suffix)
        got = CorticalSurfaceDataset(root, grid_suffix=suffix)
        assert len(got) == len(want) and got.volume_ds.files == want.volume_ds.files
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
            _same_dict(got[i], w)
