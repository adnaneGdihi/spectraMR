"""ISMRMRD measured-trajectory dataset (kasper monitored spiral → vf_35).

Reconstructs from raw ISMRMRD acquisitions using the file's OWN measured
trajectory (not a synthesized golden-angle one), via the existing NUFFT/DCF
physics. The synthetic .mrd carries a normalized [-0.5, 0.5] trajectory so the
default 2π scale maps it to the torchkbnufft [-π, π] convention.
"""
from __future__ import annotations

import numpy as np
import pytest

from spectramr.config.schemas.data import IsmrmrdConfigSchema
from spectramr.data.index.ismrmrd_index import build_ismrmrd_index
from spectramr.data.plane.datasets.ismrmrd import IsmrmrdKspaceDataset
from spectramr.data.plane.subject import Subject
from tests.utils.tkbn_oracle import require_tkbn


def _write_mrd(path, n_acq=12, n_coil=2, n_samp=16, traj_dim=2):
    """A one-slice spiral file through the one ISMRMRD writer (the standard acquisition header)."""
    from spectramr_io.testing import ismrmrd as h

    heads, data, _ = h.acquisitions(
        rows=[((), 0, 0)] * n_acq, ns=n_samp, nc=n_coil, channels=tuple(range(n_coil)),
        td=traj_dim, seed=0,
    )  # fmt: skip
    heads["idx"]["slice"] = 0
    rng = np.random.default_rng(0)
    # normalized [-0.5, 0.5] trajectory (ISMRMRD convention)
    traj = [(rng.random((n_samp, traj_dim)) - 0.5).astype(np.float32) for _ in range(n_acq)]
    xml = (
        '<?xml version="1.0"?>'
        '<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">'
        "<encoding><trajectory>spiral</trajectory>"
        "<encodedSpace><matrixSize><x>16</x><y>16</y><z>1</z></matrixSize>"
        "</encodedSpace></encoding></ismrmrdHeader>"
    )
    h.write(path, heads, data, traj, xml=xml)


@pytest.mark.differential
def test_build_index_lists_ismrmrd_files(tmp_path):
    _write_mrd(tmp_path / "vol1.h5")
    _write_mrd(tmp_path / "vol2.mrd")
    (tmp_path / "notes.txt").write_text("x")
    idx = build_ismrmrd_index(tmp_path)
    assert len(idx) == 2  # .h5 + .mrd, not .txt


@pytest.mark.differential
def test_im_size_falls_back_to_header(tmp_path):
    require_tkbn()
    _write_mrd(tmp_path / "spiral.h5")
    cfg = IsmrmrdConfigSchema(enabled=True, im_size=None)  # → header matrixSize 16
    subj = IsmrmrdKspaceDataset(build_ismrmrd_index(tmp_path), cfg)[0]
    assert subj["target"].tensor.shape[-3:] == (16, 16, 1)


def test_requires_enabled(tmp_path):
    with pytest.raises(ValueError, match="enabled"):
        IsmrmrdKspaceDataset([], IsmrmrdConfigSchema(enabled=False))


def test_schema_defaults_and_allow_list():
    from spectramr.config.schemas.data import DataConfigSchema

    assert DataConfigSchema().ismrmrd.enabled is False
    assert DataConfigSchema().ismrmrd.density_compensation == "iterative"
    assert (
        DataConfigSchema(dataset_type="ismrmrd_kspace").dataset_type == "ismrmrd_kspace"
    )


# ── G2: paired nominal + measured trajectory emit (vf_35) ──────────────────


def test_schema_paired_trajectory_fields():
    cfg = IsmrmrdConfigSchema(
        enabled=True, emit_paired_trajectory=True, nominal_file_glob="*nominal*"
    )
    assert cfg.emit_paired_trajectory is True
    assert cfg.nominal_file_glob == "*nominal*"
    # emit without a glob must raise (no silent no-op — pitfall #15)
    with pytest.raises(Exception):
        IsmrmrdConfigSchema(enabled=True, emit_paired_trajectory=True)


def test_resolve_nominal_file(tmp_path):
    from spectramr.data.index.file_lookup import resolve_nominal_file

    (tmp_path / "spiral_monitored.h5").write_text("x")
    nom = tmp_path / "spiral_nominal.h5"
    nom.write_text("y")
    measured = str(tmp_path / "spiral_monitored.h5")
    assert resolve_nominal_file(measured, "*nominal*") == str(nom)
    # no sibling match → raise (no silent fallback)
    with pytest.raises(FileNotFoundError):
        resolve_nominal_file(measured, "*does_not_exist*")


@pytest.mark.differential
def test_build_index_excludes_nominal(tmp_path):
    _write_mrd(tmp_path / "spiral_monitored.h5")
    _write_mrd(tmp_path / "spiral_nominal.h5")
    idx = build_ismrmrd_index(tmp_path, exclude_glob="*nominal*")
    assert len(idx) == 1 and "monitored" in idx[0]


@pytest.mark.differential
def test_emit_paired_trajectory(tmp_path):
    require_tkbn()
    _write_mrd(tmp_path / "spiral_monitored.h5")
    _write_mrd(tmp_path / "spiral_nominal.h5")
    cfg = IsmrmrdConfigSchema(
        enabled=True,
        im_size=[16, 16],
        emit_paired_trajectory=True,
        nominal_file_glob="*nominal*",
    )
    idx = build_ismrmrd_index(tmp_path, exclude_glob="*nominal*")
    subj = IsmrmrdKspaceDataset(idx, cfg)[0]
    assert "trajectory_measured" in subj and "trajectory_nominal" in subj
    assert subj["trajectory_measured"].shape == subj["trajectory_nominal"].shape


@pytest.mark.differential
def test_recon_uses_measured_trajectory(tmp_path):
    require_tkbn()

    _write_mrd(tmp_path / "spiral.h5")
    cfg = IsmrmrdConfigSchema(
        enabled=True, im_size=[16, 16], density_compensation="iterative"
    )
    ds = IsmrmrdKspaceDataset(build_ismrmrd_index(tmp_path), cfg)
    assert len(ds) == 1
    subj = ds[0]
    assert isinstance(subj, Subject)
    assert "input" in subj and "target" in subj and "kspace" in subj
    recon = subj["target"].tensor  # (C, H, W, 1)
    assert recon.shape[-3:] == (16, 16, 1)
    assert recon.std() > 0  # mechanism fires — non-degenerate recon
