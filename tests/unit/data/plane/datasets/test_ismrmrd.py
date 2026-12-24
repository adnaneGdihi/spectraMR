"""The plane ``IsmrmrdKspaceDataset`` against its owner's native-reader path on synthetic ISMRMRD
files. The plane serves one item per ``idx.slice``; on a one-slice file that is the owner's item:
the same keys in order, classes, dtypes and shapes, ``kspace`` and the trajectories bitwise,
``trajectory_measured`` the same object as ``trajectory``, ``input``/``target`` (the adjoint NUFFT,
the DCF and the RSS) within a named tolerance, in separate buffers. Declared value changes (owner
ruling 2026-12-09), each checked against the owner run on a file holding what the plane reads:
a many-slice file serves each slice's recon, not their sum; a field-camera td-13 file reads kx and
ky from columns 1 and 2; ``'reconspace'`` scales each axis by the reconSpace FOV/N in metres.
``iterative`` is Pipe-Menon on the plane: its recon is checked for shape and finiteness only.
Planted: a double-precision plan, a slice holding a series, a ``reconspace`` scale on another
image size and a numeric scale on a ``kBasisType`` (rad/m) file, the vf_35 arms', are refused; a float64 payload, a Cartesian file, a missing size and a nominal file
without a trajectory raise the owner's (or the reader's) text; a missing nominal sibling raises
at construction (the owner raises at the item)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import IsmrmrdConfigSchema
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.utils.h5py_oracle import h5py

owner_mod = twin(__name__, "spectramr.data.datasets.ismrmrd_dataset")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.ismrmrd", exc_type=ImportError)


#: Largest |plane - owner| over max |owner| of the recon keys: kernels::nufft against torchkbnufft,
#: the image bound of the other NUFFT rows (``IMAGE_RTOL``, test_non_cartesian.py); here <= 7.2e-4.
RECON_TOL = 2e-3
#: A header whose encoding carries no ``encodedSpace/matrixSize``.
NO_MATRIX = "<ismrmrdHeader><encoding><trajectory>spiral</trajectory></encoding></ismrmrdHeader>"
NS, NC, ROWS = 16, 3, 6
HARMONICS = "sphericalHarmonicsAndSecondOrderSymmetricGradientConcomitant"
#: The kasper td-13 basis: 13 masked labels, X and Y in columns 1 and 2.
LABELS = "B0, X, Y, Z, XY, ZY, 3Z^2-R^2, XZ, X^2-Y^2, 3YX^2-Y^3, Z^2, X^2+Y^2, XZ, YZ"
MASK = "1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1"


def _rows(*, td=3, seed=0, rows=ROWS, slices=None):
    """Header records (all slice 0 unless ``slices``), data and trajectories in [-0.45, 0.45]."""
    from spectramr_io.testing import ismrmrd as h

    heads, data, _ = h.acquisitions(
        rows=[((), 0, 0)] * rows, ns=NS, nc=NC, channels=(0, 1, 3), td=td, seed=seed
    )
    heads["idx"]["slice"] = 0 if slices is None else slices
    rng = np.random.default_rng(seed + 100)
    traj = [rng.uniform(-0.45, 0.45, (NS, td)).astype(np.float32) for _ in range(rows)]
    return heads, data, traj


def _write(path, *, td=3, seed=0, xml=True, rows=ROWS):
    from spectramr_io.testing import ismrmrd as h

    heads, data, traj = _rows(td=td, seed=seed, rows=rows)
    return h.write(path, heads, data, traj, xml=h.XML if xml else NO_MATRIX)


def _cfg(**kw):
    base = {"enabled": True, "density_compensation": "none"}
    return IsmrmrdConfigSchema(**{**base, **kw})


def _pair(tmp_path, cfg, n=2):
    index = []
    for i in range(n):
        d = tmp_path / f"s{i}"
        d.mkdir()
        index.append(str(_write(d / "measured.h5", seed=i)))
        _write(d / "nominal.h5", seed=10 + i)
    return owner_mod.IsmrmrdKspaceDataset(index, cfg), plane_mod.IsmrmrdKspaceDataset(index, cfg)


@pytest.fixture(autouse=True)
def native_owner(monkeypatch):
    yield
    configure_precision(PrecisionPlan())


def _err(g, w):
    return float((g.double() - w.double()).abs().max()), float(w.double().abs().max())


def _close(got, want):
    err, top = _err(got["input"].data, want["input"].data)
    assert err <= RECON_TOL * top, (err, top)


@pytest.mark.parametrize("dcf", ["none", "radial", "iterative"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("im_size", [None, [10, 14]])
def test_one_slice_items_match_the_owner(tmp_path, dcf, paired, im_size):
    kw = {"emit_paired_trajectory": paired, "nominal_file_glob": "*nominal*"} if paired else {}
    want_ds, got_ds = _pair(tmp_path, _cfg(density_compensation=dcf, im_size=im_size, **kw))
    assert got_ds.split_records() == want_ds.split_records()
    assert len(got_ds) == len(want_ds) == len(got_ds.dry_iter())
    for i in range(len(want_ds)):
        want, got = want_ds[i], got_ds[i]
        assert list(got.keys()) == list(want.keys())
        for key, w in want.items():
            g = got[key]
            assert type(g).__name__ == type(w).__name__, key
            gd, wd = (g.data, w.data) if hasattr(w, "data") else (g, w)
            assert (gd.dtype, gd.shape) == (wd.dtype, wd.shape), key
            if key in ("input", "target") and dcf == "iterative":
                assert bool(torch.isfinite(gd).all()), key
            elif key in ("input", "target"):
                err, top = _err(gd, wd)
                assert err <= RECON_TOL * top, (key, err, top)
            else:
                assert torch.equal(gd, wd), key
        assert got["target"].data.data_ptr() != got["input"].data.data_ptr()
        if paired:
            assert got["trajectory_measured"] is got["trajectory"]


def test_a_file_serves_one_item_per_slice_each_the_owners_recon_of_that_slice(tmp_path):
    from spectramr_io.testing import ismrmrd as h

    slices = np.array([1, 0, 1, 0, 1, 0])
    heads, data, traj = _rows(slices=slices)
    both = str(h.write(tmp_path / "both.h5", heads, data, traj))
    got = plane_mod.IsmrmrdKspaceDataset([both], _cfg())
    assert len(got) == 2
    for k in (0, 1):
        rows = np.flatnonzero(slices == k)
        one = tmp_path / f"slice{k}.h5"
        h.write(one, heads[rows], [data[r] for r in rows], [traj[r] for r in rows])
        want = owner_mod.IsmrmrdKspaceDataset([str(one)], _cfg())[0]
        assert torch.equal(got[k]["kspace"].data, want["kspace"].data)
        assert torch.equal(got[k]["trajectory"], want["trajectory"])
        _close(got[k], want)


def test_a_slice_holding_a_series_is_refused_at_construction(tmp_path):
    from spectramr_io.testing import ismrmrd as h

    heads, data, traj = _rows()
    heads["idx"]["repetition"][3] = 8
    path = str(h.write(tmp_path / "series.h5", heads, data, traj))
    with pytest.raises(ValueError, match="slice 0 holds acquisitions of repetition 7 and 8"):
        plane_mod.IsmrmrdKspaceDataset([path], _cfg())


def test_reconspace_scales_each_axis_by_the_recon_spacing_in_metres(tmp_path):
    from spectramr_io.testing import ismrmrd as h

    heads, data, traj = _rows()
    # The helper XML's reconSpace is 10 x 12 at 100 x 120 mm: 0.01 m on both axes.
    rad_per_m = [t * np.float32(2 * np.pi / 0.01) for t in traj]
    path = str(h.write(tmp_path / "radm.h5", heads, data, rad_per_m))
    got = plane_mod.IsmrmrdKspaceDataset(
        [path], _cfg(im_size="reconspace", trajectory_scale="reconspace")
    )[0]
    want = owner_mod.IsmrmrdKspaceDataset([path], _cfg(im_size=[10, 12], trajectory_scale=0.01))[0]
    assert got["input"].data.shape == want["input"].data.shape == (1, 10, 12, 1)
    _close(got, want)
    other = plane_mod.IsmrmrdKspaceDataset(
        [path], _cfg(im_size=[10, 14], trajectory_scale="reconspace")
    )
    with pytest.raises(ValueError, match=r"fixes the voxel of .* reconSpace matrix \(10, 12\)"):
        other[0]
    with pytest.raises(ValueError, match="could not convert string to float"):
        owner_mod.IsmrmrdKspaceDataset([path], _cfg(trajectory_scale="reconspace"))[0]


def test_a_field_camera_file_reads_kx_and_ky_from_its_x_and_y_columns(tmp_path):
    from spectramr_io.testing import ismrmrd as h

    heads, data, traj = _rows(td=13)
    traj = [t * np.float32(2 * np.pi / 0.01) for t in traj]  # rad/m, as a kBasisType file stores k
    basis = (
        "<trajectoryDescription><identifier>spiral</identifier>"
        + "".join(
            f"<userParameterString><name>{n}</name><value>{v}</value></userParameterString>"
            for n, v in [("kBasisType", HARMONICS), ("kBasisLabels", LABELS), ("kBasisMask", MASK)]
        )
        + "</trajectoryDescription></encoding>"
    )
    xml = h.XML.replace("</encoding>", basis)
    path = str(h.write(tmp_path / "td13.h5", heads, data, traj, xml=xml))
    recon = _cfg(im_size="reconspace", trajectory_scale="reconspace")
    got = plane_mod.IsmrmrdKspaceDataset([path], recon)[0]
    assert got["trajectory"].shape == (ROWS, NS, 13)
    td3 = heads.copy()
    td3["trajectory_dimensions"] = 3
    xy = str(h.write(tmp_path / "xy.h5", td3, data, [t[:, 1:4].copy() for t in traj]))
    want = owner_mod.IsmrmrdKspaceDataset([xy], _cfg(im_size=[10, 12], trajectory_scale=0.01))[0]
    _close(got, want)
    # The vf_35 arms' block: one 2*pi factor on rad/m k is refused by name at construction.
    vf35 = _cfg(im_size=[190, 230], trajectory_scale=6.2831853, density_compensation="iterative")
    with pytest.raises(ValueError, match="declares a kBasisType, so its k is in rad/m"):
        plane_mod.IsmrmrdKspaceDataset([path], vf35)
    unknown = str(h.write(tmp_path / "bare13.h5", heads, data, traj))
    with pytest.raises(ValueError, match="trajectory of 13 dimensions with kBasisType None"):
        plane_mod.IsmrmrdKspaceDataset([unknown], _cfg())[0]


def test_the_include_categories_reach_the_reader(tmp_path):
    from spectramr_io.testing import ismrmrd as h

    rows = [((h.NOISE,), 0, 0), *[((), 0, 0)] * 3]
    heads, data, _ = h.acquisitions(rows=rows, ns=NS, nc=NC, channels=(0, 1, 3), td=2)
    heads["idx"]["slice"] = 0
    traj = [np.full((NS, 2), 0.1 * i, np.float32) for i in range(len(rows))]
    path = str(h.write(tmp_path / "noise.h5", heads, data, traj))
    for include in ([], ["noise"]):
        cfg = _cfg(include=include)
        want = owner_mod.IsmrmrdKspaceDataset([path], cfg)[0]
        got = plane_mod.IsmrmrdKspaceDataset([path], cfg)[0]
        assert torch.equal(got["trajectory"], want["trajectory"])
        assert got["kspace"].data.shape[1] == 3 + len(include)


def test_a_double_precision_plan_is_refused_at_construction_naming_the_stage(tmp_path):
    configure_precision(PrecisionPlan(mode="double"))
    path = str(_write(tmp_path / "m.h5"))
    with pytest.raises(Exception, match=r"NufftAdjointRecon.*precision 'double'"):
        plane_mod.IsmrmrdKspaceDataset([path], _cfg())


@pytest.mark.differential
def test_a_float64_payload_is_refused_with_the_readers_text(tmp_path):
    from spectramr_io.testing import ismrmrd as h

    heads, data, traj = h.acquisitions(rows=[((), 0, 0)] * 2, ns=NS, nc=NC, td=2)
    vlen64 = h5py.vlen_dtype(np.dtype("float64"))
    dt = np.dtype([("head", h.HEAD_DT), ("traj", h.VLEN_F32), ("data", vlen64)])
    arr = np.zeros(2, dt)
    for i in range(2):
        arr[i]["head"] = heads[i]
        arr[i]["data"] = data[i].astype(np.complex128).view(np.float64).ravel()
        arr[i]["traj"] = traj[i].ravel()
    path = tmp_path / "f64.h5"
    with h5py.File(path, "w") as f:  # a vlen compound: the fixture writer cannot store it
        f.create_group("dataset").create_dataset("data", data=arr)
        f["dataset"].create_dataset("xml", data=[h.XML.encode()], dtype=h5py.vlen_dtype(bytes))
    with pytest.raises(Exception, match="is not a variable-length float32 sequence"):
        plane_mod.IsmrmrdKspaceDataset([str(path)], _cfg())[0]


def test_the_owners_refusals_keep_their_text(tmp_path):
    cartesian = str(_write(tmp_path / "cart.h5", td=0))
    for ds in (owner_mod, plane_mod):
        with pytest.raises(ValueError, match="trajectory_dimensions=0 \\(Cartesian\\?\\)"):
            ds.IsmrmrdKspaceDataset([cartesian], _cfg())[0]
    sizeless = str(_write(tmp_path / "nosize.h5", xml=False))
    for ds in (owner_mod, plane_mod):
        with pytest.raises(ValueError, match="no im_size set and the XML header carries no"):
            ds.IsmrmrdKspaceDataset([sizeless], _cfg())[0]
    d = tmp_path / "pair"
    d.mkdir()
    measured = str(_write(d / "measured.h5"))
    _write(d / "nominal.h5", td=0)
    cfg = _cfg(emit_paired_trajectory=True, nominal_file_glob="*nominal*")
    for ds in (owner_mod, plane_mod):
        with pytest.raises(ValueError, match="carries no measured trajectory"):
            ds.IsmrmrdKspaceDataset([measured], cfg)[0]


def test_a_nominal_trajectory_over_other_samples_is_refused(tmp_path):
    measured = str(_write(tmp_path / "measured.h5"))
    _write(tmp_path / "nominal.h5", rows=ROWS - 1)
    cfg = _cfg(emit_paired_trajectory=True, nominal_file_glob="*nominal*")
    owner = owner_mod.IsmrmrdKspaceDataset([measured], cfg)[0]
    assert owner["trajectory_nominal"].shape != owner["trajectory_measured"].shape
    with pytest.raises(ValueError, match=r"has a \[5, 16, 3\] trajectory, .*samples differ"):
        plane_mod.IsmrmrdKspaceDataset([measured], cfg)[0]


def test_a_nominal_trajectory_with_other_dimensions_is_served_as_the_owner(tmp_path):
    measured = str(_write(tmp_path / "measured.h5", td=3))
    _write(tmp_path / "nominal.h5", td=8)
    cfg = _cfg(emit_paired_trajectory=True, nominal_file_glob="*nominal*")
    want = owner_mod.IsmrmrdKspaceDataset([measured], cfg)[0]["trajectory_nominal"]
    got = plane_mod.IsmrmrdKspaceDataset([measured], cfg)[0]["trajectory_nominal"]
    assert got.shape == (ROWS, NS, 8) and torch.equal(got, want)


def test_a_missing_nominal_sibling_raises_at_construction(tmp_path):
    measured = str(_write(tmp_path / "measured.h5"))
    cfg = _cfg(emit_paired_trajectory=True, nominal_file_glob="*nominal*")
    owner = owner_mod.IsmrmrdKspaceDataset([measured], cfg)
    with pytest.raises(FileNotFoundError, match="expected exactly one file"):
        owner[0]
    with pytest.raises(FileNotFoundError, match="expected exactly one file"):
        plane_mod.IsmrmrdKspaceDataset([measured], cfg)
    with pytest.raises(ValueError, match="enabled=true"):
        plane_mod.IsmrmrdKspaceDataset([], IsmrmrdConfigSchema(enabled=False))


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(_pair(tmp_path, _cfg())[1], key="kspace")
