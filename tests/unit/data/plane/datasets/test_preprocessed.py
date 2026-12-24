"""Parity of the plane ``PreprocessedMRIDataset`` with its owner: per item the same keys in order,
image classes, dtypes, shapes, bytes, affines and storage (bitwise) and the same stamps, for every
task, k-space as ``.pt``, ``.npy`` and HDF5, images as NIfTI (integer, scaled, float64), ``.pt``,
``.npy`` and HDF5, coil maps and statistics, every output domain, in every precision mode; the
owner's refusals with its texts; the plane's own refusals by name."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.plane_spec.dataset_options import preprocessed_options
from spectramr.data.precision import PrecisionPlan, active_precision, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal_nifti import _nii
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.preprocessed", exc_type=ImportError)

owner_mod = twin(__name__, "spectramr.data.datasets.preprocessed_dataset")

MODES = ["single", "double", "half", "header"]
IDS = ["sub-01_64mT_T1w", "sub-02_3T_FLAIR", "sub-03"]


@pytest.fixture(autouse=True)
def _precision():
    yield
    configure_precision(PrecisionPlan())


def _complex(g, *shape) -> torch.Tensor:
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _corpus(root: Path, scaled: bool = False, kspace: str = ".pt") -> Path:
    g = torch.Generator().manual_seed(0)
    for d in ("kspace", "nifti_reconstructed", "coil_sensitivity", "statistics", "rss_pt"):
        (root / d).mkdir(parents=True, exist_ok=True)
    stored = [(3, 6, 5), (2, 4, 6, 5), (6, 5)]
    for n, sid in enumerate(IDS):
        k = _complex(g, *stored[n])
        if kspace == ".h5":
            with h5fx.File(root / "kspace" / f"{sid}.h5", "w") as f:
                f["kspace"] = k.numpy()
        else:
            torch.save(k, root / "kspace" / f"{sid}_compressed.pt")
        dtype = [np.int16, np.float64, np.uint8][n]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _nii(
                root / "nifti_reconstructed" / f"{sid}_rss.nii.gz",
                (6, 5, 3 + n)[: 3 - (n == 2)],
                dtype,
                (0.5, 2.0) if scaled and n == 0 else None,
                n,
            )
        rss = [torch.rand(2, 6, 5, generator=g), torch.rand(6, 5, generator=g) * 9]
        if n < 2:
            torch.save(rss[n].double() if n else rss[n], root / "rss_pt" / f"{sid}.pt")
        else:
            np.save(root / "rss_pt" / f"{sid}.npy", rss[0].numpy().astype(np.float16))
        if n != 1:
            torch.save(_complex(g, 4, 6, 5), root / "coil_sensitivity" / f"{sid}_coil_maps.pt")
        (root / "statistics" / f"{sid}_stats.json").write_text(
            json.dumps({"mean": 0.5 + n, "p99": [1, 2.5], "name": sid, "ok": True, "n": None})
        )
    return root


def _pair(root: Path, **kw):
    kw = {"load_statistics": True, **kw}
    return owner_mod.PreprocessedMRIDataset(root, **kw), plane_mod.PreprocessedMRIDataset(
        root, **kw
    )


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


CASES = [
    {},
    {"task_type": "super_resolution"},
    {"task_type": "denoising"},
    {"task_type": "kspace_generation", "output_domain": "kspace_complex"},
    {"output_domain": "kspace_2ch"},
    {"task_type": "kspace_generation", "output_domain": "kspace_2ch"},
    {"input_artifact": "rss_pt", "target_artifact": "nifti_reconstructed"},
    {"input_artifact": "rss_pt", "output_domain": "graph", "graph_type": "grid_4"},
    {"load_coil_sensitivity": False, "split": "val", "validation_split": 0.4, "split_seed": 0},
    {"split": "train", "validation_split": 0.4, "max_samples": 1, "split_seed": 0},
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kw", CASES, ids=lambda kw: "-".join(map(str, kw.values())) or "default")
def test_items_match_the_owner(tmp_path, mode, kw):
    configure_precision(PrecisionPlan(mode=mode))
    want, got = _pair(_corpus(tmp_path, scaled=mode != "double"), **kw)
    assert len(got) == len(want) and got.split_records() == want.split_records()
    assert got.get_statistics() == want.get_statistics()
    for i in range(len(want)):
        _same(got[i], want[i])
    assert len(got.dry_iter()) == len(want.dry_iter())


def test_a_graph_of_a_strided_volume_is_served_where_the_owner_raises(tmp_path):
    # The owner's grid graph calls `.view` on its non-contiguous NIfTI tensor; the plane's is contiguous.
    root = _corpus(tmp_path, scaled=True)
    kw = {"task_type": "super_resolution", "output_domain": "graph"}
    with pytest.raises(RuntimeError, match="view size is not compatible"):
        owner_mod.PreprocessedMRIDataset(root, **kw)[0]
    image = owner_mod.PreprocessedMRIDataset(root, task_type="super_resolution")
    got = plane_mod.PreprocessedMRIDataset(root, **kw)
    for i in range(len(got)):
        want = owner_mod.image_to_graph(image[i]["input"].data.contiguous())
        _same({"graph": got[i]["graph"]}, {"graph": want})


@pytest.mark.parametrize("mode", MODES)
def test_hdf5_kspace_matches_the_owner(tmp_path, mode):
    configure_precision(PrecisionPlan(mode=mode))
    want, got = _pair(_corpus(tmp_path, kspace=".h5"), output_domain="kspace_complex")
    for i in range(len(want)):
        _same(got[i], want[i])


def test_complex128_maps_magnitude_is_within_one_ulp(tmp_path):
    root = _corpus(tmp_path)
    g = torch.Generator().manual_seed(3)
    torch.save(
        _complex(g, 4, 6, 5).to(torch.complex128),
        root / "coil_sensitivity" / "sub-01_64mT_T1w_coil_maps.pt",
    )
    want, got = _pair(root)
    w, s = want[0]["sensitivity"].data, got[0]["sensitivity"].data
    assert w.dtype == s.dtype == torch.float64
    assert torch.allclose(s, w, rtol=2.3e-16, atol=0)
    assert torch.equal(got[0]["sensitivity_complex"].data, want[0]["sensitivity_complex"].data)


def test_the_transform_runs_before_the_output_domain(tmp_path):
    seen = []

    def spy(subject):
        seen.append(subject["input"].data.dtype)
        return subject

    want, got = _pair(_corpus(tmp_path), output_domain="kspace_2ch", transform=spy)
    _same(got[0], want[0])
    assert seen == [torch.complex64]


def test_the_owners_refusals(tmp_path):
    root = _corpus(tmp_path)
    for kw, err in (
        ({"output_domain": "graph"}, ValueError),
        ({"output_domain": "image", "graph_type": "grid_8"}, ValueError),
        ({"task_type": "super_resolution", "output_domain": "kspace_2ch"}, ValueError),
        ({"task_type": "nope"}, ValueError),
        ({"input_artifact": "missing_dir"}, ValueError),
    ):
        with pytest.raises(err) as w:
            owner_mod.PreprocessedMRIDataset(root, **kw)
        with pytest.raises(err) as g:
            plane_mod.PreprocessedMRIDataset(root, **kw)
        assert str(g.value) == str(w.value)
    kw = {"task_type": "super_resolution", "output_domain": "graph", "graph_type": "patch_graph"}
    with pytest.raises(ValueError) as w:
        owner_mod.PreprocessedMRIDataset(root, **kw)[0]
    with pytest.raises(ValueError) as g:
        plane_mod.PreprocessedMRIDataset(root, **kw)[0]
    assert str(g.value) == str(w.value)
    torch.save(torch.zeros(3, 6, 5), root / "kspace" / "sub-01_64mT_T1w_compressed.pt")
    kw = {"output_domain": "kspace_complex"}
    with pytest.raises(ValueError) as w:
        owner_mod.PreprocessedMRIDataset(root, **kw)[0]
    with pytest.raises(ValueError) as g:
        plane_mod.PreprocessedMRIDataset(root, **kw)[0]
    assert str(g.value) == str(w.value)
    torch.save(
        torch.zeros(1, 1, 3, 6, 5, dtype=torch.complex64),
        root / "kspace" / "sub-01_64mT_T1w_compressed.pt",
    )
    with pytest.raises(ValueError) as w:
        owner_mod.PreprocessedMRIDataset(root)[0]
    with pytest.raises(ValueError) as g:
        plane_mod.PreprocessedMRIDataset(root)[0]
    assert str(g.value) == str(w.value)


def test_the_planes_refusals_by_name(tmp_path):
    root = _corpus(tmp_path, scaled=True)
    configure_precision(PrecisionPlan(mode="double"))
    with pytest.raises(NotImplementedError, match=r"scaled NIfTI .* held as float64"):
        plane_mod.PreprocessedMRIDataset(root, task_type="super_resolution")[0]
    (root / "statistics" / "sub-01_64mT_T1w_stats.json").write_text("{not json")
    owner_mod.PreprocessedMRIDataset(root, load_statistics=True)
    with pytest.raises(ValueError, match=r"statistics file .* cannot be read"):
        plane_mod.PreprocessedMRIDataset(root, load_statistics=True)


def test_the_options_are_the_derivations(tmp_path):
    ds = plane_mod.PreprocessedMRIDataset(_corpus(tmp_path), task_type="kspace_generation")
    want = preprocessed_options(
        task_type="kspace_generation",
        input_artifact=None,
        target_artifact=None,
        precision=active_precision(),
    )
    assert want[0] == ("kspace_roles", ["input", "target"])
    assert ds._kspace_keys == ("input", "target")


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(_pair(_corpus(tmp_path))[1])
