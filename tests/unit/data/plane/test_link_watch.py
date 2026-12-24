"""A dataset item's links serve one tensor under two keys, so an in-place op through either key
writes both. The item build records each link's tensor version; the collate (the loader's and
the director's guarded one) and the transform entry raise on a write, naming the pair. An
out-of-place op raises nothing and keeps the aliasing, as do the digests."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.unit.data.plane.test_collate_characterisation import fastmri_dataset, fastmri_files
from tests.utils import h5_fixture as h5fx

plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.collation import RobustCollateStrategy, guard_collate  # noqa: E402


def _fastmri(root: Path):
    return fastmri_dataset(fastmri_files(root))


def _m4raw(root: Path):
    from spectramr.data.plane.datasets import M4RawRepetitionDataset

    g = np.random.default_rng(1)
    paths = []
    for r in range(1, 4):
        k = g.standard_normal((2, 2, 8, 6)) + 1j * g.standard_normal((2, 2, 8, 6))
        paths.append(root / f"1000_T1{r:02d}.h5")
        with h5fx.File(paths[-1], "w") as f:
            f["kspace"] = k.astype(np.complex64)
    return M4RawRepetitionDataset(
        paths, single_contrast=True, slice_level_records=True,
        coil_processing_mode="none", target_mode="complex_mean",
    )  # fmt: skip


def _nifti(root: Path):
    from spectramr.data.plane.datasets import universal
    from tests.utils import nifti_fixture as nii

    p = root / "vol.nii"
    vol = np.random.default_rng(2).random((8, 6, 3)).astype(np.float32)
    nii.save(nii.Nifti1Image(vol, np.eye(4)), str(p))
    records = [{"primary_path": str(p), "slice_index": s} for s in range(3)]
    return universal.UniversalMRIDataset(
        records, io_strategy="nifti", load_sensitivity=False, route="nifti"
    )


def _darcy(_root: Path):
    from spectramr.data.plane.datasets import darcy

    return darcy.make_pde_dataset("darcy_2d", 2, 12, length_scale=0.2, run_seed=0, split="train")


FAMILIES = {"kspace_h5": _fastmri, "m4raw": _m4raw, "universal_image": _nifti, "pde": _darcy}
LINKS = {
    "kspace_h5": [("input", "kspace"), ("target", "kspace")],
    "m4raw": [("measured_kspace", "input"), ("kspace", "target")],
    "universal_image": [("kspace", "image"), ("input", "image"), ("target", "image")],
    "pde": [("mri", "target")],
}
CASES = [(f, n, o, w) for f, ls in LINKS.items() for n, o in ls for w in (n, o)]
IDS = [f"{f}-{n}->{o}-write_{w}" for f, n, o, w in CASES]


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    return {f: build(tmp_path_factory.mktemp(f)) for f, build in FAMILIES.items()}


def _director_collate(samples):
    return guard_collate(RobustCollateStrategy().collate)(samples)


def _transform_entry(samples):
    return plane.Lambda(lambda t: t)(samples[0])


ENTRIES = {
    "plane_collate": native.plane_collate,
    "director_collate": _director_collate,
    "transform": _transform_entry,
}


@pytest.mark.parametrize("family", list(LINKS))
def test_each_family_declares_the_links_the_watch_covers(datasets, family):
    assert datasets[family][0]._plane_links == LINKS[family]


def _served_over_one_tensor(family: str, of: str) -> str:
    keys: list[str] = []
    for n, o in (link for link in LINKS[family] if link[1] == of):
        keys += [k for k in (o, n) if k not in keys]
    return re.escape(f"serves {', '.join(map(repr, keys))} over one tensor".replace("'", '"'))


@pytest.mark.parametrize("entry", list(ENTRIES))
@pytest.mark.parametrize(("family", "name", "of", "write"), CASES, ids=IDS)
def test_an_in_place_write_through_a_link_raises(datasets, family, name, of, write, entry):
    s = datasets[family][0]
    s[write].data.add_(1)
    with pytest.raises(RuntimeError, match="make that op out-of-place") as e:
        ENTRIES[entry]([s])
    assert re.search(_served_over_one_tensor(family, of), str(e.value)), str(e.value)


@pytest.mark.parametrize(("family", "name", "of", "write"), CASES, ids=IDS)
def test_an_out_of_place_op_raises_nothing_and_keeps_the_aliasing(
    datasets, family, name, of, write
):
    s = datasets[family][0]
    other = of if write == name else name
    before = s[other].data.clone()
    _ = s[write].data + 1
    assert s[name].data.data_ptr() == s[of].data.data_ptr()
    s[write].set_data(s[write].data * 2)
    if s[name] is s[of]:  # a `same` link is one image object, so a new tensor is both keys'
        assert s[other].data is s[write].data
    else:
        assert torch.equal(s[other].data, before)
    for entry in ENTRIES.values():
        entry([s])


def test_the_watch_travels_with_the_transform_copy(datasets):
    s = datasets["kspace_h5"][0]._plane_copy(False)
    s["target"].data.mul_(2)
    with pytest.raises(RuntimeError, match=_served_over_one_tensor("kspace_h5", "kspace")):
        native.plane_collate([s])


def test_relinking_keeps_the_watch_of_a_kept_link_only(datasets):
    s = datasets["kspace_h5"][0]
    s._plane_links = [("input", "kspace")]
    s["input"].data.add_(1)
    with pytest.raises(RuntimeError, match=re.escape('(links "input" -> "kspace")')):
        native.plane_collate([s])
    t = datasets["kspace_h5"][1]
    t._plane_links = []
    t["target"].data.add_(1)
    native.plane_collate([t])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_after_the_device_move_each_key_is_its_own_tensor(datasets):
    ds = datasets["kspace_h5"]
    batch = native.plane_collate([ds[0], ds[1]])
    cpu = {k: batch[k]["data"] for k in ("kspace", "target")}
    assert cpu["kspace"].data_ptr() == cpu["target"].data_ptr()
    gpu = {k: v.to("cuda") for k, v in cpu.items()}
    gpu["target"].add_(1)
    assert torch.equal(gpu["kspace"].cpu(), cpu["kspace"])
