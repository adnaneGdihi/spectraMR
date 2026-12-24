"""The plane ``assemble_volume`` and ``VolumeAssembler``: slice order, affine, refusals and
messages. Volumes, written arrays and ``.npy`` bytes equal the digests of the retired Python
assembler (``owner_frozen.json``)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import (
    ModeOutputSchema,
    MultiChannelOutputSchema,
    OutputChannelSchema,
)
from spectramr.data.plane.writers import output_writer as plane_ow
from spectramr.data.plane.writers import volume_assembler as plane
from spectramr.data.plane.writers.output_writer import OutputWriter
from spectramr.data.plane.writers.volume_assembler import VolumeAssembler, assemble_volume
from tests.unit.data.plane.writers._frozen import digest, frozen
from tests.utils import h5_fixture as h5fx
from tests.utils import nifti_fixture as nii

pytestmark = pytest.mark.unit


def _slices(n=5, shape=(2, 6, 7), dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    return {i: rng.standard_normal(shape).astype(dtype) for i in rng.permutation(n).tolist()}


ASSEMBLED = [
    _slices(),
    _slices(dtype=np.complex64, seed=1),
    _slices(n=1, shape=(), seed=2),
    {0: np.ones((2, 3), np.float32), 1: np.ones((2, 3), np.float64)},
    {0: np.ones(3, np.complex64), 1: np.ones(3, np.complex128), 2: np.ones(3, bool)},
    {0: torch.arange(6.0).reshape(2, 3), 1: np.zeros((2, 3), np.float32)},
    {0: np.zeros((0, 3)), 1: np.zeros((0, 3))},
    {i: np.arange(12, dtype=">f4").reshape(3, 4)[:, ::2] for i in range(3)},
]
REFUSALS = [
    {},
    {1: np.zeros(2)},
    {0: np.zeros(2), 2: np.zeros(2)},
    {0: np.zeros(2), 1: np.zeros(3)},
]


def _observe_refusal(module, slices):
    with pytest.raises(ValueError) as got:
        module.assemble_volume(slices)
    return str(got.value)


@pytest.mark.parametrize("index", range(len(ASSEMBLED)))
def test_assembled_volumes_equal_the_frozen_owner_volumes(index):
    assert digest(plane.assemble_volume(ASSEMBLED[index])) == frozen(f"assembled[{index}]")


@pytest.mark.parametrize("index", range(len(REFUSALS)))
def test_refusals_equal_the_frozen_owner_refusals(index):
    assert digest(_observe_refusal(plane, REFUSALS[index])) == frozen(f"assemble_refusal[{index}]")


def _configs():
    channels = [
        OutputChannelSchema(name="t1", scale=1000.0, dtype="int16"),
        OutputChannelSchema(name="t2", scale=0.5, offset=-3.0, dtype="uint16"),
        OutputChannelSchema(name="pd", dtype="float16"),
    ]
    multi = MultiChannelOutputSchema(enabled=True, channels=channels)
    return {
        "npy": ModeOutputSchema(format="npy"),
        "h5": ModeOutputSchema(format="h5"),
        "nifti": ModeOutputSchema(format="nifti"),
        "npy_multi": ModeOutputSchema(format="npy", multi_channel=multi),
    }


def _run(cfg, out, slices_by_fid, ow=plane_ow, module=plane):
    a = module.VolumeAssembler(ow.OutputWriter(cfg, out))
    for fid, slices in slices_by_fid.items():
        for i, s in slices.items():
            a.add(fid, i, s)
    paths = a.write_all({fid: np.diag([1.0, 2.0, 3.0, 1.0]) for fid in slices_by_fid})
    return a, paths


def observe_written(cfg, out, ow=plane_ow, module=plane):
    data = {"sub-b": _slices(n=4, shape=(3, 5, 6)), "sub-a": _slices(n=3, shape=(3, 5, 6), seed=3)}
    a, paths = _run(cfg, out, data, ow, module)
    return {
        fid: {
            "names": [p.name for p in paths[fid]],
            "written": a.written(fid),
            "npy_bytes": [
                hashlib.blake2b(p.read_bytes()).hexdigest()
                for p in paths[fid]
                if p.suffix == ".npy"
            ],
        }
        for fid in data
    }


@pytest.mark.parametrize("name", list(_configs()))
def test_written_files_and_arrays_equal_the_frozen_owner_output(tmp_path, name):
    assert digest(observe_written(_configs()[name], tmp_path / "p")) == frozen(f"assembler[{name}]")
    a, _ = _run(_configs()[name], tmp_path / "q", {"sub-a": _slices(n=3, shape=(3, 5, 6))})
    with pytest.raises(ValueError, match="already written"):
        a.volume("sub-a")


def test_duplicate_slices_and_a_missing_affine_raise(tmp_path):
    a = plane.VolumeAssembler(plane_ow.OutputWriter(ModeOutputSchema(format="nifti"), tmp_path))
    a.add("x", 0, np.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match=r"^x: slice 0 was predicted twice\.$"):
        a.add("x", 0, np.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match=r"none is known for \['x'\]"):
        a.write_all({})
    a.discard("x")
    assert a.file_ids == []


def observe_mutated(root, ow=plane_ow, module=plane):
    s = np.zeros((1, 2, 2), np.float32)
    a = module.VolumeAssembler(ow.OutputWriter(ModeOutputSchema(format="npy"), root))
    a.add("x", 0, s)
    s += 7
    a.write_all({})
    return a.written("x")


def test_a_slice_mutated_after_add_is_written_as_mutated(tmp_path):
    assert digest(observe_mutated(tmp_path)) == frozen("assembler_mutated")


def test_the_float32_cast_goes_through_the_service(monkeypatch):
    from spectramr.data.plane.writers import service

    calls = []
    real = service.WriterService.cast
    monkeypatch.setattr(
        service.WRITER, "cast", lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1]
    )
    a = np.zeros(3, np.float32)
    assert plane._float32(a) is a and plane._float32(a.astype(np.float64)).dtype == np.float32
    assert calls == ["float32", "float32"]


def test_write_all_releases_the_slices_and_refuses_them_after(tmp_path):
    """The Python assembler kept them; here a written volume's slices are let go."""
    cfg = next(iter(_configs().values()))
    data = {"sub-a": _slices(n=3, shape=(3, 5, 6))}
    a, _ = _run(cfg, tmp_path, data)
    assert a.file_ids == ["sub-a"] and a._slices["sub-a"] is None
    for call in (
        lambda: a.volume("sub-a"),
        lambda: a.add("sub-a", 9, data["sub-a"][0]),
        lambda: a.write_all({"sub-a": np.eye(4)}),
    ):
        with pytest.raises(ValueError, match=r"sub-a.*already written"):
            call()
    assert a.written("sub-a").shape[-1] == 3


def _assembler(tmp_path, fmt: str) -> VolumeAssembler:
    return VolumeAssembler(OutputWriter(ModeOutputSchema(format=fmt), tmp_path))


def _slice(value: float) -> np.ndarray:
    return np.full((1, 4, 5), value, dtype=np.float32)


def test_slices_are_stacked_in_slice_order_whatever_the_arrival_order(tmp_path):
    asm = _assembler(tmp_path, "h5")
    for idx in (2, 0, 1):
        asm.add("vol", idx, _slice(float(idx)))
    (path,) = asm.write_all({"vol": None})["vol"]
    with h5fx.File(path, "r") as f:
        data = f["data"][()]
    assert data.shape == (1, 4, 5, 3)
    assert [float(data[0, 0, 0, z]) for z in range(3)] == [0.0, 1.0, 2.0]


def test_nifti_volume_carries_the_source_affine(tmp_path):
    affine = np.diag([1.5, 1.5, 4.0, 1.0])
    asm = _assembler(tmp_path, "nifti")
    for idx in range(2):
        asm.add("vol", idx, _slice(1.0))
    (path,) = asm.write_all({"vol": affine})["vol"]
    img = nii.load(str(path))
    assert img.shape == (1, 4, 5, 2)
    assert np.allclose(img.affine, affine)


def test_missing_affine_on_nifti_raises_before_any_write(tmp_path):
    asm = _assembler(tmp_path, "nifti")
    asm.add("a", 0, _slice(1.0))
    asm.add("b", 0, _slice(1.0))
    with pytest.raises(ValueError, match="source affine"):
        asm.write_all({"a": np.eye(4), "b": None})
    assert list(tmp_path.iterdir()) == []


def test_h5_output_needs_no_affine(tmp_path):
    asm = _assembler(tmp_path, "h5")
    asm.add("vol", 0, _slice(1.0))
    assert asm.write_all({})["vol"][0].exists()


def test_a_gap_in_the_slices_raises_naming_the_missing_index():
    with pytest.raises(ValueError, match=r"missing \[1\]"):
        assemble_volume({0: _slice(0.0), 2: _slice(2.0)})


def test_a_repeated_slice_raises(tmp_path):
    asm = _assembler(tmp_path, "h5")
    asm.add("vol", 0, _slice(0.0))
    with pytest.raises(ValueError, match="predicted twice"):
        asm.add("vol", 0, _slice(1.0))


def test_slices_of_different_shape_raise():
    with pytest.raises(ValueError, match="disagree on shape"):
        assemble_volume({0: _slice(0.0), 1: np.zeros((1, 3, 3), np.float32)})


def test_discard_drops_the_file_and_lets_it_be_added_again():
    a = VolumeAssembler(None)  # type: ignore[arg-type]  # add/file_ids never touch the writer
    a.add("f", 0, np.zeros((1, 2, 2)))
    a.discard("f")
    assert "f" not in a.file_ids
    a.add("f", 0, np.ones((1, 2, 2)))
    assert a.volume("f").sum() == 4


def test_discard_of_an_unknown_file_raises():
    with pytest.raises(KeyError):
        VolumeAssembler(None).discard("nope")  # type: ignore[arg-type]
