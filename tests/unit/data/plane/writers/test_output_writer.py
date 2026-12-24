"""The plane ``OutputWriter``: the fused channel transform equals ``cast(x.astype(float64) * scale
+ offset)``, and file names, ``.npy`` bytes, frame handling and refusals equal the digests of the
retired Python writer (``owner_frozen.json``). NaN in an integer channel raises naming the file,
where the Python writer wrote 0."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import (
    ModeOutputSchema,
    MultiChannelOutputSchema,
    OutputChannelSchema,
    TemporalOutputSchema,
)
from spectramr.data.plane.writers import output_writer as plane
from tests.unit.data.plane.writers._frozen import digest, frozen

pytestmark = pytest.mark.unit
DTYPES = ["int16", "uint16", "float16", "float32"]
SOURCES = [np.float32, np.float64, np.int16, np.uint8]
FRAME_AXES = [0, 1, 2, 3]


def _multi(dtype="int16", scale=1000.0, offset=0.0, n=2, **kw):
    ch = [
        OutputChannelSchema(name=f"c{i}", scale=scale, offset=offset, dtype=dtype) for i in range(n)
    ]
    return ModeOutputSchema(
        format="npy", multi_channel=MultiChannelOutputSchema(enabled=True, channels=ch), **kw
    )


def channel_cases():
    for i, (dtype, src) in enumerate((d, s) for d in DTYPES for s in SOURCES):
        x = (np.random.default_rng(i).standard_normal((2, 5, 4, 3)) * 50).astype(src)
        yield f"channels[{dtype},{np.dtype(src).name}]", _multi(dtype, scale=37.5, offset=-0.0), x


def frame_cases():
    for axis in FRAME_AXES:
        cfg = ModeOutputSchema(
            format="npy", temporal=TemporalOutputSchema(enabled=True, frame_axis_out=axis)
        )
        x = torch.from_numpy(
            np.random.default_rng(axis).standard_normal((3, 4, 5, 2)).astype(np.float32)
        )
        yield f"frames[{axis}]", cfg, x


REFUSALS = [
    (ModeOutputSchema(format="npy"), np.zeros((2, 2))),
    (_multi(n=3), np.zeros((2, 2, 2))),
]


def observe_emit(module, root, cfg, tensor, **kw):
    emitted = module.OutputWriter(cfg, root).emit(tensor, "sub", **kw)
    return [
        [p.name, hashlib.blake2b(p.read_bytes()).hexdigest(), a.dtype.name, a.tobytes("A").hex()]
        for p, a in emitted
    ]


def observe_refusal(module, root, cfg, x):
    with pytest.raises(ValueError) as got:
        module.OutputWriter(cfg, root).write(x, "sub")
    return str(got.value)


@pytest.mark.parametrize("case", list(channel_cases()), ids=lambda c: c[0])
def test_channel_transform_and_files_equal_the_frozen_owner_output(tmp_path, case):
    key, cfg, x = case
    assert digest(observe_emit(plane, tmp_path / "p", cfg, x)) == frozen(key)


@pytest.mark.parametrize("case", list(frame_cases()), ids=lambda c: c[0])
def test_frame_order_and_axis_equal_the_frozen_owner_files(tmp_path, case):
    key, cfg, x = case
    got = observe_emit(plane, tmp_path / "p", cfg, x, frame_order=[2, 0, 1])
    assert digest(got) == frozen(key)


def test_the_fused_transform_is_the_float64_scale_offset_then_cast(tmp_path):
    x = (np.random.default_rng(9).standard_normal((2, 5, 4, 3)) * 50).astype(np.float32)
    cfg = _multi("int16", scale=37.5, offset=0.4)
    for c, (_, got) in enumerate(plane.OutputWriter(cfg, tmp_path).emit(x, "sub")):
        want = np.clip(np.round(x[c].astype(np.float64) * 37.5 + 0.4), -32768, 32767)
        np.testing.assert_array_equal(got, want.astype(np.int16))


def test_nan_in_an_integer_channel_raises_naming_the_file(tmp_path):
    x = np.full((2, 2, 2, 2), np.nan)
    with pytest.raises(ValueError, match=r"^\S+\.npy: NaN has no int16 value") as e:
        plane.OutputWriter(_multi(), tmp_path / "p").write(x, "sub")
    assert str(tmp_path / "p") in str(e.value)
    assert not list((tmp_path / "p").iterdir())


@pytest.mark.parametrize("index", range(len(REFUSALS)))
def test_refusals_equal_the_frozen_owner_refusals(tmp_path, index):
    cfg, x = REFUSALS[index]
    assert digest(observe_refusal(plane, tmp_path / "p", cfg, x)) == frozen(
        f"output_writer_refusal[{index}]"
    )


def test_the_channel_cast_goes_through_the_service(monkeypatch):
    from spectramr.data.plane.writers import service

    calls = []
    real = service.WriterService.cast
    monkeypatch.setattr(service.WRITER, "cast", lambda *a, **k: (calls.append(k), real(*a, **k))[1])
    channel = OutputChannelSchema(name="x", scale=2.0, offset=1.0, dtype="int16")
    out = plane._apply_channel_transform(np.array([1.25, -3.0], np.float32), channel)
    assert calls == [{"scale": 2.0, "offset": 1.0}] and out.tolist() == [4, -5]
