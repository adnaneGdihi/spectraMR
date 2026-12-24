"""The chains with a loader mask on M4Raw items whose repetitions differ: what the model gets is the
mask times the first repetition, the target is the average, both on one scale, and the batch says
which k-space was masked. Single-contrast (``rss``) and cross-contrast (``rss_image``) routes."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane.project import _KSpaceToInputTransform
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training.snapshot_provenance import (
    REALISED_NOT_RECORDED,
    mask_source,
)
from tests.unit.data.plane.datasets.test_m4raw import _write

S, C, H, W = 2, 2, 32, 32
CROSS = {"single_contrast": False}


@pytest.fixture
def files(tmp_path):
    """Three unrelated repetitions of each of two contrasts."""
    names = [(c, r) for c in ("T1", "T2") for r in (1, 2, 3)]
    return [
        _write(tmp_path / f"1001_{c}{r:02d}.h5", seed, shape=(S, C, H, W))
        for seed, (c, r) in enumerate(names)
    ]


def _dataset(files, **kw) -> M4RawRepetitionDataset:
    kw = {"single_contrast": True, "coil_processing_mode": "none", **kw}
    return M4RawRepetitionDataset(files, target_mode="phase_aligned_mean", **kw)


def _chain(role: str, **kw):
    base = {
        "patch_size": (H, W, 1),
        "trajectory_type": "cartesian",
        "acceleration": 4,
        "center_fraction": 0.08,
        "mask_direction": "phase",
        "phase_encode_axis": -1,
        **kw,
    }
    return build_transform_chain(TransformChainConfig(**base), role)


def _complex(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[0::2], x[1::2])


def _parts(raw, out):
    """The sampled bins, the first repetition and the average as complex coils."""
    m = out["mask"].data[0].bool()
    return m, *(_complex(x) for x in (raw["input"].data, raw["target"].data))


@pytest.mark.parametrize("role", ["train", "val"])
@pytest.mark.parametrize("mode", ["rss", "none"])
def test_the_single_contrast_input_is_the_masked_first_repetition(files, role, mode) -> None:
    raw = _dataset(files, coil_processing_mode=mode)[0]
    m, first, average = _parts(raw, out := _chain(role, coil_processing_mode=mode)(raw))
    x, y = _complex(out["input"].data), _complex(out["target"].data)
    assert (x[:, ~m] == 0).all()
    assert torch.equal(x[:, m], first[:, m])
    assert torch.equal(y, average)
    assert not torch.allclose(x[:, m], y[:, m])
    assert torch.equal(out["measured_kspace"].data, out["input"].data)
    assert mask_source({"mask_source_key": [out["mask_source_key"]]}) == "measured_kspace"


@pytest.mark.parametrize("role", ["train", "val"])
def test_the_cross_contrast_image_input_is_the_zero_filled_first_repetitions(files, role) -> None:
    raw = _dataset(files, **CROSS)[0]
    m, first, average = _parts(raw, out := _chain(role, coil_processing_mode="rss_image")(raw))

    def rss(k: torch.Tensor) -> torch.Tensor:
        return ifft2c(k.permute(0, 3, 1, 2)).abs().square().sum(0).sqrt().permute(1, 2, 0)

    torch.testing.assert_close(out["input"].data[0], rss(first * m), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out["target"].data[0], rss(average), atol=1e-4, rtol=1e-4)
    assert not torch.allclose(out["input"].data[0], rss(average * m), atol=1e-2)


def test_acceleration_one_serves_the_first_repetition(files) -> None:
    raw = _dataset(files)[0]
    first, average = raw["input"].data.clone(), raw["target"].data.clone()
    out = _KSpaceToInputTransform()(raw)
    assert torch.equal(out["input"].data, first)
    assert torch.equal(out["target"].data, average)


def test_a_batch_without_the_stamp_is_not_recorded() -> None:
    assert mask_source({"input": torch.zeros(1)}) == REALISED_NOT_RECORDED
