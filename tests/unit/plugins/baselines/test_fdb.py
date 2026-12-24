"""FDB validation runs the authors' reverse bridge on the cohort mask it is handed, observed.

Small builds only: 32 x 32 with ``bridge_steps=8``, so a mask at R = 2 runs 8 steps.
``monkeypatch.chdir`` keeps upstream's ``w.npy`` out of the repository root.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import torch
from spectramr_baselines._fdb_mask import bridge_test_steps
from spectramr_baselines._normalization import peak_magnitude
from spectramr_baselines.fdb import _FDB_SCRIPT_UTIL, FDBBaseline

pytestmark = pytest.mark.skipif(
    not _FDB_SCRIPT_UTIL.exists(), reason="FDB vendored upstream absent"
)

_SIZE = 32


def _build(**kwargs) -> FDBBaseline:
    adapter = FDBBaseline(
        image_size=_SIZE,
        bridge_steps=8,
        undersampling_rate=2,
        model_kwarg_overrides={"num_channels": 32},
        **kwargs,
    )
    return adapter.eval()


@pytest.fixture(autouse=True)
def _isolate_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def _kspace(bridge, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return bridge.fft2c(torch.complex(x[:, 0:1], x[:, 1:2])) * mask


def _lines(*ranges: tuple[int, int], every: int = 4) -> torch.Tensor:
    """A ``[1, 1, H, W]`` phase-encode line mask: central runs plus every ``every``-th line."""
    lines = torch.zeros(_SIZE)
    for lo, hi in ranges:
        lines[lo:hi] = 1
    lines[::every] = 1
    return lines.expand(1, 1, _SIZE, _SIZE).clone()


#: 16 of 32 lines (R = 2) and 12 of 32 (R = 8/3), both covering the last radius.
_HALF = _lines((11, 22))
_SPARSE = _lines((12, 21), every=8)


class _Oracle(torch.nn.Module):
    """The upstream network's seat, answering every step with the clean image."""

    def __init__(self, truth: torch.Tensor) -> None:
        super().__init__()
        self.truth = truth
        # The upstream loop reads its device off the first parameter.
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, t, **kwargs):
        return self.truth.expand_as(x)


def _sample(adapter, x, mask=_HALF, acceleration=2, keys=None):
    keys = [f"slice{i}" for i in range(x.shape[0])] if keys is None else keys
    return adapter.validation_sample(x, x, mask=mask, acceleration=acceleration, slice_keys=keys)


def test_each_slice_runs_the_bridge_at_its_realised_rate(monkeypatch) -> None:
    adapter = _build()
    seen: list[int] = []
    real = adapter._new_bridge

    def spy(steps):
        seen.append(steps)
        return real(steps)

    monkeypatch.setattr(adapter, "_new_bridge", spy)
    x = torch.randn(2, 2, _SIZE, _SIZE)
    out = _sample(adapter, x, mask=torch.cat([_HALF, _SPARSE]), acceleration=8)
    assert out.shape == x.shape and out.dtype == torch.float32
    expected = [
        bridge_test_steps(8, 2, Fraction(_SIZE, int(m[0, 0, 0].sum()))) for m in (_HALF, _SPARSE)
    ]
    assert seen == expected == [8, 10]
    assert adapter.provenance()["validation_bridge_steps"] == "R=8: [8, 10]"


def test_a_volume_of_three_slices_runs_the_batch_one_bridge_per_slice() -> None:
    """Upstream `p_sample` broadcasts `M[t]` [B,H,W] against [B,2,H,W]: B=2 happens to align,
    B=3 (or the 18-slice M4Raw volume of job 8983368_1) raised a size mismatch at dim 1."""
    x = torch.randn(3, 2, _SIZE, _SIZE)
    out = _sample(_build(), x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("mask", [_HALF, _SPARSE], ids=["R2", "R8/3"])
def test_the_output_keeps_the_acquired_kspace_in_the_inputs_units(mask) -> None:
    """The last step is upstream's data consistency, so acquired samples survive exactly."""
    adapter = _build()
    x = 7.0 * torch.randn(1, 2, _SIZE, _SIZE)
    out = _sample(adapter, x, mask=mask)
    bridge = adapter._test_bridge(8)
    scale = peak_magnitude(x)
    expected = _kspace(bridge, x / scale, mask)
    got = _kspace(bridge, out / scale, mask)
    assert torch.allclose(got, expected, atol=1e-4 * float(expected.abs().max()))


@pytest.mark.parametrize("mask", [_HALF, _SPARSE], ids=["R2", "R8/3"])
def test_an_oracle_network_returns_the_truth(mask) -> None:
    adapter = _build()
    x = 3.0 * torch.randn(1, 2, _SIZE, _SIZE)
    adapter.upstream = _Oracle(x / peak_magnitude(x))
    out = _sample(adapter, x, mask=mask)
    assert float((out - x).abs().max()) < 1e-5 * float(x.abs().max())


def test_complex_input_comes_back_complex() -> None:
    adapter = _build()
    z = torch.randn(1, 1, _SIZE, _SIZE, dtype=torch.complex64)
    out = _sample(adapter, z)
    assert out.shape == z.shape and torch.is_complex(out)


def test_validation_is_repeatable_and_leaves_the_training_rng_alone() -> None:
    adapter = _build()
    x = torch.randn(1, 2, _SIZE, _SIZE)
    np.random.seed(5)
    expected = np.random.rand(2)
    np.random.seed(5)
    first = _sample(adapter, x)
    assert np.array_equal(np.random.rand(2), expected)
    assert torch.equal(first, _sample(adapter, x))


def test_a_slice_is_reconstructed_alike_whatever_its_batch() -> None:
    """The bridge's mask draw is keyed on the slice, not on its position in the batch."""
    adapter = _build()
    a, b = torch.randn(1, 2, _SIZE, _SIZE), torch.randn(1, 2, _SIZE, _SIZE)
    alone = _sample(adapter, a, keys=["file:3"])
    paired = _sample(
        adapter, torch.cat([b, a]), mask=_HALF.expand(2, 1, -1, -1), keys=["file:4", "file:3"]
    )
    assert torch.equal(alone, paired[1:])
    assert not torch.equal(alone, _sample(adapter, a, keys=["file:5"]))


def test_validation_without_slice_keys_is_refused() -> None:
    x = torch.randn(2, 2, _SIZE, _SIZE)
    with pytest.raises(ValueError, match="one slice key per row"):
        _build().validation_sample(x, x, mask=_HALF, acceleration=2)


def test_an_infeasible_mask_is_refused_with_its_level_named() -> None:
    """Five central lines leave points inside the last radius: upstream would spin forever."""
    narrow = torch.zeros(1, 1, _SIZE, _SIZE)
    narrow[..., 14:19] = 1
    x = torch.randn(1, 2, _SIZE, _SIZE)
    with pytest.raises(ValueError, match=r"level R=32: .*cannot finish"):
        _sample(_build(), x, mask=narrow, acceleration=32)


def test_multicoil_is_refused_not_guessed() -> None:
    adapter = _build()
    adapter._model_kwargs["data_type"] = "multicoil"
    x = torch.randn(1, 2, _SIZE, _SIZE)
    with pytest.raises(NotImplementedError, match="singlecoil"):
        _sample(adapter, x)


def test_a_size_other_than_image_size_is_refused() -> None:
    x = torch.randn(1, 2, _SIZE * 2, _SIZE * 2)
    with pytest.raises(ValueError, match="image_size"):
        _sample(_build(), x)


def test_the_test_bridge_carries_the_trained_calibration() -> None:
    adapter = _build()
    adapter._diffusion.w = np.linspace(0.0, 0.7, 8)
    bridge = adapter._test_bridge(12)
    assert bridge.num_timesteps == 12
    assert bridge.w.shape == (12,)
    assert bridge.w[0] == 0.0 and bridge.w[-1] == pytest.approx(0.7)


def test_a_resumed_run_loads_its_calibration(tmp_path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    np.save(run / "w.npy", np.full(8, 0.25))
    adapter = _build()
    adapter.set_calibration_dir(run)
    assert np.allclose(adapter._diffusion.w, 0.25)


def test_provenance_records_every_test_knob() -> None:
    record = _build(test_mask_seed=3).provenance()
    assert record["test_mask"] == "cohort rung mask per validation level"
    assert record["test_mask_seed"] == "3"
    assert record["validation_bridge_steps"] == ""


def test_the_calibration_travels_with_the_state_dict() -> None:
    """A fresh process with no ``w.npy`` gets ``w`` back from the checkpoint alone."""
    trained = _build().train()
    trained.training_loss(torch.randn(1, 2, _SIZE, _SIZE))
    assert trained.calibration_w.abs().sum() > 0, "training wrote no calibration"

    fresh = _build()
    fresh._diffusion.w = np.zeros_like(np.asarray(fresh._diffusion.w))
    fresh.load_state_dict(trained.state_dict())
    np.testing.assert_allclose(fresh.calibration(), trained.calibration_w.numpy())


def test_an_uncalibrated_bridge_is_reported(caplog) -> None:
    adapter = _build()
    adapter.calibration_w.zero_()
    adapter._diffusion.w = np.zeros_like(np.asarray(adapter._diffusion.w))
    adapter.calibration()
    assert "all zero" in caplog.text


def test_a_checkpoint_without_the_calibration_buffer_loads_strictly(caplog) -> None:
    """A state dict saved before ``calibration_w`` existed loads under strict=True."""
    legacy = {k: v for k, v in _build().state_dict().items() if k != "calibration_w"}
    adapter = _build()
    adapter._diffusion.w = np.zeros_like(np.asarray(adapter._diffusion.w))
    adapter.load_state_dict(legacy, strict=True)
    assert not adapter.calibration_w.any()
    assert "carries no calibration_w" in caplog.text
    adapter.calibration()
    assert "all zero" in caplog.text
