"""Each adapter applies its own authors' normalisation and reconstructs the cohort mask it is handed.

The upstream objects are stubbed where they would need an accelerator, or run on CPU behind
a ``.cuda()`` shim; what is checked is the adapter's side of the contract -- what it hands
the upstream, and what it hands back.
"""

from __future__ import annotations

import pytest
import torch
from spectramr_baselines._cdiffmr_upstream import _UPSTREAM_NETWORK_FILE
from spectramr_baselines._normalization import peak_magnitude, zero_filled
from spectramr_baselines.cdiffmr import CDiffMRBaseline, start_rung
from spectramr_baselines.fdb import _FDB_SCRIPT_UTIL, FDBBaseline
from spectramr_baselines.strategy import build_scoring_ladder

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.diffusion.cold_rung import rung_mask
from tests.unit.plugins.baselines._cohort import ladder_config

needs_cdiffmr = pytest.mark.skipif(
    not _UPSTREAM_NETWORK_FILE.exists(), reason="CDiffMR vendored upstream absent"
)
needs_fdb = pytest.mark.skipif(not _FDB_SCRIPT_UTIL.exists(), reason="FDB vendored upstream absent")


def _scaled(size: int = 32, peak: float = 37.0) -> torch.Tensor:
    x = torch.randn(2, 2, size, size)
    return x / peak_magnitude(x) * peak


@needs_cdiffmr
def test_cdiffmr_trains_on_a_peak_normalised_image(monkeypatch) -> None:
    adapter = CDiffMRBaseline(resolution=32, num_steps=5)
    seen: list[torch.Tensor] = []

    def process(x):
        seen.append(x)
        return x, x

    monkeypatch.setattr(adapter, "_process", lambda: process)

    adapter.training_loss(_scaled())

    torch.testing.assert_close(peak_magnitude(seen[0]).flatten(), torch.ones(2))


def _cdiffmr(resolution: int = 32, num_steps: int = 5) -> CDiffMRBaseline:
    """A small network: the reverse-process tests replace or bypass it."""
    return CDiffMRBaseline(
        resolution=resolution,
        num_steps=num_steps,
        opt_overrides={"emb_channels": 32, "num_res_blocks": 1},
    )


def _unguarded(monkeypatch, adapter: CDiffMRBaseline) -> list[int]:
    """Run upstream's loop on CPU: ``.cuda()`` becomes the identity, the guard is bypassed.

    Returns the list the starting rung of every upstream ``sample`` call is appended to.
    """
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(
        adapter,
        "sample",
        lambda x_start, x_obs, mask, *, batch_size, timesteps: adapter._reverse(
            x_start, x_obs, mask, batch_size, timesteps
        ),
    )
    process = adapter._process()
    real, starts = process.sample, []

    def spy(*args, t=None, **kwargs):
        starts.append(t)
        return real(*args, t=t, **kwargs)

    monkeypatch.setattr(process, "sample", spy)
    return starts


class _Constant(torch.nn.Module):
    """A restorer that ignores its input, so only data consistency can carry the data."""

    def forward(self, x, t):
        return torch.full_like(x, 0.1)


def _cohort_masks(size: int) -> dict[int, torch.Tensor]:
    ladder = build_scoring_ladder(ladder_config(acquired_pe_lines=size), None)
    plane = torch.ones(1, 1, size, size, dtype=torch.complex64)
    return {
        level: rung_mask(ladder.process, torch.full((1,), int(rung.timestep)), plane, None)
        for level, rung in zip(ladder.levels, ladder.rungs, strict=True)
    }


def _measured(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return fft2c(torch.complex(x[:, :1], x[:, 1:])) * mask


@pytest.mark.parametrize(
    ("acceleration", "rung"), [(2, 16), (8, 46), (32, 76), (1, 1), (100, 100), (1000, 100)]
)
def test_the_start_rung_follows_the_log_sampling_rate_ladder(acceleration, rung) -> None:
    assert start_rung(acceleration, 100) == rung


def test_a_start_rung_below_one_x_is_refused() -> None:
    with pytest.raises(ValueError, match="below 1"):
        start_rung(0.5, 100)


class _Oracle(torch.nn.Module):
    """The upstream network's seat, answering every step with the clean image."""

    def __init__(self, truth: torch.Tensor) -> None:
        super().__init__()
        self.truth = truth

    def forward(self, x, t):
        return self.truth.expand_as(x)


def _validated(monkeypatch, net: torch.nn.Module, level: int, x: torch.Tensor):
    """``(adapter, own mask, output, starting rungs)`` for one level on the own ladder."""
    adapter = _cdiffmr(resolution=256, num_steps=100)
    adapter.upstream = net
    starts = _unguarded(monkeypatch, adapter)
    mask = adapter.validation_mask(level, tuple(x.shape), x.device)
    out = adapter.validation_sample(x, x, mask=mask, acceleration=level)
    return adapter, mask, out, starts


@needs_cdiffmr
@pytest.mark.parametrize("level", [2, 8, 32])
def test_cdiffmr_on_its_own_ladder_recovers_the_truth_under_an_oracle(monkeypatch, level) -> None:
    """Measured on the start rung's own mask, no line is left unfilled."""
    torch.manual_seed(level)
    x = torch.randn(1, 2, 256, 256)
    adapter, mask, out, starts = _validated(monkeypatch, _Oracle(x / peak_magnitude(x)), level, x)
    assert starts == [{2: 16, 8: 46, 32: 76}[level]]
    assert float((out - x).norm() / x.norm()) < 1e-5
    kept = int(mask[0, 0, 0].sum())
    assert adapter.provenance()["validation_rungs"] == (
        f"R={level}: t={starts[0]}, realised R=256/{kept}={256 / kept:.3g}"
    )


@needs_cdiffmr
@pytest.mark.parametrize("level", [2, 8, 32])
def test_cdiffmr_reproduces_and_depends_on_the_measured_lines(monkeypatch, level) -> None:
    torch.manual_seed(level)
    x = torch.randn(1, 2, 256, 256)
    _, mask, out, _ = _validated(monkeypatch, _Constant(), level, x)
    bump = ifft2c(torch.randn(1, 1, 256, 256, dtype=torch.complex64) * mask)
    moved = x + torch.cat([bump.real, bump.imag], dim=1)
    _, _, out_moved, _ = _validated(monkeypatch, _Constant(), level, moved)
    for inp, rec in ((x, out), (moved, out_moved)):
        err = (_measured(rec, mask) - _measured(inp, mask)).abs().max()
        assert float(err) < 1e-5 * float(_measured(inp, mask).abs().max())
    assert not torch.allclose(out, out_moved)


@needs_cdiffmr
def test_dc_is_on_and_restores_lines_a_foreign_mask_would_lose(monkeypatch) -> None:
    """PLANTED VIOLATION: with the option file's ``is_dc: false`` a foreign mask's lines are lost.

    On its own ladder the start rung's lines persist through ``x0_step_down`` either way;
    DC is what keeps a measurement whose lines the rung does not hold. Driven below
    ``validation_sample``, which refuses any mask but the ladder's own.
    """
    adapter = _cdiffmr(resolution=256, num_steps=100)
    adapter.upstream = _Constant()
    _unguarded(monkeypatch, adapter)
    assert adapter._process().is_dc is True
    foreign = _cohort_masks(256)[8]
    x = torch.randn(1, 2, 256, 256)
    x_obs = zero_filled(x, foreign)
    errors = {}
    for dc in (True, False):
        adapter._process().is_dc = dc
        out = adapter._reverse(x_obs, x_obs, foreign, 1, 46)
        errors[dc] = float((_measured(out, foreign) - _measured(x, foreign)).abs().max())
    scale = float(_measured(x, foreign).abs().max())
    assert errors[True] < 1e-5 * scale < 0.1 * scale < errors[False]


@needs_cdiffmr
def test_a_mask_other_than_the_ladders_own_is_refused() -> None:
    adapter = _cdiffmr(resolution=256, num_steps=100)
    x = torch.randn(1, 2, 256, 256)
    with pytest.raises(ValueError, match="own ladder's rung t=46"):
        adapter.validation_sample(x, x, mask=_cohort_masks(256)[8], acceleration=8)


@needs_cdiffmr
def test_cdiffmr_validation_seeds_from_the_masked_input_and_restores_its_units(
    monkeypatch,
) -> None:
    adapter = _cdiffmr()
    calls: list[dict] = []

    def sample(x_start, x_obs, mask, *, batch_size=1, timesteps=None):
        calls.append({"x_start": x_start, "x_obs": x_obs, "mask": mask, "t": timesteps})
        return x_start

    monkeypatch.setattr(adapter, "sample", sample)
    x = _scaled()
    mask = adapter.validation_mask(2, tuple(x.shape), x.device)

    out = adapter.validation_sample(x, torch.zeros_like(x), mask=mask, acceleration=2)

    assert [c["t"] for c in calls] == [start_rung(2, 5)] * 2
    assert all(c["mask"].shape == (1, 1, 32, 32) for c in calls)
    assert all(c["x_obs"] is c["x_start"] for c in calls)
    torch.testing.assert_close(out, zero_filled(x, mask), atol=1e-4, rtol=1e-5)


@needs_cdiffmr
def test_cdiffmr_validation_runs_one_reverse_loop_per_slice(monkeypatch) -> None:
    """A whole validation volume in one loop ran the upstream UNet out of memory (8983368_0)."""
    adapter = _cdiffmr()
    sizes: list[int] = []

    def sample(x_start, x_obs, mask, *, batch_size=1, timesteps=None):
        sizes.append(x_start.shape[0])
        assert batch_size == x_start.shape[0] == mask.shape[0]
        return x_start

    monkeypatch.setattr(adapter, "sample", sample)
    x = torch.randn(3, 2, 32, 32)
    mask = adapter.validation_mask(2, tuple(x.shape), x.device)

    out = adapter.validation_sample(x, torch.zeros_like(x), mask=mask, acceleration=2)

    assert sizes == [1, 1, 1]
    assert out.shape == x.shape


@needs_fdb
def test_fdb_trains_on_a_peak_normalised_image(monkeypatch) -> None:
    adapter = FDBBaseline(image_size=32)
    seen: list[torch.Tensor] = []

    def training_losses(model, x_0, t, model_kwargs):
        seen.append(x_0)
        return {"loss": x_0.abs().flatten(1).mean(1)}

    monkeypatch.setattr(adapter._diffusion, "training_losses", training_losses)

    adapter.training_loss(_scaled())

    torch.testing.assert_close(peak_magnitude(seen[0]).flatten(), torch.ones(2))
