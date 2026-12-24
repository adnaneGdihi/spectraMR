"""The sampler line saliency through the production reverse path, against a zero-filled oracle.

The real ``get_sampler("cold_mri")`` loop receives ``measured_lines`` from the unperturbed
input, as ``sample_reverse_path`` hands it in production. With an identity denoiser the
reconstruction keeps exactly what was measured, so each probe's error change must follow the
zero-filled error change of the same line on the captured rung mask.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.logging_diagnostics import KSpaceLineSaliencyConfigSchema
from spectramr.core.metrics.registry import get_metric
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training import kspace_line_saliency_sampler as sampler_module
from spectramr.infrastructure.training.kspace_line_saliency_sampler import (
    SamplerLineSaliencyRecorder,
)
from tests.unit.infrastructure.training import _saliency_sampler_harness as sh


@pytest.fixture(scope="module")
def arm() -> SimpleNamespace:
    return sh.build_arm()


def _recorder(stride: int = 8) -> SamplerLineSaliencyRecorder:
    return SamplerLineSaliencyRecorder(
        cascade_rung=8.0, pe_dim=-1, max_slices=1, line_stride=stride, chunk=16
    )


def _zf_error(stacked: torch.Tensor, target: torch.Tensor) -> float:
    def image(s: torch.Tensor) -> torch.Tensor:
        return ifft2c(torch.complex(s[:, 0:1], s[:, 1:2])).abs()

    return float(get_metric("nrmse").compute_metric(image(stacked), image(target)))


def test_drop_and_add_follow_the_zero_filled_oracle_on_the_rung_mask(arm) -> None:
    host = sh.host(arm, KSpaceLineSaliencyConfigSchema(enabled=True))
    batch = sh.batch()
    x = batch["input"]
    recorder = _recorder()
    recorder.observe_sampler(host, x, batch["target"], batch, torch.ones(1))
    assert recorder.refusal is None, recorder.refusal
    gen = host.generator_model
    assert gen.measured_lines and all(m is not None for m in gen.measured_lines)

    captured = {}

    def capture(y: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        captured["mask"] = mask[:1]
        return y, mask

    vars(host)["_line_saliency_perturb"] = capture
    stamp = torch.full((1,), recorder.timestep)
    host._generate_validation_prediction(
        x, x, stamp, batch, {"batch_idx": 1}, start_timestep=recorder.timestep, accel=None
    )
    vars(host)["_line_saliency_perturb"] = None
    rung = (captured["mask"].reshape(-1, sh.N).amax(0) > 0).float().reshape(1, 1, 1, sh.N)
    zf0 = _zf_error(x * rung, x)
    for mode in ("drop", "add"):
        rows = [r for r in recorder.rows if r["mode"] == mode]
        if mode == "add":  # a line beside a measured one is not a pure zero-fill probe
            near = torch.nn.functional.max_pool1d(rung.reshape(1, 1, -1), 3, 1, 1).reshape(-1)
            rows = [r for r in rows if near[r["line"]] == 0]
        assert len(rows) > 2
        probe, oracle = [], []
        for r in rows:
            m = rung.clone()
            m[..., r["line"]] = 0.0 if mode == "drop" else 1.0
            probe.append(r["delta"])
            oracle.append(_zf_error(x * m, x) - zf0)
        corr = torch.corrcoef(torch.tensor([probe, oracle]))[0, 1]
        assert float(corr) > 0.99, (mode, float(corr))


def test_coil_maps_are_estimated_once_per_slice(arm) -> None:
    host = sh.host(arm, KSpaceLineSaliencyConfigSchema(enabled=True))
    host.config.model.model_type = "kspace_cold_diffusion"  # takes coil maps
    calls = []

    def estimate(inp: torch.Tensor) -> torch.Tensor:
        calls.append(int(inp.shape[0]))
        return torch.ones(inp.shape[0], 1, sh.N, sh.N, dtype=torch.complex64)

    vars(host)["_smaps_from_measured_input"] = estimate
    batch = sh.batch()
    recorder = _recorder(stride=32)
    recorder.observe_sampler(host, batch["input"], batch["target"], batch, torch.ones(1))
    assert recorder.refusal is None, recorder.refusal
    assert recorder.forwards > 3
    assert calls == [1], "one estimate from the unperturbed input, held for every copy"
    assert vars(host)["_smaps_from_measured_input"] is estimate


@pytest.mark.parametrize(
    "error", [ValueError("a probe defect"), torch.OutOfMemoryError("CUDA out of memory")]
)
def test_a_failing_probe_is_recorded_and_the_stash_restored(
    arm, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    host = sh.host(arm, KSpaceLineSaliencyConfigSchema(enabled=True))
    sentinel = object()
    vars(host)["_rung_mask"] = sentinel

    def broken(*_a: object, **_k: object) -> None:
        raise error

    monkeypatch.setattr(sampler_module, "probe_slice", broken)
    batch = sh.batch()
    recorder = _recorder()
    recorder.observe_sampler(host, batch["input"], batch["target"], batch, torch.ones(1))
    assert type(error).__name__ in recorder.refusal and recorder.done
    assert vars(host)["_rung_mask"] is sentinel
    assert "_smaps_from_measured_input" not in vars(host)
    # Probing stops for the rest of the run: a second batch adds nothing.
    recorder.observe_sampler(host, batch["input"], batch["target"], batch, torch.ones(1))
    assert recorder.rows == []
