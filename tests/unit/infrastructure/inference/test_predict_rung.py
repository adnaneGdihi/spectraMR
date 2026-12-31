"""``predict --acceleration R`` samples what validation samples at R (#2883).

Validation degrades a fully sampled input to the rung for ``R`` over its acquired
lines and starts the reverse loop at that rung's timestep. Predict now resolves the
same rung through the same owner (:mod:`spectramr.models.diffusion.cold_rung`); the
parity tests drive the predictor the director calls and the production ``cold_mri`` sampler.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.cold_diffusion_inference_strategy import (
    ColdDiffusionInferenceStrategy,
)
from spectramr.infrastructure.inference.predict_rung import RungServer, resolve_predict_rung
from spectramr.models.diffusion.cold_rung import (
    rung_for_acceleration,
    rung_mask,
    schedule_accelerator,
)
from spectramr.models.diffusion.reverse_path import sample_reverse_path
from spectramr.models.diffusion.samplers import get_sampler
from tests.unit.models.diffusion import _reverse_phantom as P
from tests.utils import h5_fixture as h5fx

LO, HI = 5, 56
R = 4.0
MODE = "replace_freeze_dc"
#: A strided schedule: from T-1 the strided steps land on other rungs than from the
#: input's own, so the head changes the output (at ``steps == T`` it costs compute only).
STEPS = 4


class _Generator(nn.Module):
    """``sample()`` is the production ``cold_mri`` loop over a step-sensitive denoiser."""

    _dc_method = "hard"

    def __init__(self, process, reference) -> None:
        super().__init__()
        self.num_timesteps = P.T
        self.kspace_process = process
        self.denoiser = P.StepSensitive(reference, process)
        self.starts: list[int | None] = []

    def sample(self, measurement, mask=None, inference_timesteps=None, **kwargs):
        self.starts.append(kwargs.get("start_timestep"))
        sampler = get_sampler(
            "cold_mri",
            model=self.denoiser,
            num_timesteps=P.T,
            max_acceleration=self.kspace_process.max_accel,
            center_fraction=0.08,
            sampling_steps=inference_timesteps or P.T,
            reverse_mode=MODE,
            kspace_log_scaled=False,
        )
        if mask is None:
            mask = (measurement.abs().sum(dim=1, keepdim=True) > 1e-6).float()
        return sampler.sample(
            measurement,
            mask,
            start_timestep=kwargs.get("start_timestep"),
            measured_lines=kwargs.get("measured_lines"),
        )


def _reference() -> torch.Tensor:
    band = torch.zeros(1, 1, P.H, 1)
    band[:, :, LO : HI + 1] = 1.0
    return P.kspace() * band


def _scan(tmp_path: Path, mask: torch.Tensor | None = None) -> Path:
    path = tmp_path / "scan.h5"
    header = (
        '<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD"><encoding><encodingLimits>'
        f"<kspace_encoding_step_1><minimum>{LO}</minimum><maximum>{HI}</maximum>"
        "</kspace_encoding_step_1></encodingLimits></encoding></ismrmrdHeader>"
    )
    with h5fx.File(path, "w") as f:
        f["kspace"] = [0.0]
        f["ismrmrd_header"] = header
        if mask is not None:
            f["mask"] = mask.numpy()
    return path


def _strategy(process, reference) -> ColdDiffusionInferenceStrategy:
    config = {
        "training": {"diffusion": {"timesteps": P.T, "sampling_steps": STEPS}},
        "model": {"input_type": "kspace"},
        "data": {
            "dataset_type": "kspace",
            "coils": {"processing_mode": "none"},
            "processing": DataProcessingConfigSchema(enable_kspace_normalization=False).model_dump(),
        },
    }
    return ColdDiffusionInferenceStrategy(
        _Generator(process, reference), torch.device("cpu"), config, output_domain="kspace"
    )


def _validation(process, reference) -> tuple[torch.Tensor, int]:
    """What the cascade does at R: the rung's timestep, its mask, and a sample from it."""
    rung = rung_for_acceleration(schedule_accelerator(process), R, P.T)
    acquired = process.acquired_lines(reference)
    steps = torch.full((reference.shape[0],), rung.timestep, dtype=torch.long)
    mask = rung_mask(process, steps, reference, acquired)
    gen = _Generator(process, reference)
    out = sample_reverse_path(
        gen,
        reference * mask,
        mask=mask,
        steps=STEPS,
        chunk_size=2,
        start_timestep=rung.timestep,
        measured_lines=acquired,
    )
    return out, rung.timestep


@pytest.mark.parametrize("line_family", [True, False])
def test_acceleration_on_an_undersampled_input_without_a_mask_raises(
    monkeypatch, tmp_path, line_family
) -> None:
    reference = _reference()
    reference[:, :, LO + 1 : HI : 2] = 0.0
    strategy = _strategy(P.process(), reference)
    lines = torch.zeros(2, P.H, dtype=torch.bool)
    lines[:, LO : HI + 1] = True
    if not line_family:  # a 2-D grid process: no line axis, the phase-encode one is declared
        monkeypatch.setattr(type(strategy.rung_process), "line_dim", None)
        monkeypatch.setattr(type(strategy.rung_process), "budgets_bins", True, raising=False)
        monkeypatch.setattr(strategy.rung_process, "phase_encode_axis", -2, raising=False)
        assert strategy.acquisition_line_dim == -2
    with pytest.raises(ValueError, match="fully sampled"):
        RungServer(strategy, R).serve(_scan(tmp_path), reference, {}, lines)


def test_an_unrealised_acceleration_is_a_run_invariant_error(tmp_path) -> None:
    reference = _reference()
    process = P.process()
    with pytest.raises(ConfigurationError, match="round-trip-mismatch"):
        resolve_predict_rung(_strategy(process, reference), _scan(tmp_path), reference, None, 64.0)


def test_nothing_requested_leaves_predict_unchanged(tmp_path) -> None:
    reference = _reference()
    strategy = _strategy(P.process(), reference)
    assert resolve_predict_rung(strategy, _scan(tmp_path), reference, None, None) is None
    assert resolve_predict_rung(SimpleNamespace(), _scan(tmp_path), reference, None, None) is None


def _predict(monkeypatch, process, oracle, measured, source: Path, acceleration, feed=None):
    """The slices through the predictor ``infer`` hands the director, one row per call."""
    from spectramr.pipelines import infer

    monkeypatch.setattr(infer, "_predict_conditioning", lambda *a: None)
    monkeypatch.setattr(infer, "_predict_contrast", lambda *a: None)
    strategy = _strategy(process, oracle)
    rungs = RungServer(strategy, acceleration)
    predict = infer._batch_predictor(
        SimpleNamespace(), strategy.model, strategy, torch.device("cpu"),
        multi_stage=False, contrast_idx=None, rungs=rungs,
    )  # fmt: skip
    batch = {"source_path": [str(source)], **(feed or {})}
    rows = []
    for i in range(len(measured)):
        strategy.model.denoiser = P.StepSensitive(oracle[i : i + 1], process)
        rows.append(predict(measured[i : i + 1], {**batch, "slice_index": torch.tensor([i])}))
    return torch.cat(rows), rungs.files, strategy.model.starts


def test_predict_at_r_is_what_validation_samples_at_r(monkeypatch, tmp_path) -> None:
    reference = _reference()
    process = P.process()
    want, timestep = _validation(process, reference)
    got, files, starts = _predict(monkeypatch, process, reference, reference, _scan(tmp_path), R)
    torch.testing.assert_close(got, want)
    assert starts == [timestep] * len(reference)
    assert [f["start_timestep"] for f in files] == [timestep], "one record per file"


def test_each_slice_takes_its_own_plane_of_the_files_mask(monkeypatch, tmp_path) -> None:
    reference = _reference()
    process = P.process()
    want, timestep = _validation(process, reference)
    steps = torch.full((len(reference),), timestep, dtype=torch.long)
    planes = rung_mask(process, steps, reference, process.acquired_lines(reference))[:, :1]
    planes = planes.contiguous()
    got, files, _ = _predict(
        monkeypatch, process, reference, reference * planes, _scan(tmp_path, planes), None
    )
    torch.testing.assert_close(got, want)
    assert files[0]["source"] == "mask"


def test_an_input_the_loader_masked_is_not_masked_again(monkeypatch, tmp_path) -> None:
    reference = _reference()
    mask = torch.ones(1, 1, P.H, 1)
    mask[:, :, ::2] = 0.0
    with pytest.raises(ConfigurationError, match="already masked"):
        _predict(
            monkeypatch, P.process(), reference, reference, _scan(tmp_path), R, {"mask": mask}
        )
