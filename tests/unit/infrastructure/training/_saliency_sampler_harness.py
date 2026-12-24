"""A cold-diffusion host for the line saliency tests: the arm's real process and sampler.

No network is built. The process comes from the arm's YAML (``build_process_from_config``);
the sampler is ``get_sampler("cold_mri")`` built as
``scripts/diagnostics/reverse_hallucination_stress.py`` builds it, around a stand-in
denoiser. The host binds the real ``_generate_validation_prediction`` (with the perturbation
seam), ``_cold_rung_input_and_mask`` and ``_sample_multistep_chunked``.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import torch
import yaml

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.config.schemas.logging_diagnostics import KSpaceLineSaliencyConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
    build_process_from_config,
)

ROOT = Path(__file__).resolve().parents[4]
ARM = ROOT / "experiments/inprogress/kspace_filling/experiment_11_acquired_masked.yaml"
N = 256


def stress_script():
    path = ROOT / "scripts/diagnostics/reverse_hallucination_stress.py"
    spec = importlib.util.spec_from_file_location("reverse_hallucination_stress", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Gen:
    """The generator's ``sample()`` seam around the real cold sampler."""

    def __init__(self, sampler, process) -> None:
        self.sampler, self.kspace_process = sampler, process
        self.last_reverse_stats = None
        self.calls: list[int] = []
        self.measured_lines: list[torch.Tensor | None] = []

    def sample(
        self,
        measurement,
        mask,
        inference_timesteps=None,
        smaps=None,
        start_timestep=None,
        measured_lines=None,
        **_kw,
    ):
        # measured_lines is what the production reverse path hands the sampler (the
        # unperturbed input's acquired lines); swallowing it skipped that half of the loop.
        self.calls.append(int(measurement.shape[0]))
        self.measured_lines.append(measured_lines)
        return self.sampler.sample(
            measurement.clone(),
            mask.clone(),
            start_timestep=start_timestep,
            measured_lines=measured_lines,
        )


@functools.cache
def build_arm(kind: str = "identity") -> SimpleNamespace:
    """The arm's real process and cold sampler around a ``kind`` stand-in denoiser."""
    stress = stress_script()
    settings = TrainingSettings.from_yaml(str(ARM))
    doc = yaml.safe_load(ARM.read_text())
    process = build_process_from_config(settings.model_dump(mode="json"), settings=settings)
    process.eval()
    log = bool(settings.data.processing.enable_log_scaling)
    dc, weight, layer = stress.arm_dc(ARM, process, log, 2)
    model = stress.StandIn(process, kind, {"target": None}, layer)
    sampler, _ = stress.build_sampler(doc, model, log, {}, dc, weight, None)
    return SimpleNamespace(process=process, sampler=sampler, settings=settings, log=log)


def host(arm, knob: KSpaceLineSaliencyConfigSchema) -> MagicMock:
    mock = MagicMock()
    gen = Gen(arm.sampler, arm.process)
    mock.generator_model = gen
    mock.device = torch.device("cpu")
    mock.num_timesteps = int(arm.process.num_timesteps)
    mock.mask_generator = arm.process.mask_generator
    mock._is_cold_diffusion.return_value = True
    mock._is_latent_diffusion.return_value = False
    mock._contrast_idx_from_batch = DiffusionTrainingStrategy._contrast_idx_from_batch
    for name in (
        "_generate_validation_prediction",
        "_cold_rung_input_and_mask",
        "_sample_multistep_chunked",
    ):
        setattr(mock, name, MethodType(getattr(DiffusionTrainingStrategy, name), mock))
    mock._metric_transform_views = MethodType(MetricsMixin._metric_transform_views, mock)
    mock._apply_metric_transforms = MethodType(MetricsMixin._apply_metric_transforms, mock)
    mock._apply_masking_and_verify.side_effect = lambda x, m, **_: x * m
    mock._measurement_noise_sigma.return_value = None
    mock._acquired_plane_of.return_value = None
    mock._resolve_validation_sampling_steps.return_value = None
    mock._resolve_validation_ensemble.return_value = 1
    mock.config = SimpleNamespace(
        model=SimpleNamespace(model_type="diffusion_unet", output_type="kspace"),
        data=SimpleNamespace(
            processing=DataProcessingConfigSchema(
                enable_kspace_normalization=False, enable_log_scaling=False
            ),
            acquisition=SimpleNamespace(phase_encode_axis=-1),
            source=SimpleNamespace(test_index_path="test.json", test_pass="infer"),
            coils=None,
        ),
        validation=SimpleNamespace(
            export_kspace=False,
            loader=SimpleNamespace(chunk_size=64),
            sampling=arm.settings.validation.sampling,
            scoring=SimpleNamespace(output_transform="ifft_magnitude", domain=None),
            cascade=arm.settings.validation.cascade,
        ),
        undersampling=SimpleNamespace(base_acceleration=1.0, declares_no_acceleration=True),
        metrics=None,
        training=None,
        logging=SimpleNamespace(diagnostics=SimpleNamespace(kspace_line_saliency=knob)),
    )
    vars(mock)["_line_saliency_perturb"] = None
    vars(mock)["kspace_line_saliency_forward"] = "sampler"
    return mock


PHANTOM = stress_script().phantom(N, N)


def batch() -> dict:
    """One coil, one acquired repetition: lines outside 30..225 were never acquired."""
    k = fft2c(PHANTOM)
    k[..., :30] = 0
    k[..., 226:] = 0
    stacked = torch.cat([k.real, k.imag], dim=1)
    return {
        "input": stacked,
        "target": stacked.clone(),
        "subject_id": ["s1"],
        "slice_index": torch.tensor([7]),
    }


class Loop:
    def __init__(self, strategy, batch):
        self.strategy, self.batch = strategy, batch

    def evaluate(self, *, iteration, epoch, csv_file, split):
        from spectramr.infrastructure.training.kspace_line_saliency_recorder import (
            attached_recorder,
        )

        b = self.batch
        # What validation_step runs after the cascade (see the source pin below).
        attached_recorder(self.strategy).observe_sampler(
            self.strategy, b["input"], b["target"], b, torch.ones(1)
        )
        return {"val_psnr": 20.0}
