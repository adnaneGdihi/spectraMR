"""An input is inverse-transformed once: by the shared step or by the pre_model chain, never both."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    AdapterChainBuilder,
    apply_pre_model,
)
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.utils.input_conversion import declared_second_inverse
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

INPROGRESS = Path(__file__).resolve().parents[5] / "experiments/inprogress"
CONTROL = INPROGRESS / "learnable_acquisition/control_m4raw_fixed_8x_unet.yaml"
ACQUISITION = (
    CONTROL,
    INPROGRESS / "learnable_acquisition/exp_loupe_8x_brain.yaml",
    INPROGRESS / "learnable_acquisition/exp_pilot_8x_brain.yaml",
    INPROGRESS / "active_acquisition/exp_bald_8x_brain.yaml",
)
DDPM = (
    INPROGRESS / "diffusion/baseline_m4raw_ddpm.yaml",
    INPROGRESS / "vf/exp_vf_twin_dps_v2.yaml",
)
KSPACE_COLD = tuple(
    INPROGRESS / f"cold_diffusion/experiment_12_physics_cold_diffusion{v}.yaml" for v in ("", "_v2")
)


def _config(tmp_path: Path, *, channels: str = "real_interleaved", **model) -> TrainingSettings:
    raw = yaml.safe_load(CONTROL.read_text())
    raw["physics"]["coil_processing"]["output"]["channels"] = channels
    raw["model"].update(model)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(path)


def _prepared(config: TrainingSettings, served: torch.Tensor) -> torch.Tensor:
    step = type("_Step", (KspaceMixin,), {})()
    step.config = config
    chains = AdapterChainBuilder(config.adapters).build()
    out = apply_pre_model(chains, step._prepare_model_input(served))
    return out if out.is_complex() else torch.complex(out[:, 0::2], out[:, 1::2])


def _served(config: TrainingSettings, image: torch.Tensor) -> torch.Tensor:
    kspace = fft2c(image)
    if config.physics.coil_processing is None:
        return kspace
    if config.physics.coil_processing.output.channels == "complex":
        return kspace
    return torch.view_as_real(kspace).permute(0, 1, 4, 2, 3).reshape(1, 8, 16, 24)


PLANTED = {
    "complex_coils": {"channels": "complex"},
    "pairs_declared_kspace": {"input_type": "kspace"},
}


@pytest.mark.parametrize("fault", PLANTED.values(), ids=PLANTED)
def test_a_planted_second_inverse_is_refused_by_audit_construction_and_step(
    tmp_path, fault
) -> None:
    config = _config(tmp_path, **fault)
    result = ConfigHealthChecker().check_input_is_inverted_once(config)
    assert not result.passed and result.severity == "error"
    assert "twice" in result.message

    host = SimpleNamespace(
        config=config,
        applies_declared_target_chain=lambda: True,
        applies_declared_input_chain=lambda: True,
        converts_loader_target=lambda _: False,
        reads_raw_batch_target=False,
        validation_applies_declared_chains=lambda: True,
    )
    build = ReconstructionTrainingStrategy._build_adapter_chains
    with pytest.raises(ValueError, match="twice"):
        build(host)
    host.config = _config(tmp_path)
    build(host)

    image = torch.randn(1, 4, 16, 24, dtype=torch.complex64)
    with pytest.raises(ValueError, match="twice"):
        _prepared(config, _served(config, image))


def test_the_audit_runs_the_check(tmp_path) -> None:
    report = ConfigHealthChecker().run_all_checks(_config(tmp_path, channels="complex"))
    failed = [r.check_name for r in report.results if not r.passed]
    assert "input_is_inverted_once" in failed


def test_what_the_shared_step_does_not_convert_is_accepted(tmp_path) -> None:
    unprepared = type("_Unprepared", (), {"prepares_model_input": False})
    planted = _config(tmp_path, channels="complex")
    assert declared_second_inverse(planted, ReconstructionTrainingStrategy)
    assert declared_second_inverse(planted, unprepared) is None
    kspace_model = _config(tmp_path, channels="complex", model_domain="kspace")
    assert declared_second_inverse(kspace_model, ReconstructionTrainingStrategy) is None
    plain = MagicMock(adapters=None)
    assert declared_second_inverse(plain, ReconstructionTrainingStrategy) is None


@pytest.mark.parametrize("arm", ACQUISITION + DDPM, ids=lambda p: p.stem)
def test_the_pair_serving_arms_hand_the_network_the_image(arm) -> None:
    config = TrainingSettings.from_yaml(arm)
    assert ConfigHealthChecker().check_input_is_inverted_once(config).passed
    image = torch.randn(1, 4, 16, 24, dtype=torch.complex64)
    torch.testing.assert_close(
        _prepared(config, _served(config, image)), image, atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("arm", KSPACE_COLD, ids=lambda p: p.stem)
def test_the_kspace_cold_diffusion_arms_train_on_kspace_as_they_validate(arm) -> None:
    config = TrainingSettings.from_yaml(arm)
    image = torch.randn(1, 4, 16, 24, dtype=torch.complex64)
    served = _served(config, image)
    torch.testing.assert_close(_prepared(config, served), fft2c(image))


def test_a_config_without_a_kspace_chain_passes_before_its_model_is_read() -> None:
    assert declared_second_inverse(SimpleNamespace(adapters=None), object) is None
