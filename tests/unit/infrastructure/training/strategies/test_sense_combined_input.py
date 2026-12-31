"""The physics-driven strategy hands an unrolled network A^H y, real maps and a combined target."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.core.metrics.sense_image_metrics import sense_scoring_pair
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.physics_driven_strategy import (
    PhysicsDrivenTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.sense_combined_input import (
    SenseCombinedInputMixin,
    takes_sense_combined_input,
    unit_norm_maps,
)

pytestmark = pytest.mark.unit

COILS, SIZE = 4, 16


def _config(model_type: str = "unrolled_reconstruction", coils: int = COILS) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, model_kwargs={"num_coils": coils})
    )


def _physics() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(image, unit-norm maps, mask, fully sampled k-space)``."""
    gen = torch.Generator().manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return torch.complex(torch.randn(shape, generator=gen), torch.randn(shape, generator=gen))

    maps = rand(2, COILS, SIZE, SIZE)
    maps = maps / maps.abs().square().sum(1, keepdim=True).sqrt()
    image = rand(2, 1, SIZE, SIZE)
    mask = torch.zeros(2, 1, SIZE, SIZE)
    mask[..., ::2] = 1.0
    return image, maps, mask, fft2c(maps * image)


class _Base:
    """What the mixin wraps: the generic builders, recording what they were given."""

    config = _config()

    def _prepare_batch_context(self, input_batch, target_batch, **kwargs):
        return {"hr": target_batch, **kwargs.get("batch", {})}

    def _prepare_generator_inputs(self, context, image, *, validation=False):
        return image, context

    def _training_metrics_due(self, config, step):
        return True

    def _compute_training_metrics(self, pred, target, **kwargs):
        return {"pred": pred, "target": target, **kwargs}


_Strategy: Any = type("_Strategy", (SenseCombinedInputMixin, _Base), {})


def test_the_network_gets_the_combined_zero_filled_image() -> None:
    _, maps, mask, full = _physics()
    context = {"mask": mask, "coil_sensitivities": maps, "measured_kspace": as_interleaved(full)}
    image, passed = _Strategy()._prepare_generator_inputs(context, as_interleaved(full))
    assert image.shape == (2, 2, SIZE, SIZE)
    # The unsampled lines never reach the network, even from a full measurement.
    assert torch.equal(passed["measured_kspace"], full * mask)
    assert passed["kspace_adjoint_applied"] and not passed["use_dc"]


def test_the_training_target_is_the_combined_reference() -> None:
    image, maps, _, full = _physics()
    context = _Strategy()._prepare_batch_context(
        None, as_interleaved(full), batch={"coil_sensitivities": maps}
    )
    torch.testing.assert_close(as_complex_coils(context["hr"]), image, atol=1e-5, rtol=1e-5)


def test_faded_maps_neither_dim_the_target_nor_amplify_the_score() -> None:
    """ESPIRiT maps fade at the object's edge; network, target and score use unit-norm maps."""
    image, maps, _, full = _physics()
    fade = torch.linspace(0.0, 1.0, SIZE).expand(SIZE, SIZE)
    faded = maps * fade
    inside = (fade.square() >= 1e-2).expand_as(image)
    context = _Strategy()._prepare_batch_context(
        None, as_interleaved(full), batch={"coil_sensitivities": faded}
    )
    torch.testing.assert_close(
        as_complex_coils(context["hr"])[inside], image[inside], atol=1e-5, rtol=1e-5
    )
    assert context["hr"].abs().sum(1, keepdim=True)[~inside].max() == 0
    scored = _Strategy()._compute_training_metrics(
        context["hr"], as_interleaved(full), batch_data={"sensitivity_complex": faded}
    )
    _, reference = sense_scoring_pair(
        context["hr"], scored["target"], scored["batch_data"]["sensitivity_complex"]
    )
    torch.testing.assert_close(reference, as_complex_coils(context["hr"]), atol=1e-5, rtol=1e-5)


def test_the_zero_filled_baseline_is_graded_on_the_loaded_kspace() -> None:
    """A second FFT here scored the zero-filled input at 8 dB instead of 26."""
    _, _, _, full = _physics()
    strategy = _Strategy()
    assert strategy._combining()
    loaded = as_interleaved(full)
    assert validation_prepared_input(strategy, loaded) is loaded


def test_unit_norm_maps_keep_a_volume_layout() -> None:
    _, maps, _, _ = _physics()
    volume = maps.permute(1, 2, 3, 0).unsqueeze(0)
    torch.testing.assert_close(unit_norm_maps(volume * 0.5), volume, atol=1e-6, rtol=1e-5)


def test_volume_maps_fold_to_the_slices_of_the_target() -> None:
    """Validation serves ``[1, C, H, W, D]`` maps beside a target the loop already folded."""
    image, maps, _, full = _physics()
    volume = maps.permute(1, 2, 3, 0).unsqueeze(0)
    context = _Strategy()._prepare_batch_context(
        None, as_interleaved(full), batch={"coil_sensitivities": volume}
    )
    assert context["coil_sensitivities"].shape == maps.shape
    torch.testing.assert_close(as_complex_coils(context["hr"]), image, atol=1e-5, rtol=1e-5)


def test_the_training_metric_scores_the_predicted_coil_kspace() -> None:
    image, maps, _, full = _physics()
    scored = _Strategy()._compute_training_metrics(
        as_interleaved(image), as_interleaved(full), batch_data={"sensitivity_complex": maps}
    )
    torch.testing.assert_close(scored["pred"], scored["target"], atol=1e-5, rtol=1e-5)


def test_the_training_metric_folds_a_volume_to_the_slices_of_the_prediction() -> None:
    image, maps, _, full = _physics()

    def volume(x: torch.Tensor) -> torch.Tensor:  # [D, C, H, W] -> [1, C, H, W, D]
        return x.permute(1, 2, 3, 0)[None]

    scored = _Strategy()._compute_training_metrics(
        as_interleaved(image),
        volume(as_interleaved(full)),
        batch_data={"sensitivity_complex": volume(maps)},
    )
    assert scored["target"].shape[0] == image.shape[0] > 1
    torch.testing.assert_close(scored["pred"], scored["target"], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("missing", ["mask", "coil_sensitivities"])
def test_a_missing_mask_or_map_raises(missing: str) -> None:
    _, maps, mask, full = _physics()
    context = {"mask": mask, "coil_sensitivities": maps, "measured_kspace": full}
    context[missing] = None
    with pytest.raises(ValueError, match="multi-coil unrolled network"):
        _Strategy()._prepare_generator_inputs(context, full)


@pytest.mark.parametrize(
    ("model_type", "coils"), [("unrolled_reconstruction", 1), ("standard_unet", COILS)]
)
def test_other_arms_pass_through(model_type: str, coils: int) -> None:
    class _Other(_Strategy):
        config = _config(model_type, coils)

    assert not takes_sense_combined_input(_Other.config)
    context, x = {"mask": None}, torch.zeros(1, 2, 4, 4)
    image, passed = _Other()._prepare_generator_inputs(context, x)
    assert image is x and passed is context


def test_the_physics_driven_strategy_resolves_it_before_the_generic_builders() -> None:
    mro = PhysicsDrivenTrainingStrategy.__mro__
    assert mro.index(SenseCombinedInputMixin) < mro.index(ReconstructionTrainingStrategy)
    assert PhysicsDrivenTrainingStrategy.builds_own_model_input_for(_config())
    # A declared pre_loss_target would inverse-FFT the combined image a second time.
    assert PhysicsDrivenTrainingStrategy.converts_loader_target(_config())


@pytest.mark.parametrize(("coils", "refused"), [(COILS, True), (1, False)])
def test_infer_is_refused_by_name_for_a_combining_arm(coils: int, refused: bool) -> None:
    config: Any = _config(coils=coils)
    reason = PhysicsDrivenTrainingStrategy.standalone_infer_blocker(config)
    assert (reason is not None) == refused


def test_the_real_setup_marks_the_strategy_before_the_first_batch(monkeypatch) -> None:
    strategy: Any = object.__new__(PhysicsDrivenTrainingStrategy)
    strategy.config, strategy.logging_service = _config(), None
    monkeypatch.setattr(PhysicsDrivenTrainingStrategy, "_verify_strategy_config", lambda _s: None)
    monkeypatch.setattr(PhysicsDrivenTrainingStrategy, "_log_config_features", lambda _s, _l: None)
    with contextlib.suppress(AttributeError):  # the rest of the setup needs a full config
        strategy._setup_strategy_specific_components()
    assert strategy.validation_reads_context_measurement
    assert strategy.prepares_model_input is False
