"""Planted violations for ``pre_loss_target_channel_resolution`` (non-negotiable 15).

``base.train_step`` applies ``adapters.pre_loss_target`` to the target and raises
``[DomainMismatch]`` when the result is not ``model.out_channels`` wide. The audit folds the
same chain through the same channel walk and reads the guard's exemptions from the same
predicate (``BaseTrainingStrategy.target_width_guard_deferral``).
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from spectramr.infrastructure.validation.config_health_checker import (
    FATAL_HEALTH_CHECKS,
    ConfigHealthChecker,
)

_S = "spectramr.infrastructure.training.strategies."
RECON = _S + "reconstruction.ReconstructionTrainingStrategy"
BLOCH_SB = _S + "schrodinger_bridge_strategy.BlochSchrodingerBridgeStrategy"
FLOW = _S + "flow_matching_strategy.FlowMatchingStrategy"
IFFT_MAG = ["ifft_kspace_to_image", "magnitude_from_complex"]
CHECK = "pre_loss_target_channel_resolution"


def _cfg(
    *,
    strategy: str = RECON,
    model_type: str = "kspace_gpt",
    out_channels: int | None = 2,
    pre_loss_target: list[str] | None = None,
    pre_model: list[str] | None = None,
    dataset_type: str = "kspace",
    coil_mode: str = "svd",
    num_virtual_coils: int | None = 1,
    diffusion: Any = None,
    equivariant_imaging: Any = None,
) -> Any:
    step = lambda n: types.SimpleNamespace(name=n)  # noqa: E731
    return types.SimpleNamespace(
        training=types.SimpleNamespace(
            strategy_class=strategy,
            training_mode=None,
            diffusion=diffusion,
            equivariant_imaging=equivariant_imaging,
        ),
        model=types.SimpleNamespace(
            model_type=model_type, in_channels=2, out_channels=out_channels, model_kwargs={}
        ),
        data=types.SimpleNamespace(
            coils=types.SimpleNamespace(
                processing_mode=coil_mode, num_virtual_coils=num_virtual_coils
            ),
            dataset_type=dataset_type,
            pairing=types.SimpleNamespace(stacked_combine="joint", single_contrast=True),
        ),
        adapters=types.SimpleNamespace(
            pre_model=[step(n) for n in (pre_model or [])],
            pre_loss_target=[
                step(n) for n in (IFFT_MAG if pre_loss_target is None else pre_loss_target)
            ],
        ),
    )


def _run(cfg: Any):
    return ConfigHealthChecker().check_pre_loss_target_channel_resolution(cfg)


def _red(cfg: Any) -> None:
    res = _run(cfg)
    assert not res.passed and res.severity == "error", res.message
    assert "1ch" in res.message and "model.out_channels=2" in res.message


def _green(cfg: Any) -> str:
    res = _run(cfg)
    assert res.passed, res.message
    return res.message


def test_the_check_is_fatal() -> None:
    assert CHECK in FATAL_HEALTH_CHECKS


# ── Red: the four reproduced arm shapes ─────────────────────────────────────


def test_red_causal_transformer_shape() -> None:
    """experiment_73: no pre_model, reconstruction strategy, 2-ch model, 1-ch target."""
    _red(_cfg())


def test_red_hermitian_fno_recon_shape() -> None:
    """idea_1: fastmri_kspace, pre_model iFFT, reconstruction strategy."""
    _red(
        _cfg(
            model_type="hermitian_fno",
            dataset_type="fastmri_kspace",
            pre_model=["ifft_kspace_to_image"],
        )
    )


def test_red_bloch_schrodinger_bridge_shape() -> None:
    """frontier_bloch_schrodinger_bridge: a diffusion subclass that delegates to base.train_step."""
    _red(
        _cfg(
            strategy=BLOCH_SB,
            model_type="hermitian_fno",
            dataset_type="fastmri_kspace",
            pre_model=["ifft_kspace_to_image"],
            diffusion=types.SimpleNamespace(condition_on_input=False),
        )
    )


def test_red_flow_matching_pfode_shape() -> None:
    _red(
        _cfg(
            strategy=FLOW,
            model_type="hermitian_fno",
            dataset_type="fastmri_kspace",
            pre_model=["ifft_kspace_to_image"],
            diffusion=types.SimpleNamespace(condition_on_input=False),
        )
    )


# ── Green: compliant chains and the documented exemptions ───────────────────


def test_green_when_out_channels_matches_the_folded_width() -> None:
    assert "= model.out_channels" in _green(_cfg(out_channels=1))


def test_green_chain_ending_in_a_two_channel_step() -> None:
    """iFFT alone leaves a complex 1-ch target, real-stacked to 2 by the complex guard."""
    assert "= model.out_channels" in _green(_cfg(pre_loss_target=["ifft_kspace_to_image"]))


def test_no_chain_is_not_this_checks_business() -> None:
    assert "no adapters.pre_loss_target" in _green(_cfg(pre_loss_target=[]))


def test_unknown_adapter_is_undecidable_not_an_error() -> None:
    msg = _green(_cfg(pre_loss_target=["ifft_kspace_to_image", "my_custom_adapter"]))
    assert "my_custom_adapter" in msg


def test_underivable_loader_width_is_undecidable() -> None:
    assert "not derivable" in _green(_cfg(coil_mode="none"))


@pytest.mark.parametrize(
    ("strategy", "flag"),
    [
        (
            _S + "heteroscedastic_ulf_strategy.HeteroscedasticULFStrategy",
            "predicts_distribution_params",
        ),
        (_S + "calibrated_qmap_strategy.CalibratedQMapStrategy", "renders_target_series"),
        (_S + "ssdu_strategy.SSDUReconstructionStrategy", "builds its own model input"),
        (_S + "kspace_inr_strategy.KSpaceINRStrategy", "builds its own model input"),
    ],
)
def test_exempt_strategies_defer(strategy: str, flag: str) -> None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    cls = TrainingStrategyFactory().get_strategy_class(_cfg(strategy=strategy))
    assert cls.reaches_base_width_guard(), "pick a strategy whose step runs the base guard"
    assert flag in _green(_cfg(strategy=strategy))


def test_evidential_unet_defers() -> None:
    assert "evidential_unet" in _green(_cfg(model_type="evidential_unet"))


@pytest.mark.parametrize("condition_on_input", [True, False])
def test_diffusion_condition_on_input_decides(condition_on_input: bool) -> None:
    cfg = _cfg(
        strategy=FLOW,
        model_type="hermitian_fno",
        diffusion=types.SimpleNamespace(condition_on_input=condition_on_input),
    )
    if condition_on_input:
        assert "builds its own model input" in _green(cfg)
    else:
        _red(cfg)


@pytest.mark.parametrize("multicoil", [True, False])
def test_equivariant_imaging_multicoil_operator_decides(multicoil: bool) -> None:
    cfg = _cfg(
        strategy="equivariant_imaging",
        equivariant_imaging=types.SimpleNamespace(multicoil_operator=multicoil),
    )
    with patch(_S + "equivariant_imaging_strategy.model_domains", return_value=(False, False)):
        if multicoil:
            assert "builds its own model input" in _green(cfg)
        else:
            _red(cfg)


def test_own_train_step_without_the_base_guard_is_undecidable() -> None:
    """GANTrainingStrategy applies the chain in its own train_step; the base guard is not its step."""
    assert "base width guard is not its step" in _green(_cfg(strategy="gan"))


def test_pre_model_mismatch_belongs_to_adapter_chain_channel_resolution() -> None:
    cfg = _cfg(out_channels=1, pre_model=["rss_coils_to_magnitude"])
    assert _run(cfg).passed
    other = ConfigHealthChecker().check_adapter_chain_channel_resolution(cfg)
    assert not other.passed and other.severity == "error"


# ── The real arms, through every check ──────────────────────────────────────

_ROOT = Path(__file__).resolve().parents[4]
_ARMS = {
    "exp73": "experiments/inprogress/transformers/experiment_73_causal_transformer.yaml",
    "idea_1": "experiments/inprogress/novel_2026/idea_1_hermitian_fno_recon_4x.yaml",
    "bloch_sb": "experiments/inprogress/frontier_2026/frontier_bloch_schrodinger_bridge.yaml",
    "pfode": "experiments/inprogress/frontier_2026/frontier_flow_matching_pfode.yaml",
}
_FIXED_IN_CORPUS = {"idea_1": 2, "bloch_sb": 1}  # arm -> an out_channels its target chain contradicts
_EXP73_ADAPTERS = types.SimpleNamespace(
    pre_model=[],
    pre_loss_target=[types.SimpleNamespace(name=n) for n in IFFT_MAG],
    post_model=[],
)
_CHANNEL_CHECKS = {"domain_alignment", "adapter_chain_channel_resolution", CHECK}


def _settings(arm: str):
    from spectramr.config.settings import TrainingSettings

    path = _ROOT / _ARMS[arm]
    if not path.exists():
        pytest.skip(f"{_ARMS[arm]} is not in this tree")
    return TrainingSettings.from_yaml(str(path))


def _errors(settings) -> set[tuple[str, str]]:
    report = ConfigHealthChecker().run_all_checks(settings)
    return {(r.check_name, r.message) for r in report.errors}


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_reproduced_arm_is_refused(arm: str) -> None:
    settings = _settings(arm)
    if arm == "exp73":
        # The arm now compares k-space with k-space; put its image-magnitude target back.
        settings = settings.model_copy(update={"adapters": _EXP73_ADAPTERS})
    if arm in _FIXED_IN_CORPUS:
        # The corpus arm is consistent now; put a contradicting width in.
        broken = settings.model.model_copy(update={"out_channels": _FIXED_IN_CORPUS[arm]})
        settings = settings.model_copy(update={"model": broken})
    res = _run(settings)
    assert not res.passed and res.severity == "error", res.message


@pytest.mark.parametrize("arm", ["exp73"])
def test_corrected_arm_passes_every_channel_check(arm: str) -> None:
    """``out_channels: 1`` is one owner fix; no other channel check may refuse it."""
    settings = _settings(arm)
    if arm == "exp73":
        settings = settings.model_copy(update={"adapters": _EXP73_ADAPTERS})
    fixed = settings.model_copy(
        update={"model": settings.model.model_copy(update={"out_channels": 1})}
    )
    before, after = _errors(settings), _errors(fixed)
    assert any(name == CHECK for name, _ in before)
    assert not {name for name, _ in after} & _CHANNEL_CHECKS, after
    assert {name for name, _ in after} <= {name for name, _ in before}


@pytest.mark.parametrize(
    "arm",
    [
        "10_paradigms/exp_02_fourier_neural_operator",
        "physics_driven/experiment_112_deep_unfolding",
        "physics_driven/experiment_38_parallel_imaging_deep_sense",
        "physics_driven/experiment_41_physics_informed_motion_networks_pimn",
        "physics_driven/experiment_53_maxwell_regularized_pinn",
        "physics_driven/experiment_54_neural_operator_reconstruction_fno",
        "physics_driven/experiment_87_pinn_mri",
        "transformers/experiment_73_causal_transformer",
    ],
)
def test_the_arm_compares_its_output_with_a_target_of_its_width(arm: str) -> None:
    """Each of these stopped at the first step with [DomainMismatch]."""
    from spectramr.config.settings import TrainingSettings

    path = _ROOT / "experiments/inprogress" / f"{arm}.yaml"
    if not path.exists():
        pytest.skip(f"{arm} is not in this tree")
    errors = {name for name, _ in _errors(TrainingSettings.from_yaml(str(path)))}
    assert not errors & _CHANNEL_CHECKS, errors
