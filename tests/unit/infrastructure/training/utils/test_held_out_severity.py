"""One owner for the held-out severity grid, and its motion-meta consumer."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.motion_meta_strategy import (
    ConcreteMotionMetaTrainingStrategy,
)
from spectramr.infrastructure.training.utils.held_out_severity import (
    declared_severity_axes,
    held_out_severity_points,
)
from tests.utils.weight_table_stub import weight_table


def _cfg(*, enabled=True, grid=None, legacy=None):
    mk = {"digital_twin_kwargs": {"held_out_severity_grid": legacy}} if legacy else {}
    gates = SimpleNamespace(held_out_severity_eval=enabled, held_out_severity_grid=grid)
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates), model=SimpleNamespace(model_kwargs=mk)
    )


def test_gate_off_returns_nothing() -> None:
    assert held_out_severity_points(_cfg(enabled=False, grid=[2.0])) == []


def test_the_retired_model_kwargs_location_is_never_read() -> None:
    assert held_out_severity_points(_cfg(legacy=[64, 128])) == []


def test_a_grid_value_that_is_not_a_number_raises() -> None:
    with pytest.raises(ValueError):
        held_out_severity_points(_cfg(grid=["two"]))


class _Kin:
    def __init__(self) -> None:
        self.scales: list[float] = []

    def generate_random_motion(
        self, batch_size, max_translation, max_rotation, motion_type, device
    ):
        self.scales.append(max_translation)
        return torch.zeros(batch_size, 3)

    def __call__(self, x, theta):
        return x


def _bare_strategy(grid, monkeypatch):
    s = ConcreteMotionMetaTrainingStrategy.__new__(ConcreteMotionMetaTrainingStrategy)
    s.config = _cfg(grid=grid)
    s.device = torch.device("cpu")
    s.kinematic_op = _Kin()
    s.fiducial = lambda batch_size: torch.zeros(batch_size, 1, 8, 8, dtype=torch.complex64)
    monkeypatch.setattr(
        ConcreteMotionMetaTrainingStrategy,
        "generator_model",
        property(lambda self: lambda x, corrupted_fiducial=None: x),
    )
    s._max_translation, s._max_rotation, s._motion_type = 2.0, 0.1, "smooth"
    s._ensure_image_domain_target = lambda t: t
    s.snapshot_source = lambda *_: contextlib.nullcontext()
    s._capture_model_output = lambda **_: contextlib.nullcontext()
    s.loop_state = LoopState()
    monkeypatch.setattr(s, "env", SimpleNamespace(losses={}), raising=False)
    s.loss_l1 = s.loss_ssim = s.loss_hfen = torch.nn.L1Loss()
    s._fixed_theta, s._lambda_ssim, s._lambda_hfen = None, 0.0, 0.0
    s._loss_weight_table = weight_table({"l1": 1.0})
    return s


def test_the_operator_draws_validation_motion_at_each_level(monkeypatch) -> None:
    from spectramr.config.schemas.enums import HeldOutLevelKind

    monkeypatch.setattr(ConcreteMotionMetaTrainingStrategy, "validation_metrics_computer", None)
    s = _bare_strategy([1.5, 2.0], monkeypatch)
    target = torch.rand(2, 2, 8, 8)
    out = s.validation_step(target, target)
    for level in (1.5, 2.0):
        with s.held_out_level(HeldOutLevelKind.SEVERITY, level):
            s.validation_step(target, target)

    assert "val_psnr" in out and not any("heldout" in k for k in out)
    assert s.kinematic_op.scales == [2.0, 3.0, 4.0]  # in-distribution, then 1.5x, 2x
    assert (s._max_translation, s._max_rotation) == (2.0, 0.1)


def test_the_operator_restores_the_magnitude_when_the_step_raises(monkeypatch) -> None:
    from spectramr.config.schemas.enums import HeldOutLevelKind

    s = _bare_strategy([2.0], monkeypatch)
    with pytest.raises(RuntimeError), s.held_out_level(HeldOutLevelKind.SEVERITY, 2.0):
        assert s._max_translation == 4.0
        raise RuntimeError("step failed")
    assert (s._max_translation, s._max_rotation) == (2.0, 0.1)


# ── held_out_blocker: one planted refusal per shape, and the served cases ──


def _arm(
    *, grid=(1.5, 2.0, 3.0), accel=None, twin=None, macq=None, distill="digital_twin", axes=None
):
    from spectramr.config.schemas.physics import DigitalTwinConfig, MultiAcquisitionConfig
    from spectramr.config.schemas.validation import ValidationGatesConfigSchema

    gates = ValidationGatesConfigSchema(
        held_out_severity_eval=True,
        held_out_severity_grid=list(grid) if grid and not accel else None,
        held_out_accelerations=list(accel) if accel else None,
        held_out_severity_axes=axes,
    )
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        model=SimpleNamespace(model_kwargs={}),
        physics=SimpleNamespace(
            digital_twin=DigitalTwinConfig(**(twin or {"enabled": True, "enable_motion": True})),
            multi_acquisition=MultiAcquisitionConfig(**(macq or {"enabled": True, "method": "afi"})),
        ),
        training=SimpleNamespace(distillation=SimpleNamespace(validation_input=distill)),
        undersampling=None,
        data=SimpleNamespace(bart=SimpleNamespace()),
    )


def _cls(module: str, name: str) -> type:
    import importlib

    return getattr(
        importlib.import_module(f"spectramr.infrastructure.training.strategies.{module}"), name
    )


_VF = ("virtual_fiducial_strategy", "ConcreteVirtualFiducialStrategy")
_DIFFUSION = ("diffusion", "DiffusionTrainingStrategy")
_MACQ = ("multi_acquisition_strategy", "ConcreteMultiAcquisitionStrategy")

_REFUSED = [
    pytest.param(
        _MACQ,
        {"macq": {"enabled": True, "method": "subvoxel_sr"}},
        "reads none of",
        id="macq-twin-stream-unreadable-axis",
    ),
    pytest.param(_VF, {"twin": {"enabled": False}}, "digital_twin is disabled", id="vf-twin-off"),
    pytest.param(
        _VF, {"twin": {"enabled": True, "enable_gibbs": True}}, "reads none of", id="vf-no-axis"
    ),
    pytest.param(
        _VF,
        {"twin": {"enabled": True, "enable_b0": True, "b0_strength": 1.0}, "grid": (3.0,)},
        "exceeds the bound 2",
        id="vf-beyond-the-pr1-bound",
    ),
    pytest.param(
        ("distillation_strategy", "ConcreteDistillationStrategy"),
        {"distill": "loaded"},
        "validation_input is 'loaded'",
        id="distillation-loaded-input",
    ),
    pytest.param(
        ("trajectory_recon_strategy", "TrajectoryReconstructionStrategy"),
        {},
        "non-Cartesian",
        id="trajectory-recon",
    ),
    pytest.param(("tto_strategy", "ConcreteTTOStrategy"), {}, "no ground truth", id="tto"),
    pytest.param(_VF, {"grid": (0.5, 2.0)}, "not beyond the training", id="vf-level-inside"),
    pytest.param(
        ("motion_meta_strategy", "ConcreteMotionMetaTrainingStrategy"),
        {"grid": (1.0,)},
        "must exceed 1",
        id="motion-meta-level-at-one",
    ),
    pytest.param(
        ("motion_meta_strategy", "ConcreteMotionMetaTrainingStrategy"),
        {"axes": ["motion", "b0"]},
        "scales training.motion only",
        id="motion-meta-axis-it-does-not-scale",
    ),
    pytest.param(
        _VF, {"axes": ["gibbs"]}, "does not read gibbs", id="vf-declared-axis-not-read"
    ),
    pytest.param(_VF, {"grid": (2.0, 2.0)}, "share the column suffix", id="vf-duplicate-level"),
    pytest.param(
        _VF, {"grid": (1.5, 1.5000001)}, "share the column suffix", id="vf-near-duplicate-level"
    ),
    pytest.param(
        _DIFFUSION,
        {"grid": (6,)},
        "declare them at validation.gates.held_out_accelerations",
        id="diffusion-severity-grid-names-the-acceleration-key",
    ),
    pytest.param(
        _DIFFUSION,
        {"grid": (6,), "axes": ["motion"]},
        "validation.gates.held_out_accelerations",
        id="diffusion-severity-grid-with-axes",
    ),
    pytest.param(
        ("bloch_manifold_dps_strategy", "BlochManifoldDPSStrategy"),
        {},
        "inference-time sampler",
        id="bloch-manifold-dps",
    ),
    pytest.param(
        ("twin_dps_strategy", "TwinLikelihoodDPSStrategy"),
        {},
        "caller-side DPS sampler",
        id="twin-likelihood-dps",
    ),
    pytest.param(
        ("ib_vf_strategy", "IBVFTrainingStrategy"),
        {"twin": {"enabled": False}},
        "digital_twin is disabled",
        id="ibvf-twin-off",
    ),
    pytest.param(
        ("complex_kspace_diffusion_strategy", "ComplexKspaceDiffusionStrategy"),
        {},
        "held_out_accelerations",
        id="diffusion-subclass-with-its-own-validation-step",
    ),
]


@pytest.mark.parametrize(("where", "arm", "reason"), _REFUSED)
def test_a_grid_the_strategy_cannot_serve_is_refused(where, arm, reason) -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    found = held_out_blocker(_cls(*where), _arm(**arm))
    assert found is not None and reason in found, found
    assert found.startswith("validation.gates.held_out_severity_grid=")


def test_a_diffusion_subclass_without_the_cascade_has_no_acceleration_operator() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    found = held_out_blocker(
        _cls("complex_kspace_diffusion_strategy", "ComplexKspaceDiffusionStrategy"),
        _with_rate(_arm(accel=(6,))),
    )
    assert found is not None and "no held-out acceleration operator" in found
    assert found.startswith("validation.gates.held_out_accelerations=[6.0]")


def test_a_severity_strategy_has_no_acceleration_operator() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    found = held_out_blocker(_cls(*_VF), _with_rate(_arm(accel=(6,))))
    assert found is not None and "no held-out acceleration operator" in found


_SERVED = [
    pytest.param(_VF, {}, id="vf-motion-on"),
    pytest.param(_MACQ, {}, id="macq-b1-method"),
    pytest.param(("vf_admm_strategy", "ConcreteVFADMMStrategy"), {}, id="vf-admm"),
    pytest.param(("distillation_strategy", "ConcreteDistillationStrategy"), {}, id="distillation"),
    pytest.param(
        ("motion_meta_strategy", "ConcreteMotionMetaTrainingStrategy"),
        {"twin": {"enabled": False}},
        id="motion-meta",
    ),
    pytest.param(
        ("motion_meta_strategy", "ConcreteMotionMetaTrainingStrategy"),
        {"twin": {"enabled": False}, "axes": ["motion"]},
        id="motion-meta-declared-motion",
    ),
    pytest.param(_VF, {"axes": ["noise"], "grid": (1.25,)}, id="vf-declared-noise"),
    pytest.param(_DIFFUSION, {"accel": (6, 12)}, id="diffusion-r"),
]


def _with_rate(arm, rate=4.0, ceiling=32.0):
    arm.undersampling = SimpleNamespace(base_acceleration=rate, max_acceleration=ceiling)
    return arm


@pytest.mark.parametrize(("where", "arm"), _SERVED)
def test_a_grid_the_strategy_serves_is_not_refused(where, arm) -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    assert held_out_blocker(_cls(*where), _with_rate(_arm(**arm))) is None


@pytest.mark.parametrize(
    ("accel", "rate", "reason"),
    [
        pytest.param((1.2,), 4.0, "do not exceed the training rate", id="below-the-cascade"),
        pytest.param((4.0, 12.0), 4.0, "do not exceed the training rate", id="at-the-rate"),
        pytest.param((6.0, 8.0), 4.0, "validation.cascade.levels", id="on-a-cascade-rung"),
        pytest.param((6.0,), None, "no undersampling", id="no-training-rate"),
    ],
)
def test_held_out_accelerations_off_the_held_out_range_are_refused(accel, rate, reason) -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    arm = _arm(accel=accel)
    if rate is not None:
        _with_rate(arm, rate)
    found = held_out_blocker(_cls(*_DIFFUSION), arm)
    assert found is not None and reason in found, found


def test_a_held_out_acceleration_above_max_acceleration_is_refused() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    arm = _with_rate(_arm(accel=(6.0, 48.0)), ceiling=32.0)
    found = held_out_blocker(_cls(*_DIFFUSION), arm)
    assert found is not None and "[48.0] exceed undersampling.max_acceleration=32" in found


def test_a_declared_cascade_ladder_is_the_one_a_held_out_rung_must_avoid() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    arm = _with_rate(_arm(accel=(6.0,)))
    arm.validation.cascade = SimpleNamespace(levels=[4, 6])
    found = held_out_blocker(_cls(*_DIFFUSION), arm)
    assert found is not None and "[6.0] are validation.cascade.levels" in found


def test_each_key_is_read_as_its_own_kind() -> None:
    from spectramr.config.schemas.enums import HeldOutLevelKind
    from spectramr.infrastructure.training.utils.held_out_severity import (
        declared_held_out_levels,
    )

    diffusion = _cls(*_DIFFUSION)
    assert declared_held_out_levels(diffusion, _arm(accel=(6,))) == {
        HeldOutLevelKind.ACCELERATION: ("validation.gates.held_out_accelerations", (6.0,))
    }
    assert declared_held_out_levels(diffusion, _arm(grid=(6,))) == {
        HeldOutLevelKind.SEVERITY: ("validation.gates.held_out_severity_grid", (6.0,))
    }


def test_si_refuses_a_grid_only_when_it_integrates_from_a_masked_measurement() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    si = _cls("stochastic_interpolants_strategy", "StochasticInterpolantsStrategy")
    found = held_out_blocker(si, _with_rate(_arm(accel=(6,))))
    assert found is not None and "can score only that rung" in found
    assert "not the validation.gates.held_out_accelerations rungs" in found


def test_declared_axes_are_read_and_an_unknown_axis_is_refused_at_load() -> None:
    from pydantic import ValidationError

    from spectramr.config.schemas.validation import ValidationGatesConfigSchema

    assert declared_severity_axes(_arm()) is None
    assert declared_severity_axes(_arm(axes=["noise", "b0"])) == ("noise", "b0")
    with pytest.raises(ValidationError):
        ValidationGatesConfigSchema(held_out_severity_axes=["motoin"])
    with pytest.raises(ValidationError):
        ValidationGatesConfigSchema(held_out_severity_axes=[])



def test_zero_training_motion_never_reaches_the_motion_meta_operator() -> None:
    """``MotionConfig`` refuses a zero magnitude at load, so no grid can multiply zero motion."""
    from pydantic import ValidationError

    from spectramr.config.schemas.training.motion import MotionConfig

    with pytest.raises(ValidationError):
        MotionConfig(max_translation=0.0)
    with pytest.raises(ValidationError):
        MotionConfig(max_rotation=0.0)


# ── VALIDATION_TWIN: served where validation scores the loaded input ──


def _twin_arm(
    *, grid=None, input_type="image", macq=None, levels=(1.0, 1.25, 1.5, 1.75), motion=True
):
    from spectramr.config.schemas.held_out import HeldOutTwinConfigSchema
    from spectramr.config.schemas.physics import DigitalTwinConfig
    from spectramr.config.schemas.validation import ValidationGatesConfigSchema

    arm = _arm(macq=macq)
    twin = DigitalTwinConfig(enabled=True, marker_type="none", enable_motion=motion)
    gates = ValidationGatesConfigSchema(
        held_out_severity_eval=True,
        held_out_severity_grid=list(grid) if grid else None,
        held_out_twin=HeldOutTwinConfigSchema(levels=list(levels), twin=twin),
    )
    arm.validation = SimpleNamespace(gates=gates)
    arm.model.input_type = input_type
    arm.data = SimpleNamespace(bart=SimpleNamespace())
    return arm


_PATH_A = {"enabled": True, "method": "bssfp_banding", "use_real_stack": True}

_TWIN_SERVED = [
    pytest.param(("conformal_calibration_strategy", "ConformalCalibrationStrategy"), {}),
    pytest.param(("conformal_calibration_strategy", "ValidationBadgeStrategy"), {}),
    pytest.param(("federated_dp_conformal_strategy", "FederatedDPConformalULFStrategy"), {}),
    pytest.param(("adversarial_robustness_strategy", "AdversarialRobustnessStrategy"), {}),
    pytest.param(_MACQ, {"macq": _PATH_A, "motion": False}, id="macq-path-a"),
]


@pytest.mark.parametrize(("where", "arm"), _TWIN_SERVED)
def test_the_validation_twin_is_served_where_validation_scores_the_loaded_input(
    where, arm
) -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    assert _cls(*where).validation_feeds_loaded_input or where == _MACQ
    assert held_out_blocker(_cls(*where), _twin_arm(**arm)) is None


_TWIN_REFUSED = [
    pytest.param(_VF, {}, "does not score the loaded input", id="vf-corrupts-the-target"),
    pytest.param(_MACQ, {}, "does not score the loaded input", id="macq-path-b-synthesises"),
    pytest.param(
        _MACQ,
        {"macq": _PATH_A},
        "validation twin on path A takes the noise axis only",
        id="macq-path-a-motion-twin",
    ),
    pytest.param(
        ("ssdu_strategy", "SSDUReconstructionStrategy"),
        {},
        "does not score the loaded input",
        id="ssdu",
    ),
    pytest.param(
        ("conformal_calibration_strategy", "ConformalCalibrationStrategy"),
        {"grid": (1.5,)},
        "not both",
        id="grid-and-twin",
    ),
    pytest.param(
        ("conformal_calibration_strategy", "ConformalCalibrationStrategy"),
        {"input_type": "kspace"},
        "do not commute with sampling",
        id="kspace-model-input",
    ),
]


@pytest.mark.parametrize(("where", "arm", "reason"), _TWIN_REFUSED)
def test_the_validation_twin_is_refused_where_it_cannot_reach_the_score(where, arm, reason) -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    found = held_out_blocker(_cls(*where), _twin_arm(**arm))
    assert found is not None and reason in found, found


def test_a_step_that_reads_its_measurement_from_the_context_is_refused() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    base = _cls("conformal_calibration_strategy", "ConformalCalibrationStrategy")
    planted = type("_ContextReader", (base,), {"validation_reads_context_measurement": True})
    found = held_out_blocker(planted, _twin_arm())
    assert found is not None and "measurement from the batch context" in found


def test_the_acceleration_column_diffusion_writes_is_the_plans_template() -> None:
    from spectramr.config.schemas.enums import HeldOutLevelKind
    from spectramr.infrastructure.training.utils.held_out_severity import (
        HELD_OUT_KEY_TEMPLATES,
        held_out_acceleration_key,
    )

    template = HELD_OUT_KEY_TEMPLATES[HeldOutLevelKind.ACCELERATION]
    assert held_out_acceleration_key(6.0, "val_psnr") == (
        template.replace("<m>", "psnr").replace("<R>", "6.0")
    )
    assert held_out_acceleration_key(6.0, "val_psnr") == "val_psnr_heldout_6.0x"
