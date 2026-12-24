"""Members moved to ``strategies/base_support`` stay literal attributes of ``BaseTrainingStrategy``'s body.

``cls.__dict__`` ownership reads, ``super().<m>()`` from an override and the Bend coverage
table all need the binding on the class itself, of the same kind the method had.
"""

from __future__ import annotations

import importlib

import pytest

from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

SUPPORT = "spectramr.infrastructure.training.strategies.base_support."

#: module -> (instance members, classmethods)
BOUND = {
    "capabilities": (
        (
            "applies_declared_target_chain",
            "applies_declared_input_chain",
            "validation_applies_declared_chains",
            "applies_declared_post_model",
            "builds_own_model_input",
            "held_out_level",
        ),
        (
            "validation_emits_rung_keys_only",
            "converts_loader_target",
            "builds_own_model_input_for",
            "reaches_base_width_guard",
            "target_width_guard_deferral",
            "resolve_inference_family",
            "resolve_paradigm",
            "resolve_inference_requirement",
            "standalone_infer_blocker",
            "held_out_level_blocker",
            "hallucination_test_blocker",
        ),
    ),
    "refusals": (
        (
            "_refuse_unconsumed_data_consistency",
            "_refuse_unapplied_r1",
            "_refuse_unread_critic_knobs",
            "_refuse_undeliverable_held_out",
        ),
        (),
    ),
    "adapter_chains": (
        ("_build_adapter_chains", "_sync_schedulers_after_param_group_addition", "apply_adapters"),
        (),
    ),
    "input_contract": (
        ("_ensure_image_domain_target", "_ensure_input_contract_guard", "_declare_model_input"),
        (),
    ),
    "snapshots": (
        (
            "_snapshot_views",
            "save_debug_snapshot",
            "_prepared_image_keys",
            "_snapshot_context",
            "_snapshot_mask_pattern",
            "_snapshot_provenance",
            "snapshot_source",
            "_capture_model_output",
        ),
        (),
    ),
    "step_metrics": (("get_last_metrics", "declared_metric_keys", "drain_window_metrics"), ()),
    "owned_state": (
        (
            "_env_owned_param_ids",
            "strategy_state_dict",
            "_stateful_losses",
            "owned_modules",
            "register_owned_module",
            "call_owned",
            "inner_for_call",
            "forward_of",
            "checkpoint_models",
            "_materialize_owned_state",
            "check_strategy_state",
            "_check_loss_states",
            "load_strategy_state_dict",
        ),
        (),
    ),
    "loss_weights": (
        (
            "_log_loss_objective",
            "_ensure_declared_losses_present",
            "_get_loss_weight",
            "_live_loss_weight",
            "_live_weight_is_declared",
            "_optional_live_weight",
            "_live_or_static_weight",
            "_verify_strategy_config",
            "_log_config_features",
        ),
        (),
    ),
    "loss_orchestration": (
        ("sync_scheduled_loss_weights", "_compute_losses", "_handle_anomalies"),
        (),
    ),
    "gradient_clipping": (
        (
            "_get_gradient_clipping_config",
            "_get_gradient_logging_config",
            "_compute_gradient_norm",
            "_check_and_log_gradient_anomalies",
            "_clip_and_log_gradients",
        ),
        (),
    ),
}

PROPERTIES = {
    "loss_weights": ("_weight_table", "_declared_loss_keys", "_warmup_gated_loss_keys"),
}

CASES = [
    (module, name, is_cls)
    for module, (plain, classmethods) in BOUND.items()
    for name, is_cls in [(n, False) for n in plain] + [(n, True) for n in classmethods]
]


@pytest.mark.parametrize(("module", "name", "is_classmethod"), CASES)
def test_member_is_bound_in_the_class_body_from_its_module(module, name, is_classmethod) -> None:
    source = importlib.import_module(SUPPORT + module)
    bound = BaseTrainingStrategy.__dict__[name]
    if is_classmethod:
        assert isinstance(bound, classmethod), f"{name} must stay a classmethod"
        assert bound.__func__ is getattr(source, name)
    else:
        assert bound is getattr(source, name)


def test_an_override_reaches_the_bound_classmethod_through_super() -> None:
    class Sub(BaseTrainingStrategy):
        @classmethod
        def held_out_level_blocker(cls, config, kind):
            return ("sub", super().held_out_level_blocker(config, kind))

        def _compute_losses_impl(self, *args, **kwargs):  # pragma: no cover - stub
            return {}

    from spectramr.config.schemas.enums import HeldOutLevelKind

    assert Sub.held_out_level_blocker(object(), HeldOutLevelKind.VALIDATION_TWIN) == ("sub", None)


@pytest.mark.parametrize(
    ("module", "name"), [(m, n) for m, names in PROPERTIES.items() for n in names]
)
def test_property_is_bound_in_the_class_body_from_its_module(module, name) -> None:
    source = importlib.import_module(SUPPORT + module)
    bound = BaseTrainingStrategy.__dict__[name]
    assert isinstance(bound, property)
    assert bound.fget is getattr(source, name)


def test_resolve_legacy_batch_stays_a_staticmethod() -> None:
    from spectramr.infrastructure.training.strategies.base_support import loss_orchestration

    bound = BaseTrainingStrategy.__dict__["_resolve_legacy_batch"]
    assert isinstance(bound, staticmethod)
    assert bound.__func__ is loss_orchestration._resolve_legacy_batch
