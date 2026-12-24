"""The training loss pass: a real def on the class, a per-call collaborator, three ordered stages."""

from __future__ import annotations

import inspect

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    debug_info,
    generator_call,
    losses_pass,
    output_fix,
    snapshots,
    training_metrics,
)

_STAGE_CALLS = ("forward_pass(", "loss_terms(", "report_and_metrics(")


def test_the_hook_stays_a_real_def_in_the_class_body_and_builds_the_collaborator_per_call() -> None:
    method = DiffusionTrainingStrategy._compute_losses_impl
    assert method.__qualname__ == "DiffusionTrainingStrategy._compute_losses_impl"
    assert "DiffusionLossAssembler(self).run(" in inspect.getsource(method)
    assert not any("assembler" in name for name in vars(DiffusionTrainingStrategy))


def test_stages_run_in_the_original_order_after_the_score_sde_handoff() -> None:
    src = inspect.getsource(losses_pass._run)
    positions = [src.index(call) for call in _STAGE_CALLS]
    assert positions == sorted(positions)
    assert src.index("_score_sde") < positions[0]
    assert src.rstrip().endswith("return self._loss_dict_reuse")


@pytest.mark.parametrize(
    ("module", "names"),
    [
        (
            generator_call,
            (
                "_sample_measurement_for_loss",
                "_measurement_noise_sigma",
                "_build_generator_kwargs",
                "_forward_through_model",
                "_conditions_on_input",
                "_maybe_condition_on_input",
            ),
        ),
        (output_fix, ("_extract_and_fix_output",)),
        (
            training_metrics,
            (
                "_training_metric_inputs",
                "_decode_latent_metric_pair",
                "_record_timestep_error",
                "declared_metric_keys",
                "_pre_dc_built",
                "_pre_dc_fidelity_terms",
            ),
        ),
        (
            snapshots,
            (
                "_build_output_snapshot",
                "_snapshot_realised_acceleration",
                "_emit_cascade_val_snapshot",
                "_model_input_channel_segments",
            ),
        ),
        (debug_info, ("_compute_and_log_debug_info",)),
    ],
)
def test_helpers_are_bound_into_the_class_body(module, names) -> None:
    for name in names:
        assert vars(DiffusionTrainingStrategy)[name] is getattr(module, name)
