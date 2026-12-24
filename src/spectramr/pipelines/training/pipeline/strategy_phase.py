"""Phase 5: create the strategy, apply the launch refusals, stamp the twin and held-out provenance."""

import logging

from spectramr.infrastructure.training.held_out_plan import held_out_eval_provenance
from spectramr.infrastructure.training.strategies.loss_folding import declares_inline_objective
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.pipelines.training.pipeline.state import PipelineRun
from spectramr.pipelines.training.validation.twin import peek_validation_twin

logger = logging.getLogger(__name__)


def build_strategy(run: PipelineRun) -> None:
    checkpoint_service = run.checkpoint_service
    config = run.config
    is_sanity_check = run.is_sanity_check
    logging_service = run.logging_service
    metrics_service = run.metrics_service
    pipeline = run.pipeline
    provenance = run.provenance
    strategy = run.strategy
    validate_only = run.validate_only
    # 6. Extract pipeline properties directly
    # Create strategy using factory (pipeline acts as environment)
    # metrics_service is passed explicitly: DI resolution inside the strategy can
    # fail and silently stop image saving.
    if strategy is None:
        factory = TrainingStrategyFactory()
        strategy = factory.create_strategy(
            env=pipeline,
            logging_service=logging_service,
            metrics_service=metrics_service,
            checkpoint_service=checkpoint_service,
        )

    from spectramr.pipelines.test_pass import (
        refuse_kspace_export_at_launch,
    )
    from spectramr.pipelines.test_pass_saliency import refuse_kspace_line_saliency_at_launch

    refuse_kspace_export_at_launch(
        config, strategy, is_sanity_check=is_sanity_check, validate_only=validate_only
    )
    refuse_kspace_line_saliency_at_launch(
        config, strategy, is_sanity_check=is_sanity_check, validate_only=validate_only
    )
    from spectramr.infrastructure.training.sampler_sweep_admission import (
        refuse_sampler_sweep_at_launch,
    )

    _sweep_plan = refuse_sampler_sweep_at_launch(
        config, strategy, is_sanity_check=is_sanity_check, validate_only=validate_only
    )
    if provenance and _sweep_plan is not None:
        provenance["sampler_sweep"] = _sweep_plan
    peek_validation_twin(pipeline, strategy, config)
    # The twin and the held-out operator belong to the strategy, so both are stamped only now.
    try:
        from spectramr.infrastructure.logging.provenance import digital_twin_provenance

        _twin_levels = digital_twin_provenance(config, strategy)
        if provenance and _twin_levels is not None:
            provenance["digital_twin"] = _twin_levels
        _held_out_plan = held_out_eval_provenance(config, strategy)
        if provenance and _held_out_plan is not None:
            provenance["held_out_eval"] = _held_out_plan
        if provenance:
            from spectramr.infrastructure.training.strategies.mixins.validation_objective import (
                declared_unevaluated_terms,
            )

            # val_loss is the objective minus these terms.
            provenance["val_loss_excludes"] = list(declared_unevaluated_terms(strategy))
            _monitor = config.metrics.null_space_monitor
            if _monitor is not None:
                provenance["null_space_monitor"] = _monitor.model_dump()
    except Exception:  # pragma: no cover - provenance never blocks training
        logger.warning("digital twin / held-out provenance capture failed", exc_info=True)
    model_type = config.model.model_type
    logging_service.log_info(f"Strategy: {type(strategy).__name__} (model: {model_type})")

    # Resolve losses from pipeline
    # Use the 'losses' property which consolidates losses_dict and single modules
    losses = pipeline.losses

    # Reached only on the ``env=`` scripting path, which skips the director and so
    # never runs ``LossBuilder.validate()``. Both readers ask the strategy the same
    # question (NN17), so a strategy that declares it owns its objective inline is
    # not warned about here either.
    if not losses and not declares_inline_objective(type(strategy)):
        logging_service.log_warning("No losses were built by LossBuilder; training may fail.")
    run.model_type = model_type
    run.strategy = strategy
