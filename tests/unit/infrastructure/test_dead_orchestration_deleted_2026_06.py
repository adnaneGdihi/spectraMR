"""Guard: the dead training-orchestration / use-case cluster stays deleted.

2026-06-11 infrastructure cleanup. The whole orchestration web
(``MultiStageTrainingService``, ``ExecutionEngine``, ``TrainingOrchestrationService``,
``DataLoaderManager``, the application use-case factory + ``TrainingUseCase`` /
``TransferLearningUseCase`` and the ``*_use_case`` stubs, plus the broken
``train_gan`` adapter consumers) was confirmed unreachable from every entry point
and removed. This guard fails loudly if any of it is resurrected without wiring a
real consumer (the previous doc claimed it was removed while the files still
existed — see docs/services_reference.rst).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

DELETED_MODULES = [
    "spectramr.infrastructure.services.multi_stage_training_service",
    "spectramr.infrastructure.services.unrolled_training_advisor",
    "spectramr.infrastructure.services.training_orchestration",
    "spectramr.infrastructure.services.training_orchestration.service",
    "spectramr.infrastructure.services.training_orchestration.execution_engine",
    "spectramr.infrastructure.services.training_orchestration.data_loader_manager",
    "spectramr.application.use_cases.factory",
    "spectramr.application.use_cases.training_use_case",
    "spectramr.application.use_cases.transfer_learning_use_case",
    "spectramr.application.use_cases.multi_stage_training_use_case",
    "spectramr.application.use_cases.use_cases",
    "spectramr.application.use_cases.use_cases_3d",
    "spectramr.application.use_cases.requests",
    "spectramr.application.use_cases.inference_use_case",
    "spectramr.application.use_cases.export_model_use_case",
    "spectramr.models.tuning",  # EnhancedHPOptimizer et al.; replaced by infrastructure/hpo (2026-11)
    "spectramr.models.tuning.single_stage_hyperparameter_tuning",
    "spectramr.models.tuning.staged_hyperparameter_tuning",
    "spectramr.models.stability.model_stabilization",
    "spectramr.domain.repositories",
    # Dead parallel loss-config schema with zero production consumers and stale
    # Literal names (vanilla / wgan-gp / kspace_l2) that diverged from the loss
    # registry — a latent trap if ever wired. The live path is LossBuilder /
    # create_loss. Deleted 2026-07 (F1).
    "spectramr.models.losses.schemas",
]

LIVE_MODULES = [
    "spectramr.application.use_cases.nr_metric_validation_use_case",
    "spectramr.application.use_cases.mrf_dictless_matching_use_case",
    "spectramr.models.stability",
    "spectramr.models.stability.manager",
    "spectramr.infrastructure.services",
    "spectramr.domain.services",
]


@pytest.mark.parametrize("mod", DELETED_MODULES)
def test_dead_module_stays_deleted(mod):
    # A leftover directory holding only __pycache__ imports as a source-less namespace
    # package; that is a stale checkout, not a resurrected module.
    try:
        module = importlib.import_module(mod)
    except ModuleNotFoundError:
        return
    assert module.__file__ is None and not any(
        any(Path(p).rglob("*.py")) for p in getattr(module, "__path__", [])
    ), f"{mod} is importable again"


@pytest.mark.parametrize("mod", LIVE_MODULES)
def test_live_module_still_imports(mod):
    assert importlib.import_module(mod) is not None


def test_orchestration_interfaces_gone():
    import spectramr.domain.services as ds
    import spectramr.infrastructure.services as infra

    assert not hasattr(ds, "ITrainingOrchestrationService")
    assert not hasattr(ds, "TrainingOrchestrationService")
    assert not hasattr(infra, "ITrainingOrchestrationService")
