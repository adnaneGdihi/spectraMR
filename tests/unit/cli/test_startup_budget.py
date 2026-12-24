"""Startup import-budget regression guard.

The ``spectramr`` CLI cold start (notably ``--help``) historically pulled
torch, the full SOTA model catalogue, wandb and scipy *before* argparse
even built the parser — ~8.7 s on ``--help``. The fixes (see
``docs/cli_startup_budget.rst``) keep the parser-construction
path torch-free; these tests are the executable guard.

Each check runs in a **clean subprocess** on purpose: pytest sibling
tests routinely import torch, so asserting ``"torch" not in sys.modules``
in-process would be non-deterministic. A fresh interpreter gives a
truthful answer regardless of suite ordering or whether torch is even
installed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

#: The import budget, and the ONE owner of it. Every check below interpolates
#: this tuple into its subprocess rather than restating the set: the parser
#: guard used to carry its own inline copy, which meant this constant was dead
#: and widening it changed nothing (non-negotiable 17). ``pandas`` is on the
#: list because the metric-discovery walk pulled it in via ``core/__init__``.
HEAVY_MODULES = ("torch", "timm", "wandb", "scipy", "pandas")

#: Packages only specific features use, which config loading (the registry
#: walks) and the startup health checks must not import. On 2026-12-03 they cost
#: ~6 s of a ~11 s `spectramr audit` on a laptop: bitsandbytes (8-bit optimizers),
#: sigpy+numba (ESPIRiT), sklearn+pandas (classification/segmentation metrics),
#: POT (cubical PH loss), torchmetrics+transformers (the metric-backend probe).
DEFERRED_FROM_STARTUP = (
    "bitsandbytes",
    "sigpy",
    "numba",
    "sklearn",
    "pandas",
    "ot",
    "torchmetrics",
    "transformers",
    "gudhi",
)

#: Packages the training pipeline first uses after ``build_strategy``: reporting in
#: ``finalise`` (pandas, sklearn, matplotlib) and the TensorBoard writer opened by
#: ``open_observers`` (tensorboard, boto3). On 2026-12-03 they were ~1,300 of the ~7,400
#: modules loaded by config load, health checks and ``import spectramr.pipelines``.
DEFERRED_FROM_TRAIN_LAUNCH = (*DEFERRED_FROM_STARTUP, "matplotlib", "tensorboard", "boto3")


def _run_in_clean_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter that can import the package."""
    env = os.environ.copy()
    # Let the child import the exact same package the parent resolved,
    # whether installed (CI) or run from a source checkout.
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env.setdefault("SPECTRAMR_SUPPRESS_CLINICAL_WARNING", "1")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
    )


def test_build_parser_is_torch_free() -> None:
    result = _run_in_clean_subprocess(
        """
        import sys
        import spectramr.cli.app as app

        app.build_parser()

        heavy = set(HEAVY) & set(sys.modules)
        assert not heavy, f'heavy imports leaked into --help path: {sorted(heavy)}'
        print('OK')
        """.replace("HEAVY", repr(HEAVY_MODULES))
    )
    assert result.returncode == 0, (
        f"build_parser() pulled heavy imports.\n"
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )


def test_importing_one_schema_module_does_not_build_the_others() -> None:
    """``config.schemas`` re-exports lazily: one enum import must not build every schema."""
    result = _run_in_clean_subprocess(
        """
        import sys
        from spectramr.config.schemas.enums import GroupAxis

        loaded = sorted(m for m in sys.modules if m.startswith('spectramr.config.schemas.'))
        # _exports is the lazy re-export's name table; it imports no schema.
        table = 'spectramr.config.schemas._exports'
        assert loaded == [table, 'spectramr.config.schemas.enums'], loaded
        from spectramr.config.schemas import StrictSchema  # the lazy re-export still resolves
        assert StrictSchema.__name__ == 'StrictSchema'
        print('OK')
        """
    )
    assert result.returncode == 0, (
        f"importing one schema module builds the whole package again.\n"
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )


def test_importing_models_does_not_eagerly_load_sota_registry() -> None:
    result = _run_in_clean_subprocess(
        """
        import sys
        import spectramr.models

        assert 'spectramr.models.sota_registry' not in sys.modules, (
            'spectramr.models eagerly imported the SOTA catalogue'
        )
        # The lazy PEP-562 hook must still resolve the submodule on demand.
        assert hasattr(spectramr.models, '__getattr__')
        print('OK')
        """
    )
    assert result.returncode == 0, (
        f"import spectramr.models is no longer lean.\n"
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )


def test_cli_help_exits_zero_and_lists_subcommands() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env.setdefault("SPECTRAMR_SUPPRESS_CLINICAL_WARNING", "1")
    result = subprocess.run(
        [sys.executable, "-m", "spectramr.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    # The extra-CLI subcommands must still be attached on the torch-free path.
    for sub in ("train", "audit", "audit-ksd", "design-mrf-sequence"):
        assert sub in result.stdout, f"{sub!r} missing from --help output"


def test_importing_core_does_not_eagerly_load_the_metric_registry() -> None:
    """``spectramr.core`` must not drag the metric-discovery walk in (#1130).

    ``core/metrics/__init__.py`` walks its package and imports torch; the
    parser path only ever wanted ``core.env``. Because importing any submodule
    runs its parent ``__init__`` first, an eager ``from . import metrics`` here
    was charged to every ``spectramr --help``.
    """
    result = _run_in_clean_subprocess(
        """
        import sys
        import spectramr.core

        assert 'spectramr.core.metrics' not in sys.modules, (
            'spectramr.core eagerly imported the metric registry'
        )
        heavy = set(HEAVY) & set(sys.modules)
        assert not heavy, f'import spectramr.core pulled heavy imports: {sorted(heavy)}'
        # The lazy PEP-562 hook must still resolve both exported submodules.
        assert hasattr(spectramr.core, '__getattr__')
        print('OK')
        """.replace("HEAVY", repr(HEAVY_MODULES))
    )
    assert result.returncode == 0, (
        f"import spectramr.core is no longer lean.\nstdout={result.stdout}\nstderr={result.stderr}"
    )


def test_core_lazy_exports_still_resolve_on_demand() -> None:
    """Laziness must move *who* triggers the walk, never whether it happens.

    Pins the "nothing is lost" half of the change: touching ``core.metrics``
    resolves a real module and the registry still fills, and the submodules
    that are *not* exported keep working through ``from spectramr.core import X``
    (the import system falls back to a submodule import when ``__getattr__``
    raises). Six modules use that form.
    """
    result = _run_in_clean_subprocess(
        """
        import types

        import spectramr.core

        # 1. Attribute access resolves the exported submodules.
        assert isinstance(spectramr.core.env, types.ModuleType)
        assert isinstance(spectramr.core.metrics, types.ModuleType)

        # 2. Touching metrics still runs walk-discovery: the registry fills.
        from spectramr.core.metrics.registry import MetricsRegistry

        assert len(MetricsRegistry._metrics) > 100, (
            f'metric discovery did not run: {len(MetricsRegistry._metrics)} metrics'
        )

        # 3. Non-exported submodules keep resolving through `from ... import`.
        from spectramr.core import compute_device, execution_ledger, resources

        assert isinstance(execution_ledger, types.ModuleType)
        assert isinstance(compute_device, types.ModuleType)
        assert isinstance(resources, types.ModuleType)

        # 4. A genuinely unknown name still raises, never silently resolves.
        #    The message must name the attribute: accepting any AttributeError
        #    cannot tell a correct refusal from an unrelated blow-up inside the
        #    hook, and a planted silent-fallback slipped through on exactly that.
        try:
            spectramr.core.not_a_real_module
        except AttributeError as exc:
            assert 'not_a_real_module' in str(exc), (
                f'AttributeError did not name the attribute: {exc}'
            )
        else:
            raise AssertionError('unknown attribute did not raise AttributeError')
        print('OK')
        """
    )
    assert result.returncode == 0, (
        f"lazy spectramr.core lost a resolution path.\nstdout={result.stdout}\nstderr={result.stderr}"
    )


def test_config_load_and_health_checks_do_not_import_feature_packages() -> None:
    """Loading an arm and running its startup health checks stays off the feature packages.

    ``from_yaml`` populates the model registry (which walks the losses, metrics,
    optimizers and strategies as well) and ``validate_config_health`` is the gate
    ``train`` and ``audit`` both run before any work. A package listed in
    ``DEFERRED_FROM_STARTUP`` must be imported only by the feature that uses it.
    """
    from pathlib import Path

    arm = Path(__file__).resolve().parents[3] / "experiments" / "active" / "dummy_basic.yaml"
    result = _run_in_clean_subprocess(
        """
        import sys, warnings
        warnings.simplefilter('ignore')
        from spectramr.config.settings import TrainingSettings
        from spectramr.infrastructure.validation.config_health.checker import (
            validate_config_health,
        )
        import spectramr.models.losses
        import spectramr.infrastructure.training.optimizers

        config = TrainingSettings.from_yaml(ARM)
        validate_config_health(config, log_summary=False)
        loaded = sorted(set(DEFERRED) & set(sys.modules))
        assert not loaded, f'startup imported feature packages: {loaded}'
        print('OK')
        """.replace("DEFERRED", repr(DEFERRED_FROM_STARTUP)).replace("ARM", repr(str(arm)))
    )
    assert result.returncode == 0, (
        f"a deferred package came back on the startup path.\n"
        f"stdout={result.stdout}\nstderr={result.stderr[-4000:]}"
    )


def test_train_launch_does_not_import_reporting_or_tensorboard() -> None:
    """Importing the training pipeline stays off the end-of-run packages.

    ``pipelines/training/pipeline/finalise`` imports ``reporting.run_hook``, and an
    eager ``reporting/__init__`` used to load the whole figure stack with it.
    """
    from pathlib import Path

    arm = Path(__file__).resolve().parents[3] / "experiments" / "active" / "dummy_basic.yaml"
    result = _run_in_clean_subprocess(
        """
        import sys, warnings
        warnings.simplefilter('ignore')
        from spectramr.config.settings import TrainingSettings
        from spectramr.infrastructure.validation.config_health.checker import (
            validate_config_health,
        )

        config = TrainingSettings.from_yaml(ARM)
        validate_config_health(config, log_summary=False)
        from spectramr.pipelines import run_training_pipeline
        loaded = sorted(set(DEFERRED) & set(sys.modules))
        assert not loaded, f'train launch imported end-of-run packages: {loaded}'
        print('OK')
        """.replace("DEFERRED", repr(DEFERRED_FROM_TRAIN_LAUNCH)).replace("ARM", repr(str(arm)))
    )
    assert result.returncode == 0, (
        f"an end-of-run package came back on the train launch path.\n"
        f"stdout={result.stdout}\nstderr={result.stderr[-4000:]}"
    )


def test_reporting_lazy_exports_resolve_and_fill_the_registries() -> None:
    """The lazy ``reporting`` package still serves every export and fills both registries."""
    result = _run_in_clean_subprocess(
        """
        import spectramr.infrastructure.reporting as reporting

        assert 'pandas' not in __import__('sys').modules
        for name in reporting.__all__:
            getattr(reporting, name)
        from spectramr.infrastructure.reporting import generate_report
        from spectramr.infrastructure.reporting.plotters import PLOTTERS
        from spectramr.infrastructure.reporting.tables import TABLES

        assert generate_report.__module__.endswith('reporting.pipeline')
        assert PLOTTERS and TABLES, (len(PLOTTERS), len(TABLES))
        try:
            reporting.not_a_real_export
        except AttributeError as exc:
            assert 'not_a_real_export' in str(exc), exc
        else:
            raise AssertionError('unknown attribute did not raise AttributeError')
        print('OK')
        """
    )
    assert result.returncode == 0, (
        f"lazy reporting lost an export.\nstdout={result.stdout}\nstderr={result.stderr[-4000:]}"
    )
