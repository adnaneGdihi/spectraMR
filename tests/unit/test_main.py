"""The CLI flags every launcher forwards to ``run_training_pipeline``.

``main.train_command``, ``main.experiment_command`` and the distributed
launcher (``pipelines.distributed.run_distributed_training``, the one the
sharded n2n arms use) each call ``run_training_pipeline`` once; a flag a parser
accepts but a call does not forward is advertised and inert on that launcher
(non-negotiable 8). The calls are pinned by reading the source, because driving
any of them builds a container and an accelerator, which a unit test must not.
"""

from __future__ import annotations

import ast
import inspect

import pytest

import spectramr.main as main_mod
import spectramr.pipelines.distributed as distributed_mod
from tests.unit.test_accelerator import restore_cudnn_flags  # noqa: F401  (fixture)


def _pipeline_calls(module) -> list[ast.Call]:
    tree = ast.parse(inspect.getsource(module))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_training_pipeline"
    ]


def test_every_pipeline_call_forwards_validate_only_and_resume() -> None:
    main_calls = _pipeline_calls(main_mod)
    assert len(main_calls) >= 2, "train_command and experiment_command each call the pipeline"
    distributed_calls = _pipeline_calls(distributed_mod)
    assert len(distributed_calls) == 1, "one launcher call per torchrun worker"
    for call in [*main_calls, *distributed_calls]:
        keywords = {kw.arg for kw in call.keywords}
        assert {"resume_path", "validate_only"} <= keywords, sorted(keywords)
        forwarded = next(kw.value for kw in call.keywords if kw.arg == "validate_only")
        assert "validate_only" in ast.unparse(forwarded)


def _live_train_exit_code(monkeypatch, result) -> int | None:
    """Drive ``__common_train_setup`` with the pipeline stubbed to return ``result``."""
    import argparse

    from spectramr.config.settings import TrainingSettings
    from spectramr.core.execution_ledger import ExecutionLedger

    settings = TrainingSettings(model={}, data={}, optimization={}, logging={})
    monkeypatch.setattr(
        main_mod.TrainingSettings, "from_yaml", classmethod(lambda _cls, _p: settings)
    )
    monkeypatch.setattr(ExecutionLedger, "begin_run", classmethod(lambda _cls, **_k: None))
    monkeypatch.setattr(main_mod, "initialize_accelerator", lambda *a, **k: "cpu")
    monkeypatch.setattr("spectramr.pipelines.run_training_pipeline", lambda *a, **k: result)
    args = argparse.Namespace(
        config="unused.yaml", seed=None, device=None, override=None, dry_run=False, resume=None
    )
    try:
        getattr(main_mod, "__common_train_setup")(args)
    except SystemExit as exc:
        return exc.code
    return None


def test_a_result_without_a_success_flag_exits_nonzero(monkeypatch) -> None:
    """#181: the CLI defaulted an absent flag to True and exited 0."""
    assert _live_train_exit_code(monkeypatch, {"iterations_completed": 3}) == 1


def test_an_explicit_success_exits_zero(monkeypatch) -> None:
    assert _live_train_exit_code(monkeypatch, {"success": True}) is None


def test_a_reported_failure_exits_nonzero(monkeypatch) -> None:
    assert _live_train_exit_code(monkeypatch, {"success": False, "error": "x"}) == 1


# ── cuDNN / determinism overrides reach the accelerator ───────────────

def _train_backend_state(monkeypatch, overrides, *, sanity=False, training=None) -> dict:
    """Drive ``__common_train_setup`` with the real accelerator; snapshot the flags at the pipeline."""
    import argparse

    import torch

    import spectramr.accelerator as accelerator_mod
    from spectramr.config.settings import TrainingSettings
    from spectramr.core.execution_ledger import ExecutionLedger
    from spectramr.infrastructure.logging.provenance import torch_runtime

    settings = TrainingSettings(
        model={}, data={}, optimization={}, logging={},
        training={"training_mode": "reconstruction", **(training or {})},
    )
    monkeypatch.setattr(
        main_mod.TrainingSettings, "from_yaml", classmethod(lambda _cls, _p: settings)
    )
    monkeypatch.setattr(ExecutionLedger, "begin_run", classmethod(lambda _cls, **_k: None))
    seen: dict = {}

    def _spy(*args, **kwargs):
        seen["init"], seen["args"] = kwargs, args
        return accelerator_mod.initialize_accelerator(*args, **kwargs)

    def _pipeline(*_a, **_k):
        seen["enabled"] = torch.backends.cudnn.enabled
        seen["benchmark"] = torch.backends.cudnn.benchmark
        seen["algos"] = torch.are_deterministic_algorithms_enabled()
        seen["provenance"] = torch_runtime()["cudnn_enabled"]
        return {"success": True}

    monkeypatch.setattr(main_mod, "initialize_accelerator", _spy)
    monkeypatch.setattr("spectramr.pipelines.run_training_pipeline", _pipeline)
    # A state the old pre-override call would have to change for the assertions to pass.
    torch.backends.cudnn.enabled = True
    torch.use_deterministic_algorithms(False)
    args = argparse.Namespace(
        config="unused.yaml", seed=None, device="cpu", override=list(overrides),
        dry_run=False, resume=None,
    )
    getattr(main_mod, "__common_train_setup")(args, is_sanity_check=sanity)
    return seen


@pytest.mark.usefixtures("restore_cudnn_flags")
class TestTrainOverridesReachTheAccelerator:
    @pytest.mark.parametrize("sanity", [False, True])
    def test_cudnn_override_disables_cudnn_and_autotuner(self, monkeypatch, sanity) -> None:
        # off cannot be spelled on the command line (a bare off parses as a boolean), so YAML carries it.
        seen = _train_backend_state(
            monkeypatch,
            ["training.enable_cudnn=false"],
            sanity=sanity,
            training={"deterministic": "off"},
        )
        assert seen["init"]["enable_cudnn"] is False
        # deterministic=off would turn the autotuner on; only cuDNN being off keeps it off.
        assert (seen["enabled"], seen["benchmark"], seen["provenance"]) == (False, False, False)

    def test_deterministic_override_reaches_the_accelerator(self, monkeypatch) -> None:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # strict requires it
        seen = _train_backend_state(monkeypatch, ["training.deterministic=strict"])
        assert seen["args"][1].determinism == "strict"
        assert seen["algos"] is True
        assert (seen["enabled"], seen["benchmark"]) == (True, False)

    def test_yaml_key_without_override_disables_cudnn(self, monkeypatch) -> None:
        seen = _train_backend_state(monkeypatch, [], training={"enable_cudnn": False})
        assert seen["init"]["enable_cudnn"] is False
        assert (seen["enabled"], seen["provenance"]) == (False, False)

    def test_accelerator_is_seeded_with_the_plans_master(self, monkeypatch) -> None:
        seen = _train_backend_state(monkeypatch, ["run.seed=11"])
        assert seen["args"][1].master == 11

    def test_default_keeps_cudnn_on(self, monkeypatch) -> None:
        seen = _train_backend_state(monkeypatch, [])
        assert seen["init"]["enable_cudnn"] is True
        assert seen["args"][1].determinism == "off"
        assert (seen["enabled"], seen["provenance"]) == (True, True)

    def test_yaml_key_without_override_reaches_the_accelerator(self, monkeypatch) -> None:
        seen = _train_backend_state(monkeypatch, [], training={"deterministic": "warn"})
        assert seen["args"][1].determinism == "warn"
        assert seen["algos"] is True


def test_infer_dataset_command_is_gone() -> None:
    # The deprecated `infer-dataset` alias was deleted; `infer` is the one inference verb.
    from spectramr.core.compute_device import HEAVY_PIPELINES

    assert not hasattr(main_mod, "infer_dataset_command")
    assert "infer_dataset" not in HEAVY_PIPELINES


def test_sanity_overrides_name_only_live_config_paths() -> None:
    """Every sanity override resolves; a retired spelling would raise before training starts."""
    src = inspect.getsource(main_mod)
    assert '"data.loader.batch_size=1"' in src
    assert '"data.batch_size=1"' not in src
