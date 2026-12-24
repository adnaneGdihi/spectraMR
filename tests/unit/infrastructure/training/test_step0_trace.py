"""``Step0Recorder``: what the first training iteration built and computed, metadata only.

Driven the way ``_execute_training_loop`` drives it (observe scope around the step,
finish after the reported keys, record the first validation), on tiny CPU stubs. The
observed-fire test runs a real ``StepExecutor`` and a real ``_stack_components``
under the loop's own gating expression; the loop's call sites are pinned by AST in
``tests/unit/pipelines/test_training_loop.py``.
"""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from spectramr.core.step0_probe import active_loss_sinks
from spectramr.infrastructure.training.step0_trace import TRACE_FILENAME, Step0Recorder
from spectramr.infrastructure.training.step_executor import StepExecutor
from spectramr.models.losses.computers.base import BaseLossComputer
from spectramr.models.losses.weights import LEGACY_WARMUP_LOSSES, LossWeightSpec, LossWeightTable


class _Computer(BaseLossComputer):
    """Real stack; weights from a fixed table, so zero causes resolve through the SSOT."""

    def __init__(self, table: LossWeightTable | None = None) -> None:
        super().__init__(config=None)
        self._loss_weight_table = table or LossWeightTable(
            {
                "live": LossWeightSpec("live", 1.0, True, "t", False),
                "zero": LossWeightSpec("zero", 0.0, True, "t", False),
                "detached": LossWeightSpec("detached", 1.0, True, "t", False),
            },
            warmup_iterations=0,
            warmup_losses=frozenset(),
        )

    def _initialize_losses(self) -> None:
        pass

    def compute(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        raise NotImplementedError


class _StubStrategy:
    step_executor = StepExecutor(
        MagicMock(), MagicMock(owns_gradient_accumulation=False), gradient_accumulation_steps=2
    )

    @classmethod
    def resolve_paradigm(cls, config: object) -> str:
        return "reconstruction"


class _Wrapper(nn.Module):
    """Stands in for DDP: the real module under ``.module``."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


def _pipeline(generator=None, **extra) -> SimpleNamespace:
    opt = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.1)
    models = {"generator": generator} if generator is not None else {}
    return SimpleNamespace(
        models={**models, **extra},
        optimizers={"opt_g": opt},
        schedulers={"sched_g": torch.optim.lr_scheduler.StepLR(opt, 1)},
    )


_CONFIG = SimpleNamespace(model=SimpleNamespace(model_type="__no_such_model__", spatial_dims=2))


def _scope(rec, pipeline, *, iteration=1):
    return rec.observe_train_step(
        strategy=_StubStrategy(),
        pipeline=pipeline,
        config=_CONFIG,
        iteration=iteration,
        start_iteration=0,
    )


def _run_step(rec, pipeline, components, *, reported=(), computer=None, iteration=1):
    computer = computer or _Computer()
    with _scope(rec, pipeline, iteration=iteration):
        gen = pipeline.models.get("generator")
        x = torch.randn(2, 3, 4, 4)
        out = gen(x) if gen is not None else x.requires_grad_()
        if gen is not None:
            gen(x)  # a second forward must not be recorded again
        computer._stack_components(components(out), iteration=iteration)
    rec.finish_train_step({k: torch.zeros(()) for k in ("g_total_loss", *reported)})
    return rec.trace["train"]


def _terms(out):
    return {"live": out.mean(), "zero": out.sum(), "detached": out.mean().detach()}


def test_classes_are_recorded_through_the_wrapper(tmp_path):
    train = _run_step(
        Step0Recorder(tmp_path, write=True), _pipeline(_Wrapper(nn.Conv2d(3, 3, 1))), _terms
    )
    assert train["strategy"].endswith("_StubStrategy")
    assert train["models"]["generator"]["class"] == "torch.nn.modules.conv.Conv2d"
    assert train["models"]["generator"]["wrapper"].endswith("_Wrapper")
    assert train["optimizers"] == {"opt_g": "torch.optim.sgd.SGD"}
    assert train["schedulers"]["sched_g"].endswith("StepLR")
    assert train["declared"]["paradigm"] == "reconstruction"
    assert train["declared"]["spatial_rank"] == 2


def test_the_output_hook_fires_once_records_grad_mode_and_is_removed(tmp_path):
    gen = _Wrapper(nn.Conv2d(3, 3, 1))
    out = _run_step(Step0Recorder(tmp_path, write=True), _pipeline(gen), _terms)["generator_output"]
    assert out["status"] == "observed" and out["grad_enabled"] is True
    assert out["tensors"] == [
        {"path": "output", "dtype": "torch.float32", "is_complex": False, "shape": [2, 3, 4, 4]}
    ]
    assert out["observed_domain"] == "real" and out["spatial_rank"] == 2
    assert not gen._forward_hooks


def test_a_generator_that_never_runs_is_not_observed_and_unhooked(tmp_path):
    gen = nn.Conv2d(3, 3, 1)
    rec = Step0Recorder(tmp_path, write=True)
    with _scope(rec, _pipeline(gen)):
        pass
    rec.finish_train_step({})
    assert rec.trace["train"]["generator_output"] == {"status": "not_observed"}
    assert not gen._forward_hooks


def test_zero_weight_and_detached_terms_fail(tmp_path):
    terms = _run_step(Step0Recorder(tmp_path, write=True), _pipeline(nn.Conv2d(3, 3, 1)), _terms)[
        "loss_terms"
    ]
    assert terms["live"]["status"] == "pass" and terms["live"]["reaches"] == ["generator"]
    assert terms["zero"]["status"] == "fail" and terms["zero"]["zero_causes"] == ["declared_zero"]
    assert terms["detached"]["status"] == "fail"


def test_a_warmup_gated_term_is_unverified_not_fail(tmp_path):
    table = LossWeightTable(
        {n: LossWeightSpec(n, 1.0, True, "t", n in LEGACY_WARMUP_LOSSES) for n in ("l1", "ssim")},
        warmup_iterations=1000,
        warmup_losses=LEGACY_WARMUP_LOSSES,
    )
    terms = _run_step(
        Step0Recorder(tmp_path, write=True),
        _pipeline(nn.Conv2d(3, 3, 1)),
        lambda out: {"l1": out.abs().mean(), "ssim": out.mean()},
        computer=_Computer(table),
    )["loss_terms"]
    assert terms["l1"]["status"] == "unverified" and terms["l1"]["zero_causes"] == ["warmup"]
    assert terms["ssim"]["status"] == "pass"


def test_a_term_that_detaches_the_generator_does_not_pass(tmp_path):
    disc = nn.Conv2d(3, 1, 1)
    terms = _run_step(
        Step0Recorder(tmp_path, write=True),
        _pipeline(nn.Conv2d(3, 3, 1), discriminator=disc),
        lambda out: {"adversarial": disc(out.detach()).mean()},
    )["loss_terms"]
    assert terms["adversarial"]["status"] == "unverified"
    assert terms["adversarial"]["reaches"] == ["discriminator"]


def test_without_an_identifiable_generator_nothing_passes(tmp_path):
    train = _run_step(Step0Recorder(tmp_path, write=True), _pipeline(None), _terms)
    assert train["generator_output"] == {"status": "no_generator_hook"}
    assert train["loss_terms"]["live"]["status"] == "unverified"


def test_unprobed_reported_keys_are_unverified_and_totals_dropped(tmp_path):
    reported = ("g_adversarial", "psnr", "g_nonfinite_substitutions")
    terms = _run_step(
        Step0Recorder(tmp_path, write=True),
        _pipeline(nn.Conv2d(3, 3, 1)),
        _terms,
        reported=reported,
    )["loss_terms"]
    assert terms["g_adversarial"]["status"] == "unverified"
    assert terms["psnr"]["status"] == "unverified"
    assert "g_total_loss" not in terms and "g_nonfinite_substitutions" not in terms


def test_a_no_grad_restack_does_not_fail_a_connected_term(tmp_path):
    def stack_twice(out):
        with torch.no_grad():
            _Computer()._stack_components({"live": out.mean(), "detached": out.sum()})
        return {"live": out.mean()}

    terms = _run_step(
        Step0Recorder(tmp_path, write=True), _pipeline(nn.Conv2d(3, 3, 1)), stack_twice
    )["loss_terms"]
    assert terms["live"]["status"] == "pass" and terms["live"]["calls"] == 2
    assert terms["detached"]["status"] == "unverified"


def test_the_accumulation_boundary_is_recorded(tmp_path):
    # Iterations are 1-based: the second micro-batch of a 2-step window is the boundary.
    train = _run_step(
        Step0Recorder(tmp_path, write=True), _pipeline(nn.Conv2d(3, 3, 1)), _terms, iteration=2
    )
    assert train["gradient_accumulation_steps"] == 2
    assert train["optimizer_step_boundary"] is True


class _Jagged(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin(x)
        return torch.nested.nested_tensor([y[0, :2], y[0]], layout=torch.jagged)


def test_a_recorder_failure_never_stops_the_step(tmp_path, caplog):
    gen = _Jagged()
    rec = Step0Recorder(tmp_path, write=True)
    with caplog.at_level(logging.ERROR), _scope(rec, _pipeline(gen)):
        out = gen(torch.randn(2, 4))
    rec.finish_train_step({})
    assert out.is_nested  # the forward completed and returned to the step
    assert rec.trace["status"] == "recorder_error"
    assert rec.trace["train"]["generator_output"]["status"] == "recorder_error"
    assert not gen._forward_hooks
    assert sum("recorder failed" in r.getMessage() for r in caplog.records) == 1


def test_a_generator_without_hooks_is_tolerated(tmp_path):
    rec = Step0Recorder(tmp_path, write=True)
    with _scope(rec, _pipeline(SimpleNamespace(parameters=lambda: iter(())))):
        pass
    rec.finish_train_step({})
    assert rec.trace["train"]["generator_output"] == {"status": "no_generator_hook"}


def test_the_probe_is_disarmed_after_the_step(tmp_path):
    _run_step(Step0Recorder(tmp_path, write=True), _pipeline(nn.Conv2d(3, 3, 1)), _terms)
    assert active_loss_sinks() == ()


def test_a_failed_step_records_nothing_and_the_next_one_is_observed(tmp_path):
    rec = Step0Recorder(tmp_path, write=True)
    gen = nn.Conv2d(3, 3, 1)
    with pytest.raises(RuntimeError), _scope(rec, _pipeline(gen)):
        raise RuntimeError("oom")
    assert not rec.train_done and not gen._forward_hooks
    _run_step(rec, _pipeline(gen), _terms)
    assert rec.train_done


def test_validation_keys_are_recorded_without_touching_the_metrics(tmp_path):
    rec = Step0Recorder(tmp_path, write=True)
    _run_step(rec, _pipeline(nn.Conv2d(3, 3, 1)), _terms)
    on_disk = json.loads((tmp_path / TRACE_FILENAME).read_text())
    assert on_disk["validation"] == {"status": "not_run"}
    metrics = {"val_psnr": 1.0, "val_ssim": 0.5}
    rec.record_validation(metrics, iteration=5)
    assert metrics == {"val_psnr": 1.0, "val_ssim": 0.5}
    on_disk = json.loads((tmp_path / TRACE_FILENAME).read_text())
    assert on_disk["validation"] == {
        "status": "observed",
        "iteration": 5,
        "metric_keys": ["val_psnr", "val_ssim"],
        "batch_layout": {"status": "not_built"},
    }
    rec.record_validation({"other": 1.0}, iteration=10)
    assert rec.trace["validation"]["iteration"] == 5


def test_a_resume_does_not_overwrite_the_original_trace(tmp_path):
    (tmp_path / TRACE_FILENAME).write_text("original")
    _run_step(
        Step0Recorder(tmp_path, write=True, start_iteration=500),
        _pipeline(nn.Conv2d(3, 3, 1)),
        _terms,
    )
    assert (tmp_path / TRACE_FILENAME).read_text() == "original"
    assert (tmp_path / "step0_trace.resume_500.json").exists()


def test_only_rank_zero_writes(tmp_path):
    rec = Step0Recorder(tmp_path, write=False)
    _run_step(rec, _pipeline(nn.Conv2d(3, 3, 1)), _terms)
    assert rec.train_done and not (tmp_path / TRACE_FILENAME).exists()


def test_a_write_failure_is_logged_not_raised(tmp_path, caplog):
    rec = Step0Recorder(tmp_path / "missing_dir", write=True)
    with caplog.at_level(logging.ERROR):
        _run_step(rec, _pipeline(nn.Conv2d(3, 3, 1)), _terms)
    assert rec.train_done
    assert any("failed to write" in r.getMessage() for r in caplog.records)


def test_a_missing_run_dir_is_logged_once(caplog):
    rec = Step0Recorder(None, write=True)
    with caplog.at_level(logging.ERROR):
        _run_step(rec, _pipeline(nn.Conv2d(3, 3, 1)), _terms)
        rec.record_validation({"val_psnr": 1.0}, iteration=2)
    assert sum("no run directory" in r.getMessage() for r in caplog.records) == 1


def test_observed_fire_through_a_real_step_executor(tmp_path):
    """The loop's gate and scope around a real ``execute_step`` write a non-empty trace."""
    gen = nn.Conv2d(3, 3, 1)
    pipeline = _pipeline(gen)
    strategy = _StubStrategy()
    executor = StepExecutor(
        MagicMock(), MagicMock(owns_gradient_accumulation=False), gradient_accumulation_steps=1
    )
    computer = _Computer()
    step0 = Step0Recorder(tmp_path, write=True, start_iteration=0)
    x = torch.randn(2, 3, 4, 4)
    for iteration in (1, 2):
        # Same expression as ``_execute_training_loop`` binds to ``_step0_scope``.
        scope = (
            nullcontext()
            if step0.train_done
            else step0.observe_train_step(
                strategy=strategy,
                pipeline=pipeline,
                config=_CONFIG,
                iteration=iteration,
                start_iteration=0,
            )
        )
        with scope:
            result = executor.execute_step(
                {
                    "name": "generator",
                    "model": gen,
                    "optimizer": pipeline.optimizers["opt_g"],
                    "closure": lambda: computer._stack_components({"live": gen(x).mean()}),
                },
                epoch=0,
                global_step=iteration,
            )
        if not step0.train_done:
            step0.finish_train_step(result)
        assert iteration == 1 or isinstance(scope, nullcontext)
    trace = json.loads((tmp_path / TRACE_FILENAME).read_text())
    assert trace["train"]["iteration"] == 1
    assert trace["train"]["loss_terms"]["live"]["status"] == "pass"
    assert trace["train"]["generator_output"]["status"] == "observed"


def test_batch_layout_is_written_for_both_phases_and_defaults_to_not_built(tmp_path):
    rec = Step0Recorder(tmp_path, write=True)
    gen = nn.Conv2d(3, 3, 1)
    with _scope(rec, _pipeline(gen)):
        gen(torch.randn(1, 3, 4, 4))
    layout = {"route": "nifti", "status": "ok", "mismatch_count": 0}
    rec.finish_train_step({}, batch_layout=layout)
    rec.record_validation({"val_loss": 1.0}, iteration=1)
    written = json.loads((tmp_path / TRACE_FILENAME).read_text())
    assert written["train"]["batch_layout"] == layout
    assert written["validation"]["batch_layout"] == {"status": "not_built"}
    assert written["schema_version"] == 2


def test_an_old_trace_without_batch_layout_still_passes_the_verify_run_refusal(tmp_path):
    from spectramr.application.verify_run import _trace_refusal

    rec = Step0Recorder(tmp_path, write=True)
    with _scope(rec, _pipeline(nn.Conv2d(3, 3, 1))):
        pass
    rec.finish_train_step({})
    old = json.loads((tmp_path / TRACE_FILENAME).read_text())
    del old["train"]["batch_layout"]
    assert _trace_refusal(old) is None
