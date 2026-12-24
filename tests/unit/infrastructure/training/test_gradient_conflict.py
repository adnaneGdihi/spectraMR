"""Loss-term gradient conflict: planted geometries, parity with an unarmed step, refusals."""

from __future__ import annotations

import contextlib
import copy
import csv
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.base import ParallelismConfigSchema
from spectramr.config.schemas.optimization import CompileConfigSchema, PrecisionConfigSchema
from spectramr.core.step0_probe import LossTermSink, armed, report_weighted_terms
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.gradient_conflict import (
    GradientConflict,
    declares_loss_terms,
)
from spectramr.infrastructure.training.step_executor import StepExecutor
from spectramr.models.losses.computers.base import BaseLossComputer


def _rows(rec: GradientConflict) -> list[dict[str, str]]:
    with rec.path.open() as fh:
        return list(csv.DictReader(fh))


def _measure(tmp_path: Path, model: torch.nn.Module, terms: dict, **kw) -> list[dict[str, str]]:
    rec = GradientConflict(tmp_path, 1, **kw)
    with rec.step(0):
        report_weighted_terms(terms)
        total = sum(w * v for v, w in terms.values())
        rec.after_closure(name="generator", model=model, loss=total, scaler=None, global_step=0)
    return _rows(rec)


@pytest.fixture
def lin() -> torch.nn.Linear:
    torch.manual_seed(0)
    return torch.nn.Linear(4, 3)


def test_opposed_terms_give_cos_minus_one(tmp_path, lin) -> None:
    l1 = lin(torch.randn(5, 4)).sum()
    [row] = _measure(tmp_path, lin, {"a": (l1, 1.0), "b": (l1, -1.0)})
    assert float(row["cos"]) == pytest.approx(-1.0, abs=1e-6)


def test_scaled_term_gives_cos_one_and_the_norm_ratio(tmp_path, lin) -> None:
    l1 = lin(torch.randn(5, 4)).pow(2).mean()
    [row] = _measure(tmp_path, lin, {"l1": (l1, 1.0), "l2": (l1, 2.0)})
    assert float(row["cos"]) == pytest.approx(1.0, abs=1e-6)
    assert float(row["norm_j"]) / float(row["norm_i"]) == pytest.approx(2.0, rel=1e-6)
    assert float(row["ratio"]) == pytest.approx(0.5, rel=1e-6)  # norm_i / norm_j
    assert int(row["n_params"]) == 15 and row["world_size"] == "1"


def test_terms_on_disjoint_parameters_are_orthogonal(tmp_path) -> None:
    model = torch.nn.ModuleDict({"a": torch.nn.Linear(4, 2), "b": torch.nn.Linear(4, 2)})
    x = torch.randn(3, 4)
    terms = {"ta": (model["a"](x).sum(), 1.0), "tb": (model["b"](x).pow(2).sum(), 1.0)}
    [row] = _measure(tmp_path, model, terms)
    assert float(row["cos"]) == pytest.approx(0.0, abs=1e-7)


def test_module_scope_counts_only_that_submodule(tmp_path) -> None:
    model = torch.nn.ModuleDict({"a": torch.nn.Linear(4, 2), "b": torch.nn.Linear(4, 2)})
    x = torch.randn(3, 4)
    out = model["a"](x).sum() + model["b"](x).sum()
    [row] = _measure(
        tmp_path, model, {"p": (out, 1.0), "q": (out, 3.0)}, scope="module", module="a"
    )
    assert int(row["n_params"]) == 10 and row["scope"] == "a"


def test_a_zero_weight_term_writes_no_pair_and_does_not_raise(tmp_path, lin) -> None:
    rec = GradientConflict(tmp_path, 1)
    l1 = lin(torch.randn(2, 4)).sum()
    with rec.step(0):
        report_weighted_terms({"a": (l1, 1.0), "warm": (l1, 0.0)})
        rec.after_closure(name="g", model=lin, loss=l1 * 1.0, scaler=None, global_step=0)
    assert not rec.path.exists()


def test_unsampled_iterations_are_not_armed(tmp_path) -> None:
    rec = GradientConflict(tmp_path, 10)
    sink = LossTermSink()
    with armed(sink), rec.step(3):
        report_weighted_terms({"a": (torch.ones(()), 1.0)})
    assert len(sink.observations) == 1 and rec._reported == 0


# ---- refusals --------------------------------------------------------------------------


def test_a_sampled_step_with_no_reported_term_raises(tmp_path) -> None:
    with (
        pytest.raises(RuntimeError, match="no loss term was reported"),
        GradientConflict(tmp_path, 1).step(0),
    ):
        pass


def test_more_terms_than_max_terms_raise(tmp_path, lin) -> None:
    l1 = lin(torch.randn(2, 4)).sum()
    with pytest.raises(ValueError, match="above max_terms=2"):
        _measure(tmp_path, lin, dict.fromkeys("abc", (l1, 1.0)), max_terms=2)


def test_a_term_added_outside_the_report_raises(tmp_path, lin) -> None:
    rec = GradientConflict(tmp_path, 1)
    l1 = lin(torch.randn(2, 4)).sum()
    with pytest.raises(RuntimeError, match="adds a term outside"), rec.step(0):
        report_weighted_terms({"a": (l1, 1.0), "b": (l1, 2.0)})
        hidden = 3.0 * l1 + lin.weight.pow(2).sum()
        rec.after_closure(name="g", model=lin, loss=hidden + 1.0, scaler=None, global_step=0)


def test_an_unknown_module_raises(tmp_path, lin) -> None:
    rec = GradientConflict(tmp_path, 1, scope="module", module="nope")
    with pytest.raises(ValueError, match="not a submodule"):
        rec._scoped(lin)


def _settings(**parallel: object) -> SimpleNamespace:
    return SimpleNamespace(
        parallel=ParallelismConfigSchema.model_validate(parallel),
        optimization=SimpleNamespace(precision=PrecisionConfigSchema(), compile=CompileConfigSchema()),
    )


_DDP = _settings(strategy="ddp")


def test_a_refused_parallel_config_raises_with_its_reason(tmp_path) -> None:
    with pytest.raises(RuntimeError, match=r"parallel\.static_graph=true"):
        GradientConflict(tmp_path, 1, config=_settings(strategy="ddp", static_graph=True))
    with pytest.raises(RuntimeError, match=r"parallel\.sync_batch_norm=true"):
        GradientConflict(tmp_path, 1, config=_settings(strategy="ddp", sync_batch_norm=True))


def test_an_admitted_parallel_config_builds(tmp_path) -> None:
    rec = GradientConflict(tmp_path, 1, config=_DDP)
    assert rec.writes and rec.world_size == 1 and rec.strategy == "ddp"


def test_a_csv_from_another_version_is_refused_not_appended(tmp_path, lin) -> None:
    rec = GradientConflict(tmp_path, 1)
    rec.path.parent.mkdir(parents=True)
    rec.path.write_text("iteration,step_name,cos\n0,g,0.5\n")
    l1 = lin(torch.randn(5, 4)).sum()
    with pytest.raises(RuntimeError, match="move it aside"), rec.step(0):
        report_weighted_terms({"a": (l1, 1.0), "b": (l1, 2.0)})
        rec.after_closure(name="g", model=lin, loss=3.0 * l1, scaler=None, global_step=0)
    assert rec.path.read_text() == "iteration,step_name,cos\n0,g,0.5\n"


def test_a_multi_rank_group_under_strategy_none_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(RankUtility, "get_world_size", staticmethod(lambda: 2))
    with pytest.raises(RuntimeError, match=r"parallel\.strategy='none' under a process group"):
        GradientConflict(tmp_path, 1)


def test_rows_are_labelled_rank_local_with_the_real_world_size(tmp_path, lin, monkeypatch) -> None:
    monkeypatch.setattr(RankUtility, "get_world_size", staticmethod(lambda: 4))
    rec = GradientConflict(tmp_path, 1, config=_DDP)
    l1 = lin(torch.randn(5, 4)).sum()
    with rec.step(0):
        report_weighted_terms({"a": (l1, 1.0), "b": (l1, 2.0)})
        rec.after_closure(name="g", model=lin, loss=3.0 * l1, scaler=None, global_step=0)
    [row] = _rows(rec)
    assert row["world_size"] == "4" and row["reduction"] == "rank_local"


def test_a_non_writer_rank_measures_but_writes_nothing(tmp_path, lin, monkeypatch) -> None:
    """Symmetric: every rank runs the extra backwards (their collectives pair); one writes."""
    monkeypatch.setattr(RankUtility, "get_world_size", staticmethod(lambda: 2))
    monkeypatch.setattr(RankUtility, "get_rank", staticmethod(lambda: 1))
    rec = GradientConflict(tmp_path, 1, config=_DDP)
    sink, l1 = LossTermSink(), lin(torch.randn(5, 4)).sum()
    with armed(sink), rec.step(0):
        report_weighted_terms({"a": (l1, 1.0), "b": (l1, 2.0)})
        assert rec._reported == 2 and len(sink.observations) == 2
        rec.after_closure(name="g", model=lin, loss=3.0 * l1, scaler=None, global_step=0)
        assert len(rec._pending) == 1  # measured
    assert not rec.writes and not rec.path.exists()


class _Declares:
    reports_loss_terms: ClassVar[bool] = True


class _Inherits(_Declares):
    pass


class _OptsOut(_Declares):
    reports_loss_terms: ClassVar[bool] = False


def _config(enabled: bool = True) -> SimpleNamespace:
    gc = SimpleNamespace(enabled=enabled, scope="all", module=None, max_terms=8)
    return SimpleNamespace(
        logging=SimpleNamespace(
            diagnostics=SimpleNamespace(gradient_conflict=gc),
            intervals=SimpleNamespace(histogram=5),
        ),
        parallel=ParallelismConfigSchema(),
        optimization=SimpleNamespace(precision=PrecisionConfigSchema(), compile=CompileConfigSchema()),
    )


def test_the_declaration_is_inherited_unless_a_subclass_opts_out() -> None:
    assert declares_loss_terms(_Declares) and declares_loss_terms(_Inherits)
    assert not declares_loss_terms(_OptsOut) and not declares_loss_terms(object)


def test_enabled_on_a_non_reporting_strategy_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="does not declare reports_loss_terms"):
        GradientConflict.from_config(_config(), tmp_path, _OptsOut(), None)
    assert GradientConflict.from_config(_config(False), tmp_path, _OptsOut(), None) is None
    rec = GradientConflict.from_config(_config(), tmp_path, _Inherits(), None)
    assert rec is not None and rec.interval == 5


def test_a_parameter_backward_hook_is_refused(tmp_path, lin) -> None:
    lin.weight.register_hook(lambda g: g)
    with pytest.raises(ValueError, match=r"backward hooks on \['weight'\]"):
        GradientConflict.from_config(_config(), tmp_path, _Declares(), lin)._scoped(lin)


def test_a_module_backward_hook_is_refused_but_a_hook_free_scope_is_not(tmp_path) -> None:
    model = torch.nn.ModuleDict({"a": torch.nn.Linear(2, 2), "b": torch.nn.Linear(2, 2)})
    model["b"].register_full_backward_hook(lambda *_: None)
    with pytest.raises(ValueError, match="b \\(module hook\\)"):
        GradientConflict(tmp_path, 1)._scoped(model)
    assert len(GradientConflict(tmp_path, 1, scope="module", module="a")._scoped(model)) == 2


def test_an_unmeasurable_step_warns_once_per_run(tmp_path, lin, caplog) -> None:
    rec = GradientConflict(tmp_path, 1)
    for it in (0, 1):
        with rec.step(it):
            l1 = lin(torch.randn(2, 4)).sum()
            report_weighted_terms({"only": (l1, 1.0)})
            rec.after_closure(name="g", model=lin, loss=l1 * 1.0, scaler=None, global_step=it)
    assert sum("no pair to compare" in r.message for r in caplog.records) == 1


# ---- the real stack and the real executor ----------------------------------------------


class _Computer(BaseLossComputer):
    def _initialize_losses(self) -> None:
        pass

    def compute(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        raise NotImplementedError

    def _get_loss_weight(self, loss_name: str, **kwargs: object) -> float:
        return {"l1": 1.0, "l2": 0.5, "tv": 0.1}[loss_name]


class _Policy:
    """Plain backward + step, optionally through a GradScaler."""

    def backward_and_step(self, *, loss, optimizer, scaler, perform_step, **_):
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()


def _executor(scaler) -> StepExecutor:
    helper = MagicMock()
    helper.get_autocast_context = contextlib.nullcontext
    helper.scaler = scaler
    return StepExecutor(amp_helper=helper, amp_policy=_Policy())


def _one_step(model, scaler, rec: GradientConflict | None, sink: LossTermSink | None = None):
    computer = _Computer(config=None)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = torch.randn(4, 4, generator=torch.Generator().manual_seed(1)), torch.zeros(4, 3)

    def closure():
        out = model(x)
        terms = {
            "l1": (out - y).abs().mean(),
            "l2": (out - y).pow(2).mean(),
            "tv": out.diff(dim=1).abs().mean(),
        }
        return computer._stack_components(terms)

    config = {"optimizer": opt, "closure": closure, "model": model, "name": "generator"}
    with (
        armed(sink) if sink else contextlib.nullcontext(),
        rec.step(0) if rec else contextlib.nullcontext(),
    ):
        _executor(scaler).execute_step(config, epoch=0, global_step=0)


def _cpu_scaler() -> torch.amp.GradScaler:
    try:
        return torch.amp.GradScaler("cpu", init_scale=2.0**10)
    except (RuntimeError, AssertionError, TypeError) as exc:  # torch without a CPU scaler
        pytest.skip(f"no CPU GradScaler: {exc}")


@pytest.mark.parametrize("use_scaler", [False, True])
def test_weights_after_an_armed_step_are_bit_identical(tmp_path, lin, use_scaler) -> None:
    scaler = _cpu_scaler() if use_scaler else None
    plain, probed = lin, copy.deepcopy(lin)
    _one_step(plain, copy.deepcopy(scaler), None)
    rec = GradientConflict(tmp_path, 1)
    _one_step(probed, copy.deepcopy(scaler), rec)
    for a, b in zip(plain.parameters(), probed.parameters(), strict=True):
        assert torch.equal(a, b)
    rows = _rows(rec)
    assert {(r["term_i"], r["term_j"]) for r in rows} == {("l1", "l2"), ("l1", "tv"), ("l2", "tv")}


def test_the_loss_scale_cancels_out_of_the_reported_norms(tmp_path, lin) -> None:
    scaler = _cpu_scaler()
    plain, scaled = GradientConflict(tmp_path / "a", 1), GradientConflict(tmp_path / "b", 1)
    _one_step(copy.deepcopy(lin), None, plain)
    _one_step(copy.deepcopy(lin), scaler, scaled)
    for p, s in zip(_rows(plain), _rows(scaled), strict=True):
        for key in ("cos", "norm_i", "norm_j", "ratio"):
            assert float(p[key]) == pytest.approx(float(s[key]), rel=1e-5)


def test_the_step0_trace_and_the_recorder_both_see_every_term(tmp_path, lin) -> None:
    sink, rec = LossTermSink(), GradientConflict(tmp_path, 1)
    _one_step(lin, None, rec, sink)
    assert [o.name for o in sink.observations] == ["l1", "l2", "tv"]
    assert len(_rows(rec)) == 3


class _LoopStrategy:
    """The loop's view of a strategy: ``train_step`` returns the closure configs."""

    reports_loss_terms: ClassVar[bool] = True

    def __init__(self, model: torch.nn.Module) -> None:
        self.model, self.computer = model, _Computer(config=None)
        self.opt = torch.optim.SGD(model.parameters(), lr=0.1)

    def train_step(self, batch: torch.Tensor) -> dict:
        def closure() -> torch.Tensor:
            out = self.model(batch)
            terms = {"l1": out.abs().mean(), "l2": out.pow(2).mean(), "tv": out.diff().abs().mean()}
            return self.computer._stack_components(terms)

        return {"optimizer": self.opt, "closure": closure, "model": self.model, "name": "generator"}


def test_the_loop_sequence_writes_rows_on_sampled_iterations_only(tmp_path, lin) -> None:
    """from_config -> step(iteration) around train_step + execute_step, as the loop does."""
    from spectramr.config.schemas.logging import LoggingConfigSchema

    logging_cfg = LoggingConfigSchema.model_validate(
        {"intervals": {"histogram": 2}, "diagnostics": {"gradient_conflict": {"enabled": True}}}
    )
    strategy = _LoopStrategy(lin)
    rec = GradientConflict.from_config(
        SimpleNamespace(logging=logging_cfg, **vars(_settings())),
        tmp_path,
        strategy,
        lin,
    )
    executor = _executor(None)
    for iteration in range(3):
        with rec.step(iteration):
            configs = strategy.train_step(torch.randn(4, 4))
            executor.execute_step(configs, epoch=0, global_step=iteration)
    assert sorted({r["iteration"] for r in _rows(rec)}) == ["0", "2"]
