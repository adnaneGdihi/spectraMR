"""``HeldOutPass``: one paired, re-keyed pass per declared SEVERITY or validation-twin level."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.infrastructure.training.held_out_pass import (
    HeldOutIdentityError,
    HeldOutPass,
    held_out_active,
)
from spectramr.infrastructure.training.held_out_plan import held_out_eval_provenance
from spectramr.infrastructure.training.held_out_twin import TwinFeed
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

CPU = torch.device("cpu")


def _config(grid):
    gates = SimpleNamespace(
        held_out_severity_eval=grid is not None,
        held_out_severity_grid=grid,
        held_out_accelerations=None,
        held_out_severity_axes=None,
    )
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates), model=SimpleNamespace(model_kwargs={})
    )


class _Stub(BaseTrainingStrategy):
    """Draws from the global RNG; a level scales the draw by ``s`` (or not, when inert)."""

    validation_metrics_computer = None
    _test_session_writer: Any = None

    def __init__(self, grid, *, inert: bool = False, fail_at: float | None = None) -> None:
        self.config = _config(grid)
        self.scale = 1.0
        self.inert = inert
        self.fail_at = fail_at
        self.entered: list[float] = []

    @contextlib.contextmanager
    def held_out_level(self, kind, level):
        assert kind is HeldOutLevelKind.SEVERITY
        self.entered.append(level)
        if level == self.fail_at:
            raise RuntimeError("planted level failure")
        self.scale = 1.0 if self.inert else level
        try:
            yield
        finally:
            self.scale = 1.0

    def validation_step(self, input_batch=None, target_batch=None, **kwargs):
        x = torch.randn(4) * self.scale
        self._last_visual_pred = x
        return {
            "val_draw": x,
            "val_psnr": float(x.sum()),
            "hfen": float(x[0]),
            "loss_l1": 0.5,
            "g_total_loss": 0.5,
            "val_ood_accelerations": 0.0,
            "val_ood_8x_psnr": 1.0,
        }


def _scored(strategy, seed=0):
    runner = HeldOutPass.for_strategy(strategy, CPU)
    torch.manual_seed(seed)
    id_rng = runner.rng_state()
    ident = strategy.validation_step()
    return runner, ident, runner.run(strategy.validation_step, ident, id_rng)


def test_one_pass_per_level_with_rekeyed_metrics_only() -> None:
    stub = _Stub([1.5, 2.0])
    _runner, _ident, out = _scored(stub)
    assert stub.entered == [1.5, 2.0]
    expected = {f"val_{m}_heldout_x{s}" for m in ("draw", "psnr", "hfen") for s in ("1.5", "2")}
    assert set(out) == expected | {"val_heldout_severities"}
    assert out["val_heldout_severities"] == 2.0


def test_levels_replay_the_in_distribution_draws() -> None:
    _runner, ident, out = _scored(_Stub([2.0, 3.0]), seed=4)
    assert torch.equal(out["val_draw_heldout_x2"], ident["val_draw"] * 2.0)
    assert torch.equal(out["val_draw_heldout_x3"], ident["val_draw"] * 3.0)
    _runner, other, _out = _scored(_Stub([2.0]), seed=5)
    assert not torch.equal(other["val_draw"], ident["val_draw"])


def test_the_stream_resumes_where_the_in_distribution_call_left_it() -> None:
    torch.manual_seed(11)
    torch.randn(4)
    after_id = torch.get_rng_state()
    torch.manual_seed(11)
    _scored(_Stub([2.0]), seed=11)
    assert torch.equal(torch.get_rng_state(), after_id)


def test_side_channels_and_flag_are_restored_even_when_a_level_raises() -> None:
    stub = _Stub([1.5, 2.0], fail_at=2.0)
    sink, recorder, session = object(), object(), object()
    stub._per_case_metric_sink, stub._report_case_recorder = sink, recorder
    stub.snapshot_session = session
    stub._test_session_writer = writer = object()
    seen: dict = {}

    def step():
        seen["writer"] = stub._test_session_writer
        seen["sinks"] = (stub._per_case_metric_sink, stub.snapshot_session)
        seen["active"] = held_out_active()
        return stub.validation_step()

    runner = HeldOutPass.for_strategy(stub, CPU)
    id_rng = runner.rng_state()
    ident = stub.validation_step()
    after_id = torch.get_rng_state()
    visual = stub._last_visual_pred
    with pytest.raises(RuntimeError, match="planted level failure"):
        runner.run(step, ident, id_rng)
    assert seen == {"sinks": (None, None), "active": True, "writer": None}
    assert stub._test_session_writer is writer
    assert stub._per_case_metric_sink is sink and stub._report_case_recorder is recorder
    assert stub.snapshot_session is session and stub._last_visual_pred is visual
    assert held_out_active() is False and torch.equal(torch.get_rng_state(), after_id)


def _tally(stub, seeds):
    runner = HeldOutPass.for_strategy(stub, CPU)
    for seed in seeds:
        torch.manual_seed(seed)
        id_rng = runner.rng_state()
        ident = stub.validation_step()
        runner.run(stub.validation_step, ident, id_rng)
    return runner


def test_an_operator_inert_on_every_batch_is_refused_on_the_global_tally() -> None:
    runner = _tally(_Stub([2.0], inert=True), (0, 1))
    assert runner.counts() == {"heldout_changed": 0.0, "heldout_unchanged": 2.0}
    with pytest.raises(HeldOutIdentityError, match="bit-identical"):
        runner.refuse_inert(runner.counts())


def test_only_python_float_scores_are_tallied() -> None:
    runner = HeldOutPass.for_strategy(_Stub([2.0]), CPU)
    runner._tally({"h": torch.tensor(1.0)}, {"h": "m"}, {"m": torch.tensor(1.0)})
    assert runner.counts() == {"heldout_changed": 0.0, "heldout_unchanged": 0.0}
    runner._tally({"h": 1.0}, {"h": "m"}, {"m": 1.0})
    assert runner.counts() == {"heldout_changed": 0.0, "heldout_unchanged": 1.0}


class _ZeroFirst(_Stub):
    """Batch 0 is a background slice: all zeros, so no level can change its scores."""

    def __init__(self, grid) -> None:
        super().__init__(grid)
        self.calls = 0

    def validation_step(self, input_batch=None, target_batch=None, **kwargs):
        out = super().validation_step()
        if self.calls < 1 + len(self.config.validation.gates.held_out_severity_grid):
            out = {k: (v * 0 if isinstance(v, torch.Tensor) else 0.0) for k, v in out.items()}
        self.calls += 1
        return out


def test_a_degenerate_first_batch_does_not_fail_the_pass() -> None:
    runner = _tally(_ZeroFirst([2.0]), (0, 1))
    assert runner.counts() == {"heldout_changed": 1.0, "heldout_unchanged": 1.0}
    runner.refuse_inert(runner.counts())


class _Colliding(_Stub):
    """The strategy's own ``val_psnr`` beside a computer ``psnr`` of a different value."""

    def validation_step(self, input_batch=None, target_batch=None, **kwargs):
        x = torch.randn(4) * self.scale
        nan = float("nan")
        return {"val_psnr": float(x[0]), "psnr": nan, "ssim": float(x[1]), "lpips": nan}


def test_a_bare_name_yields_its_column_to_the_val_prefixed_one() -> None:
    _runner, ident, out = _scored(_Colliding([2.0]))
    assert out["val_psnr_heldout_x2"] == 2.0 * ident["val_psnr"]
    assert out["val_ssim_heldout_x2"] == 2.0 * ident["ssim"]


def test_an_inert_operator_is_counted_through_a_colliding_name_and_a_nan() -> None:
    runner, _ident, _out = _scored(_Colliding([2.0], inert=True))
    assert runner.counts() == {"heldout_changed": 0.0, "heldout_unchanged": 1.0}


class _Summary:
    """A summary metric: updated per batch, read once at finalize."""

    def __init__(self) -> None:
        self.updates = 0
        self.summarize = True

    def update(self, preds, targets):
        self.updates += 1

    def compute(self):
        return torch.tensor(1.0)


def test_summary_metrics_are_neither_updated_nor_keyed_inside_a_level(monkeypatch) -> None:
    from spectramr.core.metrics.computer import ValidationMetricsComputer
    from spectramr.core.metrics.registry import MetricsRegistry
    from spectramr.core.metrics.types import ValidationMetricsConfig

    summary = _Summary()
    real_get = MetricsRegistry.get
    monkeypatch.setattr(
        MetricsRegistry,
        "get",
        lambda name, **kw: summary if name == "kid" else real_get(name, **kw),
    )
    computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": ["psnr", "kid"]}), device="cpu"
    )

    class _Scored(_Stub):
        validation_metrics_computer = computer

        def validation_step(self, input_batch=None, target_batch=None, **kwargs):
            x = torch.rand(1, 1, 16, 16) * self.scale
            return dict(computer.compute(x.clamp(0, 1), torch.rand(1, 1, 16, 16)))

    stub = _Scored([2.0, 3.0])
    runner = _tally(stub, (0, 1, 2))
    del runner
    assert summary.updates == 3  # the three in-distribution batches only
    _r, ident, out = _scored(stub)
    assert "kid" in ident and not any(k.startswith("val_kid") for k in out)


def test_an_undeclared_grid_gets_no_runner() -> None:
    assert HeldOutPass.for_strategy(_Stub(None), CPU) is None


def test_a_strategy_without_an_operator_gets_no_runner() -> None:
    class _NoOperator(BaseTrainingStrategy):
        def __init__(self) -> None:
            self.config = _config([2.0])

    assert HeldOutPass.for_strategy(_NoOperator(), CPU) is None


def test_the_plan_is_recorded_once_for_provenance() -> None:
    stub = _Stub([1.5, 2.0])
    stub.held_out_axes = lambda: ("motion",)
    record = held_out_eval_provenance(stub.config, stub)
    assert record == {
        "severity": {
            "key": "validation.gates.held_out_severity_grid",
            "levels": [1.5, 2.0],
            "axes": ["motion"],
            "metric_key": "val_<m>_heldout_x<s>",
        },
        "split": "val",
        "paired_draws": True,
        "schema_version": 1,
    }
    assert held_out_eval_provenance(_config(None), _Stub(None)) is None


def test_the_acceleration_plan_names_its_key_and_column() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    config = _config(None)
    config.validation.gates.held_out_severity_eval = True
    config.validation.gates.held_out_accelerations = [12.0, 16.0]
    stub = object.__new__(DiffusionTrainingStrategy)
    assert held_out_eval_provenance(config, stub)["acceleration"] == {
        "key": "validation.gates.held_out_accelerations",
        "levels": [12.0, 16.0],
        "metric_key": "val_<m>_heldout_<R>x",
    }


# ---------------------------------------------------------------------------
# VALIDATION_TWIN: the loaded input replaced at each level, the target kept
# ---------------------------------------------------------------------------


class _FakeTwin:
    """Adds ``level`` to the input; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, int]] = []

    def corrupt(self, raw_input, level, *, batch_idx):
        self.calls.append((level, batch_idx))
        return raw_input + level

    def provenance(self):
        return {"layout": "complex", "coil_mode": "single_channel", "axes": ["noise"]}


class _TwinStub(BaseTrainingStrategy):
    validation_metrics_computer = None

    def __init__(self, levels=(1.0, 2.0), *, attach: bool = True) -> None:
        gates = SimpleNamespace(
            held_out_severity_eval=True,
            held_out_severity_grid=None,
            held_out_accelerations=None,
            held_out_severity_axes=None,
            held_out_twin=SimpleNamespace(levels=list(levels)),
        )
        self.config = SimpleNamespace(
            validation=SimpleNamespace(gates=gates), model=SimpleNamespace(model_kwargs={})
        )
        if attach:
            self.validation_twin = _FakeTwin()

    def validation_step(self, input_batch, target_batch, **kwargs):
        draw = float(torch.randn(()))
        return {
            "val_in": float(input_batch.sum()),
            "val_tgt": float(target_batch.sum()),
            "val_draw": draw,
        }


def _twin_scored(stub):
    x, target = torch.zeros(2, 1, 4, 4), torch.ones(2, 1, 4, 4)
    runner = HeldOutPass.for_strategy(stub, CPU)
    torch.manual_seed(3)
    id_rng = runner.rng_state()
    ident = stub.validation_step(x, target)
    fed: list = []

    def with_input(corrupted):
        fed.append(corrupted)
        return stub.validation_step(corrupted, target)

    feed = TwinFeed(raw_input=x, batch_idx=7, step_with_input=with_input)
    return runner, ident, runner.run(lambda: {}, ident, id_rng, feed), x, fed


def test_a_twin_level_substitutes_only_the_input_and_is_keyed_valtwin() -> None:
    stub = _TwinStub()
    runner, ident, out, x, fed = _twin_scored(stub)
    assert runner.needs_feed() and stub.validation_twin.calls == [(1.0, 7), (2.0, 7)]
    assert out["val_in_valtwin_x1"] == 32.0 and out["val_in_valtwin_x2"] == 64.0
    assert out["val_tgt_valtwin_x1"] == out["val_tgt_valtwin_x2"] == ident["val_tgt"]
    assert out["val_valtwin_levels"] == 2.0 and not any("heldout" in k for k in out)
    # The in-distribution column is the loaded input, untouched by the twin.
    assert ident["val_in"] == 0.0 and torch.equal(x, torch.zeros_like(x))
    assert all(f is not x for f in fed)


def test_every_twin_level_replays_the_in_distribution_draws() -> None:
    _runner, ident, out, _x, _fed = _twin_scored(_TwinStub())
    assert out["val_draw_valtwin_x1"] == out["val_draw_valtwin_x2"] == ident["val_draw"]


def test_a_declared_twin_without_the_startup_peek_is_refused() -> None:
    with pytest.raises(RuntimeError, match="startup peek"):
        HeldOutPass.for_strategy(_TwinStub(attach=False), CPU)


def test_the_twin_plan_records_the_realised_layout() -> None:
    record = held_out_eval_provenance(_TwinStub().config, _TwinStub())
    assert record["validation_twin"] == {
        "key": "validation.gates.held_out_twin.levels",
        "levels": [1.0, 2.0],
        "layout": "complex",
        "coil_mode": "single_channel",
        "axes": ["noise"],
        "metric_key": "val_<m>_valtwin_x<s>",
        "twin_draws": "fixed_per_batch",
    }


def test_a_strategy_scope_is_entered_at_each_twin_level_so_its_bank_stays_in_distribution() -> None:
    class _Banked(_TwinStub):
        def __init__(self) -> None:
            super().__init__()
            self.recording, self.bank = True, []

        @contextlib.contextmanager
        def held_out_level(self, kind, level):
            assert kind is HeldOutLevelKind.VALIDATION_TWIN
            self.recording = False
            try:
                yield
            finally:
                self.recording = True

        def validation_step(self, input_batch, target_batch, **kwargs):
            if self.recording:
                self.bank.append(float(input_batch.sum()))
            return super().validation_step(input_batch, target_batch)

    stub = _Banked()
    _twin_scored(stub)
    assert stub.bank == [0.0] and stub.recording is True


def test_a_per_site_column_keeps_its_site_qualifier_last() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import (
        held_out_metric_key,
        valtwin_metric_key,
    )

    assert valtwin_metric_key(1.5, "val_psnr/site_3") == "val_psnr_valtwin_x1.5/site_3"
    assert held_out_metric_key(2.0, "val_psnr/site_3") == "val_psnr_heldout_x2/site_3"
    assert valtwin_metric_key(1.25, "val_psnr") == "val_psnr_valtwin_x1.25"


def test_held_out_restores_keep_twin_levels_out_of_the_cascade_rows() -> None:
    class _Cascading(_TwinStub):
        held_out_restores = ("_last_cascade_rows", "_rung_mask")

        def __init__(self) -> None:
            super().__init__()
            self._last_cascade_rows: list = []
            self._rung_mask = None

        def validation_step(self, input_batch, target_batch, **kwargs):
            self._last_cascade_rows.extend([{"sum": float(input_batch.sum())}])
            self._rung_mask = input_batch
            return super().validation_step(input_batch, target_batch)

    stub = _Cascading()
    rows = stub._last_cascade_rows
    _runner, _ident, _out, x, _fed = _twin_scored(stub)
    assert stub._last_cascade_rows is rows and rows == [{"sum": 0.0}]
    assert stub._rung_mask is x


def test_the_failed_voxel_share_describes_the_pass_and_is_no_metric() -> None:
    """Else a pass whose every fit failed would hold one finite metric and be kept."""
    from spectramr.infrastructure.training.held_out_pass import describes_the_pass

    assert describes_the_pass("val_reference_voxels_per_item")
    assert describes_the_pass("val_failed_voxel_share") and not describes_the_pass("val_mae")
