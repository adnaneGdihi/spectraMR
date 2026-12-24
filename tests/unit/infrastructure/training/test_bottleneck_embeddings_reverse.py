"""Embedding capture through the real chunked reverse path, folds and in-place safety."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from spectramr.config.schemas.logging_diagnostics import LoggingDiagnosticsConfigSchema
from spectramr.infrastructure.training.bottleneck_embeddings import BottleneckEmbeddings
from spectramr.models.diffusion.reverse_path import sample_reverse_path
from spectramr.models.interfaces.bottleneck import batch_fold

T = 4  # reverse steps per chunk


class _Sampler(nn.Module):
    """``sample()`` runs T reverse steps; step t feeds the bottleneck ``x + t``.

    With ``fold`` > 1 every call carries ``fold`` rows per sample (sample-major), row
    ``j`` offset by ``10 * j``, so the declared un-fold averages them back.
    """

    def __init__(self, fold: int = 1, declare: bool = True) -> None:
        super().__init__()
        self.mid = nn.Identity()
        self.fold, self.declare = fold, declare

    def bottleneck_module(self) -> nn.Module:
        return self.mid

    def bottleneck_layout(self) -> str:
        return "real"

    def sample(self, measurement: torch.Tensor, **_kwargs) -> torch.Tensor:
        x = measurement
        if self.fold > 1:
            offsets = 10.0 * torch.arange(self.fold).view(1, self.fold, 1, 1, 1)
            x = (x.unsqueeze(1) + offsets).flatten(0, 1)
        for t in range(T):
            with batch_fold(self.fold if self.declare else 1):
                out = self.mid(x + t)
        out.mul_(0)  # an in-place op after the last call must not reach the capture
        return measurement


def _capture(tmp_path: Path, model: nn.Module) -> BottleneckEmbeddings:
    diag = LoggingDiagnosticsConfigSchema.model_validate({"embeddings": {"enabled": True}})
    cfg = SimpleNamespace(logging=SimpleNamespace(diagnostics=diag))
    return BottleneckEmbeddings.from_config(cfg, tmp_path, model, is_main=True)


def _validate(capture, model, x: torch.Tensor, chunk: int):
    session = capture.begin_pass("val", 1)
    with session.window():
        sample_reverse_path(model, x, mask=None, steps=T, chunk_size=chunk)
    session.add({"input": x, "subject_id": [f"s{i}" for i in range(len(x))]}, len(x))
    return session.finish()


def _x(n: int) -> torch.Tensor:
    return torch.arange(n * 3 * 4 * 4, dtype=torch.float32).reshape(n, 3, 4, 4)


def test_chunk_size_two_over_five_samples_keeps_every_final_step(tmp_path: Path) -> None:
    model = _Sampler()
    x = _x(5)
    path = _validate(_capture(tmp_path, model), model, x, chunk=2)
    with np.load(path, allow_pickle=False) as z:
        expected = x.add(T - 1).mean(dim=(2, 3)).numpy()
        np.testing.assert_allclose(z["features"], expected, rtol=1e-6)
        assert z["subject_id"].tolist() == [f"s{i}" for i in range(5)]
        # Three chunks of T calls each, all counted.
        assert z["hook_calls"].tolist() == [3 * T] * 5


def test_an_unchunked_path_is_one_chunk(tmp_path: Path) -> None:
    model = _Sampler()
    x = _x(2)
    path = _validate(_capture(tmp_path, model), model, x, chunk=8)
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_allclose(z["features"], x.add(T - 1).mean(dim=(2, 3)).numpy())
        assert z["hook_calls"].tolist() == [T, T]


def test_a_declared_fold_is_unfolded_per_sample(tmp_path: Path) -> None:
    model = _Sampler(fold=3)
    x = _x(5)
    path = _validate(_capture(tmp_path, model), model, x, chunk=2)
    with np.load(path, allow_pickle=False) as z:
        # Mean over the folded rows: offsets 0, 10, 20 average to 10.
        expected = x.add(T - 1 + 10).mean(dim=(2, 3)).numpy()
        np.testing.assert_allclose(z["features"], expected, rtol=1e-6)


def test_an_undeclared_fold_disables_with_its_reason(tmp_path: Path) -> None:
    model = _Sampler(fold=2, declare=False)
    capture = _capture(tmp_path, model)
    assert _validate(capture, model, _x(5), chunk=2) is None
    assert "undeclared batch fold" in capture.disabled_reason
    assert "undeclared batch fold" in (tmp_path / "analysis/embeddings/status.json").read_text()


def test_the_last_reverse_path_of_a_step_wins(tmp_path: Path) -> None:
    model = _Sampler()
    capture = _capture(tmp_path, model)
    x = _x(3)
    session = capture.begin_pass("val", 1)
    with session.window():
        sample_reverse_path(model, x + 1000, mask=None, steps=T, chunk_size=2)  # earlier rung
        sample_reverse_path(model, x, mask=None, steps=T, chunk_size=2)
    session.add({"input": x}, 3)
    with np.load(session.finish(), allow_pickle=False) as z:
        np.testing.assert_allclose(z["features"], x.add(T - 1).mean(dim=(2, 3)).numpy())
        assert z["hook_calls"].tolist() == [4 * T] * 3


def test_the_scored_call_beats_later_unscored_calls(tmp_path: Path) -> None:
    from spectramr.models.interfaces.bottleneck import scored_reconstruction

    model = _Sampler()
    capture = _capture(tmp_path, model)
    x = _x(5)
    session = capture.begin_pass("val", 1)
    with session.window():
        with scored_reconstruction():
            sample_reverse_path(model, x, mask=None, steps=T, chunk_size=2)
        # Afterwards: a residual member and a second repetition, never the scored rows.
        sample_reverse_path(model, x + 500, mask=None, steps=T, chunk_size=2)
        model.mid(x[:1] - 7)
    session.add({"input": x}, 5)
    with np.load(session.finish(), allow_pickle=False) as z:
        np.testing.assert_allclose(z["features"], x.add(T - 1).mean(dim=(2, 3)).numpy())
        assert z["hook_calls"].tolist() == [6 * T + 1] * 5


def test_a_scored_call_without_a_bottleneck_call_disables(tmp_path: Path) -> None:
    from spectramr.models.interfaces.bottleneck import scored_reconstruction

    model = _Sampler()
    capture = _capture(tmp_path, model)
    session = capture.begin_pass("val", 1)
    with session.window():
        with scored_reconstruction():
            pass
        model.mid(_x(2))  # a later unscored forward must not stand in for it
    session.add({"input": _x(2)}, 2)
    assert "was not called" in capture.disabled_reason


def test_windowed_validation_is_refused(tmp_path: Path) -> None:
    from spectramr.infrastructure.training.strategies.validation_windowing import (
        windowed_forward_2d,
    )

    model = _Sampler()
    capture = _capture(tmp_path, model)
    x = _x(2)  # 4x4 slices graded in 2x2 training crops
    session = capture.begin_pass("val", 1)
    with session.window():
        windowed_forward_2d(lambda c, **_kw: model.mid(c), x, {}, (2, 2), chunk=2)
    session.add({"input": x}, 2)
    assert "sliding-window" in capture.disabled_reason


def test_single_step_forward_in_chunks_is_captured_per_chunk(tmp_path: Path) -> None:
    from spectramr.infrastructure.training.strategies.validation_chunking import (
        forward_in_chunks,
    )

    model = _Sampler()
    capture = _capture(tmp_path, model)
    x = _x(5)
    session = capture.begin_pass("val", 1)
    with session.window():
        forward_in_chunks(lambda xc, _t, _kw: model.mid(xc * 2), x, None, {}, chunk_size=2)
    session.add({"input": x}, 5)
    with np.load(session.finish(), allow_pickle=False) as z:
        np.testing.assert_allclose(z["features"], (x * 2).mean(dim=(2, 3)).numpy())
        assert z["hook_calls"].tolist() == [3] * 5


def test_sampler_signals_are_inert_without_a_listener() -> None:
    model = _Sampler()
    x = _x(5)
    torch.testing.assert_close(sample_reverse_path(model, x, mask=None, steps=T, chunk_size=2), x)
