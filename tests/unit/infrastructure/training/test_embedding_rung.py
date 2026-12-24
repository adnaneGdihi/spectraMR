"""Cascading validation: one pinned in-distribution rung gives the row and its R."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.logging_diagnostics import LoggingDiagnosticsConfigSchema
from spectramr.infrastructure.training.bottleneck_embeddings import BottleneckEmbeddings
from spectramr.infrastructure.training.embedding_rung import pinned_rung
from spectramr.models.diffusion.reverse_path import sample_reverse_path
from spectramr.models.interfaces.bottleneck import held_out_scoring, scored_reconstruction

T = 3


class _Sampler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mid = nn.Identity()

    def bottleneck_module(self) -> nn.Module:
        return self.mid

    def bottleneck_layout(self) -> str:
        return "real"

    def sample(self, measurement: torch.Tensor, **_kwargs) -> torch.Tensor:
        for t in range(T):
            self.mid(measurement + t)
        return measurement


def _config(base: float | None, levels=None, **embeddings) -> SimpleNamespace:
    diag = LoggingDiagnosticsConfigSchema.model_validate(
        {"embeddings": {"enabled": True, **embeddings}}
    )
    return SimpleNamespace(
        logging=SimpleNamespace(diagnostics=diag),
        validation=SimpleNamespace(cascade=SimpleNamespace(levels=levels)),
        undersampling=SimpleNamespace(base_acceleration=base),
    )


def _mask(n: int, accel: float) -> torch.Tensor:
    mask = torch.zeros(n, 1, 4, 8)
    mask[..., : max(1, round(8 / accel))] = 1
    return mask


def _cascade(capture, model, x, points):
    """The strategy's loop: one scored block per (accel, held_out) point, one step."""
    session = capture.begin_pass("val", 1)
    with session.window():
        for accel, held_out in points:
            with held_out_scoring() if held_out else nullcontext():
                with scored_reconstruction(accel, _mask(len(x), accel)):
                    sample_reverse_path(model, x + 100 * accel, mask=None, steps=T, chunk_size=2)
                model.mid(x - 1)  # a second repetition after the scored call
    session.add({"input": x, "mask": torch.ones(len(x), 1, 4, 8)}, len(x))
    return session


def test_the_pinned_rung_wins_and_r_comes_from_its_mask(tmp_path: Path) -> None:
    model = _Sampler()
    capture = BottleneckEmbeddings.from_config(_config(7.0), tmp_path, model, is_main=True)
    assert capture.pinned_rung == 8.0
    x = torch.arange(3 * 2 * 4 * 8, dtype=torch.float32).reshape(3, 2, 4, 8)
    points = [(2, False), (8, False), (32, False), (8, True), (64, True)]
    with np.load(_cascade(capture, model, x, points).finish(), allow_pickle=False) as z:
        expected = (x + 800 + T - 1).mean(dim=(2, 3)).numpy()
        np.testing.assert_allclose(z["features"], expected, rtol=1e-6)
        np.testing.assert_allclose(z["R"], [8.0] * 3)  # 1 of 8 columns, not the loader's mask
        assert float(z["rung"]) == 8.0 and "base_acceleration=7" in str(z["rung_rule"])
    status = (tmp_path / "analysis" / "embeddings" / "status.json").read_text()
    assert '"pinned_rung": 8.0' in status and '"ensemble_reduction"' in status
    assert '"world_size": 1' in status


def test_a_skipped_pinned_rung_disables(tmp_path: Path) -> None:
    model = _Sampler()
    capture = BottleneckEmbeddings.from_config(_config(7.0), tmp_path, model, is_main=True)
    x = torch.ones(2, 2, 4, 8)
    _cascade(capture, model, x, [(2, False), (32, False), (8, True)]).finish()
    assert "pinned cascade rung R=8.0 was not scored" in capture.disabled_reason


def test_the_rule() -> None:
    assert pinned_rung(_config(4.0), None)[0] == 2.0  # 2 and 8 tie in log ratio: the lower
    assert pinned_rung(_config(30.0), None)[0] == 32.0
    assert pinned_rung(_config(4.0, levels=[3, 6]), 6.0) == (
        6.0,
        "declared: logging.diagnostics.embeddings.cascade_rung",
    )
    with pytest.raises(ValueError, match="not on the in-distribution validation ladder"):
        pinned_rung(_config(4.0), 4.0)
    assert pinned_rung(SimpleNamespace(), None)[0] is None


def test_an_off_ladder_declaration_refuses_at_build(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cascade_rung=16"):
        BottleneckEmbeddings.from_config(
            _config(4.0, cascade_rung=16), tmp_path, _Sampler(), is_main=False
        )
