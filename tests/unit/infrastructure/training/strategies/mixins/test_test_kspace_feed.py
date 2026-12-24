"""The k-space exporter gets the complex tensors the metrics grade, in raw coils, per named slice.

The hook tests drive the real ``DiffusionTrainingStrategy._compute_validation_metrics`` on
synthetic 4-coil k-space (no model is built). The exporter stops the method once it has its
tensors, so nothing after the hook needs a stub.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import (
    CoilsConfigSchema,
    CoilWhiteningConfigSchema,
    DataProcessingConfigSchema,
)
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.infrastructure.physics.coil_basis import whiten_coils, zca_whitener
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.test_kspace_feed import (
    feed_kspace_exporter,
    rung_tag,
)
from spectramr.infrastructure.training.utils.coil_scoring_basis import UNWHITENER_KEY

pytestmark = pytest.mark.unit

_B, _C, _N = 2, 4, 8
_APPLIED = {"kspace_scale": "none", "log_decompressed": False, "unwhitened": False}


class _StopError(Exception):
    pass


class _Exporter:
    def __init__(self, stop: bool = False) -> None:
        self.rows: list[tuple] = []
        self.stop = stop

    def add(self, rung, file_id, slice_index, pred, target, mask, applied) -> None:
        self.rows.append((rung, file_id, slice_index, pred, target, mask))
        self.applied = applied
        if self.stop and len(self.rows) == _B:
            raise _StopError


def _complex(*shape: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _interleaved(k: torch.Tensor) -> torch.Tensor:
    b, c, h, w = k.shape
    return torch.view_as_real(k).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w)


def _ids() -> dict:
    return {"file_id": ["vol_a", "vol_a"], "slice_index": torch.tensor([3, 4])}


def test_rows_are_complex_coils_with_their_mask_and_identity():
    pred, target = _complex(_B, _C, _N, _N, seed=1), _complex(_B, _C, _N, _N, seed=2)
    mask = torch.zeros(_B, 1, 1, _N)
    mask[..., ::2] = 1
    ex = _Exporter()
    feed_kspace_exporter(
        ex,
        prediction=_interleaved(pred),
        target=_interleaved(target),
        mask=mask,
        batch_data=_ids(),
        rung="R8",
        applied=_APPLIED,
    )
    assert [(r[0], r[1], r[2]) for r in ex.rows] == [("R8", "vol_a", 3), ("R8", "vol_a", 4)]
    assert ex.rows[1][3].dtype.name == "complex64" and ex.rows[1][3].shape == (_C, _N, _N)
    torch.testing.assert_close(torch.from_numpy(ex.rows[1][3]), pred[1])
    torch.testing.assert_close(torch.from_numpy(ex.rows[0][4]), target[0])
    assert ex.rows[0][5].shape == (_N, _N) and ex.rows[0][5][:, ::2].all()
    assert not ex.rows[0][5][:, 1::2].any()


def test_a_row_without_a_slice_index_raises():
    pred = _interleaved(_complex(_B, _C, _N, _N, seed=1))
    with pytest.raises(ValueError, match="slice_index"):
        feed_kspace_exporter(
            _Exporter(),
            prediction=pred,
            target=pred,
            mask=torch.ones(_B, 1, _N, _N),
            batch_data={"file_id": ["a", "a"]},
            rung="R8",
            applied=_APPLIED,
        )


def test_rung_tags_name_held_out_points_apart():
    assert (rung_tag(8.0, heldout=False), rung_tag(2.5, heldout=True)) == ("R8", "heldout_R2.5")


def _host(*, whitened: bool, normalize: bool = True, log: bool = False) -> MagicMock:
    host = MagicMock()
    host.config = SimpleNamespace(
        model=SimpleNamespace(model_type="kspace_cold_diffusion", input_type="kspace"),
        data=SimpleNamespace(
            processing=DataProcessingConfigSchema(
                enable_kspace_normalization=normalize, enable_log_scaling=log
            ),
            coils=CoilsConfigSchema(whitening=CoilWhiteningConfigSchema(enabled=whitened)),
        ),
    )
    host._is_cold_diffusion = MagicMock(return_value=True)
    host._select_batch_compatible_smaps = lambda batch: None
    host.validation_metrics_computer = ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name("psnr")])
    )
    mask = torch.zeros(_B, 1, _N, _N)
    mask[..., ::2, :] = 1
    for key, value in {
        "_zf_measurement": None,
        "_rung_mask": mask,
        "_rung_acquired": None,
        "_ensemble_members": None,
        "_residual_rung": None,
        "_calibration_rung": None,
        "_rung_measured_maps": None,
        "_rung_gain_proposals": None,
    }.items():
        setattr(host, key, value)
    return host


_ONES = object()


def _export_through_the_hook(
    pred,
    target,
    *,
    unwhitener=None,
    scale=_ONES,
    batch_scale=None,
    normalize=True,
    log=False,
    **kw,
) -> _Exporter:
    host = _host(whitened=unwhitener is not None, normalize=normalize, log=log)
    exporter = _Exporter(stop=True)
    host._test_kspace_exporter = exporter
    batch = {**_ids(), **({UNWHITENER_KEY: unwhitener} if unwhitener is not None else {})}
    if batch_scale is not None:
        batch["kspace_scale"] = batch_scale
    with pytest.raises(_StopError):
        DiffusionTrainingStrategy._compute_validation_metrics(
            host,
            _interleaved(pred),
            _interleaved(target),
            _interleaved(target),
            torch.zeros(_B, dtype=torch.long),
            batch,
            torch.ones(_B) if scale is _ONES else scale,
            cascade_level=kw.get("cascade_level", 8.0),
            emit_reports=kw.get("emit_reports", True),
        )
    return exporter


def test_a_whitened_arm_exports_the_unwhitened_prediction_and_target():
    raw_pred, raw_target = _complex(_B, _C, _N, _N, seed=1), _complex(_B, _C, _N, _N, seed=2)
    a = _complex(_C, _C, seed=11)
    whiten, unwhiten = zca_whitener((a @ a.conj().T / _C + 0.3 * torch.eye(_C)).to(torch.complex64))
    scale = torch.tensor([2.0, 3.0])
    ex = _export_through_the_hook(
        whiten_coils(raw_pred, whiten),
        whiten_coils(raw_target, whiten),
        unwhitener=unwhiten.expand(_B, _C, _C).clone(),
        scale=scale,
    )
    assert [r[0] for r in ex.rows] == ["R8", "R8"]
    for k in range(_B):
        exported = torch.from_numpy(ex.rows[k][3])
        torch.testing.assert_close(exported, raw_pred[k] * scale[k], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            torch.from_numpy(ex.rows[k][4]), raw_target[k] * scale[k], rtol=1e-4, atol=1e-4
        )
    whitened_pred = whiten_coils(raw_pred, whiten)[0] * scale[0]
    assert not torch.allclose(torch.from_numpy(ex.rows[0][3]), whitened_pred, atol=1e-3)
    assert ex.rows[0][5][::2].all() and not ex.rows[0][5][1::2].any()


def test_the_t0_probe_and_an_unscored_level_export_nothing():
    pred = _complex(_B, _C, _N, _N, seed=1)
    host = _host(whitened=False)
    exporter = _Exporter(stop=True)
    host._test_kspace_exporter = exporter
    for kw in ({"emit_reports": False, "cascade_level": 8.0}, {"cascade_level": None}):
        try:
            DiffusionTrainingStrategy._compute_validation_metrics(
                host,
                _interleaved(pred),
                _interleaved(pred),
                _interleaved(pred),
                torch.zeros(_B, dtype=torch.long),
                _ids(),
                torch.ones(_B),
                **kw,
            )
        except _StopError:
            pytest.fail(f"exported under {kw}")
        except Exception:
            pass
        host._rung_mask = torch.ones(_B, 1, _N, _N)
    assert exporter.rows == []


def test_only_a_cascade_scoring_cold_diffusion_arm_can_export():
    host = _host(whitened=False)
    host._score_sde = None
    host.config.undersampling = object()
    assert DiffusionTrainingStrategy.kspace_export_blocker(host) is None
    host.config.undersampling = None
    assert "no undersampling" in DiffusionTrainingStrategy.kspace_export_blocker(host)
    host.config.undersampling = object()
    host._is_cold_diffusion = MagicMock(return_value=False)
    assert "not a k-space cold-diffusion" in DiffusionTrainingStrategy.kspace_export_blocker(host)


def test_the_applied_record_reads_the_scale_and_decompression_scoring_actually_used():
    pred, target = _complex(_B, _C, _N, _N, seed=1), _complex(_B, _C, _N, _N, seed=2)
    published = torch.tensor([2.0, 3.0])

    def applied(**kw):
        return _export_through_the_hook(pred, target, **kw).applied

    assert applied(normalize=False) == {
        "kspace_scale": "none",
        "log_decompressed": False,
        "unwhitened": False,
    }
    assert applied(scale=published, batch_scale=published)["kspace_scale"] == "batch_kspace_scale"
    assert applied(scale=published)["kspace_scale"] == "input_quantile_0.99"
    assert applied(scale=published, batch_scale=published + 1)["kspace_scale"] == (
        "input_quantile_0.99"
    )
    small = 0.1 * pred
    assert _export_through_the_hook(small, 0.1 * target, log=True).applied["log_decompressed"]


def test_the_whitened_hook_records_that_it_unwhitened():
    raw = _complex(_B, _C, _N, _N, seed=1)
    a = _complex(_C, _C, seed=11)
    whiten, unwhiten = zca_whitener((a @ a.conj().T / _C + 0.3 * torch.eye(_C)).to(torch.complex64))
    ex = _export_through_the_hook(
        whiten_coils(raw, whiten),
        whiten_coils(raw, whiten),
        unwhitener=unwhiten.expand(_B, _C, _C).clone(),
    )
    assert ex.applied["unwhitened"] is True


def test_a_score_sde_engine_that_owns_validation_cannot_export():
    from spectramr.infrastructure.training.strategies.score_sde_engine import ScoreSDEEngine

    host = _host(whitened=False)
    host.config.undersampling = object()
    host._score_sde = MagicMock(spec=ScoreSDEEngine)
    host._score_sde.owns_validation = True
    assert "score-SDE" in DiffusionTrainingStrategy.kspace_export_blocker(host)
