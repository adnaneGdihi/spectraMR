"""An ``eval_keep`` pass scores its image metrics against the full-coil target.

The unit tests pin the combine on a noiseless object; the consumer tests drive the real
``DiffusionTrainingStrategy._compute_validation_metrics`` on synthetic 4-coil k-space with a
fixed prediction (no model is built), as ``test_coil_scoring_basis`` does.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import CoilsConfigSchema, DataProcessingConfigSchema
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.data.stage_common.stage_keys import COIL_KEEP_KEY, FULL_COIL_REFERENCE_KEY
from spectramr.infrastructure.physics.coil_basis import unit_coil_rss
from spectramr.infrastructure.physics.fft_ops import fft2c, sense_adjoint
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    metrics_image,
    metrics_merge_stage,
    metrics_passes,
)
from spectramr.infrastructure.training.strategies.measured_map_scoring import MeasuredMapStash
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.utils.coil_reference import (
    FullCoilReference,
    full_coil_reference,
    kept_coverage_fraction,
    kept_support,
    reference_families,
    reference_image,
    reference_views,
)
from tests.unit.infrastructure.training.strategies._diffusion_source import patch_everywhere

_B, _C, _N = 2, 4, 16
_KEEP = torch.tensor([True, True, True, False])
_JUDGE = (
    "ring_heldout_slope_mid1_unmeasured",
    "ring_power_ratio_mid1",
    "acquired_bin_nrmse",
    "unacquired_bin_nrmse",
)
_NAMES = ("psnr", *_JUDGE)


def _complex(*shape: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _interleaved(k: torch.Tensor) -> torch.Tensor:
    b, c, h, w = k.shape
    return torch.view_as_real(k).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w)


def _maps(*, blind_corner: bool) -> torch.Tensor:
    """Smooth unit-RSS maps; ``blind_corner`` leaves one corner to the dropped coil alone."""
    y, x = torch.meshgrid(torch.arange(_N) / _N, torch.arange(_N) / _N, indexing="ij")
    centres = ((0.2, 0.2), (0.2, 0.8), (0.8, 0.2), (0.8, 0.8))
    maps = torch.stack(
        [
            torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 0.3) * torch.exp(1j * (cy + 2 * cx) * y)
            for cy, cx in centres
        ]
    ).to(torch.complex64)
    if blind_corner:
        maps[:3, _N // 2 :, _N // 2 :] = 0
    return unit_coil_rss(maps.expand(_B, -1, -1, -1).clone())


def _object() -> torch.Tensor:
    return _complex(_B, 1, _N, _N, seed=7)


def _keep() -> torch.Tensor:
    return _KEEP.expand(_B, _C).clone()


# --- the combine --------------------------------------------------------------------------


def test_a_perfect_subset_reconstruction_reads_as_the_full_coil_image() -> None:
    maps = _maps(blind_corner=False)
    target = fft2c(_object() * maps)
    pred = target * _KEEP.view(1, -1, 1, 1)
    views = reference_views(pred, FullCoilReference(target, _keep()), maps)
    err = (views.complex_pred - views.complex_target).abs().max() / views.complex_target.abs().max()
    assert float(err) < 1e-5


def test_at_two_of_four_coils_the_kept_support_reads_exactly_and_is_reported() -> None:
    """Outside the kept support the prediction has nothing to say; on it, a perfect subset
    reconstruction reads as the full-coil image, and the support's share is below one."""
    maps = _maps(blind_corner=True)
    keep = torch.tensor([True, True, False, False]).expand(_B, _C).clone()
    target = fft2c(_object() * maps)
    pred = target * keep[:, :, None, None]
    views = reference_views(pred, FullCoilReference(target, keep), maps)
    err = (views.complex_pred - views.complex_target).abs().max() / views.complex_target.abs().max()
    assert float(err) < 1e-5
    support = kept_support(maps, keep)
    assert not bool(views.complex_target[~support.expand_as(views.complex_target)].abs().any())
    fraction = float(kept_coverage_fraction(maps, keep))
    assert 0.0 < fraction < 0.9
    assert float(kept_coverage_fraction(maps, torch.ones(_B, _C, dtype=torch.bool))) == 1.0


def test_rows_with_the_same_error_on_their_supports_read_the_same() -> None:
    """A 2-of-4 row and a 4-of-4 row whose combined images carry the same per-pixel error on
    their kept supports must score the same; the 2-of-4 row's smaller support is no bonus."""
    maps = _maps(blind_corner=True)
    obj = torch.exp(
        1j * 2 * torch.pi * torch.rand(_B, 1, _N, _N, generator=torch.Generator().manual_seed(3))
    )
    target = fft2c(obj * maps)
    # In phase with the object: the magnitude error is 0.1 at every pixel of either support.
    delta = 0.1 * obj
    names = SimpleNamespace(get_metric_names=lambda: ["psnr", "nmse", "mse"])
    rows = {}
    for label, keep in (
        ("2of4", torch.tensor([True, True, False, False])),
        ("4of4", torch.ones(_C, dtype=torch.bool)),
    ):
        keep = keep.expand(_B, _C).clone()
        pred = fft2c((obj + delta) * maps) * keep[:, :, None, None]
        views = reference_views(pred, FullCoilReference(target, keep), maps)
        rows[label] = views.compute(names, data_range=1.0)
    assert (
        float(kept_coverage_fraction(maps, torch.tensor([True, True, False, False]).expand(_B, _C)))
        < 0.9
    )
    for name in ("psnr", "nmse", "mse"):
        assert rows["2of4"][name] == pytest.approx(rows["4of4"][name], rel=1e-4), name


def test_kept_maps_renormalised_alone_score_a_coverage_shading() -> None:
    """PLANTED: unit-RSS maps over the kept coils return rho * |S_kept|, not rho."""
    maps = _maps(blind_corner=False)
    target = fft2c(_object() * maps)
    pred = target * _KEEP.view(1, -1, 1, 1)
    kept = unit_coil_rss(maps * _KEEP.view(1, -1, 1, 1))
    literal = sense_adjoint(pred, smaps=kept)
    full = sense_adjoint(target, smaps=maps)
    assert float((literal - full).abs().max() / full.abs().max()) > 0.05


def test_without_maps_the_reference_cannot_be_combined() -> None:
    maps = _maps(blind_corner=False)
    target = fft2c(_object() * maps)
    with pytest.raises(ValueError, match="estimation returned none"):
        reference_views(target, FullCoilReference(target, _keep()), None)


# --- reading the batch -------------------------------------------------------------------


def _config(reference: str = "full", eval_keep: list[int] | None = (0, 1, 2)) -> SimpleNamespace:
    keep = None if eval_keep is None else list(eval_keep)
    coils = CoilsConfigSchema(
        eval_keep=keep, **({} if keep is None else {"eval_keep_reference": reference})
    )
    return SimpleNamespace(data=SimpleNamespace(coils=coils))


def test_an_all_coils_pass_under_full_still_takes_the_reference() -> None:
    """Every eval_keep row is scored the same way, the one that keeps every coil included."""
    like = _interleaved(_complex(_B, _C, _N, _N, seed=1))
    every = torch.ones(_B, _C, dtype=torch.bool)
    batch = {FULL_COIL_REFERENCE_KEY: like.clone(), COIL_KEEP_KEY: every}
    ref = full_coil_reference(batch, like, _config())
    assert ref is not None and bool(ref.keep.all())
    assert full_coil_reference({}, like, SimpleNamespace()) is None


def test_the_reference_is_served_in_the_target_layout_and_depth() -> None:
    like = _interleaved(_complex(_B * 3, _C, _N, _N, seed=1))
    served = _complex(_B, _C, _N, _N, 3, seed=2)  # complex, TorchIO depth last
    ref = full_coil_reference(
        {FULL_COIL_REFERENCE_KEY: served, COIL_KEEP_KEY: _keep()}, like, _config()
    )
    assert ref is not None and ref.kspace.shape == like.shape and ref.keep.shape == (_B * 3, _C)
    assert torch.equal(ref.kspace[1], _interleaved(served[..., 1])[0])


@pytest.mark.parametrize(
    ("batch_keys", "reference", "match"),
    [
        ((COIL_KEEP_KEY,), "full", "carries no 'target_full_coil'"),
        ((COIL_KEEP_KEY, FULL_COIL_REFERENCE_KEY), "subset", "eval_keep_reference='subset'"),
        ((FULL_COIL_REFERENCE_KEY,), "full", "without 'coil_keep'"),
    ],
)
def test_a_batch_that_disagrees_with_the_declaration_raises(batch_keys, reference, match) -> None:
    like = _interleaved(_complex(_B, _C, _N, _N, seed=1))
    tensors = {COIL_KEEP_KEY: _keep(), FULL_COIL_REFERENCE_KEY: like.clone()}
    with pytest.raises(ValueError, match=match):
        full_coil_reference({k: tensors[k] for k in batch_keys}, like, _config(reference))


def test_a_reference_without_an_eval_keep_pass_raises() -> None:
    """``eval_keep_full`` decides the reference arm: the default ``full`` alone is not one."""
    like = _interleaved(_complex(_B, _C, _N, _N, seed=1))
    batch = {COIL_KEEP_KEY: _keep(), FULL_COIL_REFERENCE_KEY: like.clone()}
    with pytest.raises(ValueError, match="eval_keep=None"):
        full_coil_reference(batch, like, _config(eval_keep=None))


def test_provenance_names_the_reference_of_each_family() -> None:
    full, subset = reference_families("full"), reference_families("subset")
    assert full.keys() == subset.keys()
    assert full["image_metrics"].startswith("full-coil target")
    assert full["zero_filled_baseline"] == full["image_metrics"]
    for family in ("loss", "per_coil_kspace_metrics", "measurement_aware_functionals"):
        assert full[family] == subset[family] == "kept coils of the target"
    assert full["measured_map_family"].startswith("full-coil target")
    assert set(subset.values()) == {"kept coils of the target"}
    with pytest.raises(ValueError, match="eval_keep_reference"):
        reference_families("all")


# --- the consumer ------------------------------------------------------------------------


def _case() -> dict[str, torch.Tensor]:
    maps = _maps(blind_corner=True)
    target = fft2c(_object() * maps)
    keep = _KEEP.view(1, -1, 1, 1)
    mask = torch.zeros(_B, 1, _N, _N)
    mask[..., ::4, :] = 1.0
    mask[..., _N // 2 - 1 : _N // 2 + 1, :] = 1.0
    noise = 0.05 * _complex(_B, _C, _N, _N, seed=3)
    return {
        "full": target,
        "target": target * keep,
        "pred": (target + noise) * keep,
        "measured": target * mask * keep,
        "heldout_a": (target + 0.3 * _complex(_B, _C, _N, _N, seed=4)) * keep,
        "heldout_b": (target + 0.3 * _complex(_B, _C, _N, _N, seed=5)) * keep,
        "maps": maps,
        # What the val path estimates from the masked input: unit RSS over the kept coils.
        "kept_maps": unit_coil_rss(maps * keep),
        "mask": mask,
    }


def _host(
    case: dict[str, torch.Tensor],
    reference: str,
    *,
    measmaps: bool = False,
    transform: str = "ifft_sense_adjoint",
) -> MagicMock:
    mock = MagicMock()
    mock.config = SimpleNamespace(
        metrics=None,
        validation=SimpleNamespace(
            scoring=SimpleNamespace(
                enable_image_metrics=True,
                domain="image",
                output_transform=transform,
                measurement_maps="metrics" if measmaps else "off",
            )
        ),
        model=SimpleNamespace(model_type="kspace_cold_diffusion", input_type="kspace"),
        data=SimpleNamespace(
            processing=DataProcessingConfigSchema(
                enable_kspace_normalization=True, enable_log_scaling=False
            ),
            coils=CoilsConfigSchema(eval_keep=[0, 1, 2], eval_keep_reference=reference),
        ),
    )
    mock._is_cold_diffusion = MagicMock(return_value=True)
    # A Cartesian arm: a bare MagicMock answers truthy and relabels every column off-grid.
    mock._process_degrades_off_grid = MagicMock(return_value=False)
    mock._metric_transform_views = MethodType(MetricsMixin._metric_transform_views, mock)
    mock._apply_metric_transforms = MethodType(MetricsMixin._apply_metric_transforms, mock)
    mock._measurement_aware_metrics = MethodType(
        DiffusionTrainingStrategy._measurement_aware_metrics, mock
    )
    mock._MEASUREMENT_AWARE_METRICS = DiffusionTrainingStrategy._MEASUREMENT_AWARE_METRICS
    mock._K_SPACE_METRICS = DiffusionTrainingStrategy._K_SPACE_METRICS
    mock._select_batch_compatible_smaps = lambda batch: case["kept_maps"][:batch]
    mock._measure_prediction_scale = lambda pred, target: {
        "pred_above_target_fraction": 0.0,
        "target_abs_max": 1.0,
        "pred_target_scale_ratio": 1.0,
    }
    mock._convert_metrics_to_floats = lambda d: d
    mock._PRED_SCALE_WARN_FRACTION = DiffusionTrainingStrategy._PRED_SCALE_WARN_FRACTION
    mock._ZF_BASELINE_METRICS = DiffusionTrainingStrategy._ZF_BASELINE_METRICS
    mock.validation_metrics_computer = ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name(n) for n in _NAMES])
    )
    mock._zf_measurement = _interleaved(case["measured"])
    mock._rung_mask = case["mask"]
    mock._rung_acquired = None
    mock._ensemble_members = None
    mock._rung_measured_maps = MeasuredMapStash(maps=case["kept_maps"]) if measmaps else None
    mock._rung_gain_proposals = None
    mock._scoring_unwhitener = None
    return mock


def _score(
    monkeypatch,
    case,
    reference: str,
    *,
    keep: torch.Tensor | None = None,
    scale: float = 1.0,
    measmaps: bool = False,
    transform: str = "ifft_sense_adjoint",
) -> dict:
    patch_everywhere(
        monkeypatch, "estimate_smaps_from_measurement", lambda k, **_: case["maps"][: k.shape[0]]
    )
    batch = {
        "heldout_a": _interleaved(case["heldout_a"]),
        "heldout_b": _interleaved(case["heldout_b"]),
        "heldout_b_present": torch.ones(_B),
        COIL_KEEP_KEY: _keep() if keep is None else keep,
    }
    if reference == "full":
        batch[FULL_COIL_REFERENCE_KEY] = _interleaved(case["full"])
    out = DiffusionTrainingStrategy._compute_validation_metrics(
        _host(case, reference, measmaps=measmaps, transform=transform),
        _interleaved(case["pred"]),
        _interleaved(case["target"]),
        _interleaved(case["measured"]),
        torch.zeros(_B, dtype=torch.long),
        batch,
        torch.full((_B,), scale),
    )
    return {k[4:]: float(v) for k, v in out.items() if k.startswith("val_")}


def test_an_all_coils_row_under_full_is_scored_through_the_reference(monkeypatch) -> None:
    """The all-coils row reads the same path as the subset rows: the coverage column is 1."""
    case = _case()
    case.update(target=case["full"], pred=case["full"], kept_maps=case["maps"])
    calls: list[int] = []
    real = metrics_image.reference_views
    patch_everywhere(monkeypatch, "reference_views", lambda *a, **k: calls.append(1) or real(*a, **k))
    full = _score(monkeypatch, case, "full", keep=torch.ones(_B, _C, dtype=torch.bool))
    assert calls and full["kept_coverage_fraction"] == pytest.approx(1.0)
    assert full["psnr"] > 80.0


def test_a_perfect_subset_reconstruction_reads_as_the_full_coil_image_on_the_kept_support(
    monkeypatch,
) -> None:
    case = _case()
    case["pred"] = case["target"]
    full = _score(monkeypatch, case, "full")
    assert full["psnr"] > 80.0
    assert 0.0 < full["kept_coverage_fraction"] < 1.0


def test_the_reference_is_denormalised_with_the_prediction(monkeypatch) -> None:
    """A non-unit kspace_scale reaches the reference too, or a perfect row reads as error."""
    case = _case()
    case["pred"] = case["target"]
    assert _score(monkeypatch, case, "full", scale=3.0)["psnr"] > 80.0


def test_the_measured_map_family_reads_the_full_coil_reference(monkeypatch) -> None:
    """A perfect kept-coil prediction combined with its measured (kept, unit-RSS) maps carries
    the kept-coverage shading against the full-coil image; against the masked target it reads
    as exact. So the family's number says which reference it was scored against."""
    case = _case()
    case["pred"] = case["target"]
    full = _score(monkeypatch, case, "full", measmaps=True)
    subset = _score(monkeypatch, case, "subset", measmaps=True)
    assert subset["psnr_measmaps"] > 80.0
    assert full["psnr_measmaps"] < 60.0
    assert full["psnr"] > 80.0


def test_only_the_full_coil_reference_moves_the_image_metrics(monkeypatch) -> None:
    """A change confined to the dropped coil of the reference moves psnr; the masked
    target, which holds none of it, cannot be what the image metrics read."""
    case = _case()
    before = _score(monkeypatch, case, "full")
    case["full"] = case["full"].clone()
    case["full"][:, 3] *= 3.0
    after = _score(monkeypatch, case, "full")
    assert after["psnr"] != pytest.approx(before["psnr"], rel=1e-3)
    for name in _JUDGE:
        assert after[name] == pytest.approx(before[name], rel=1e-6, abs=1e-9), name


def test_the_zero_filled_baseline_is_combined_like_the_prediction(monkeypatch) -> None:
    """With the prediction equal to the measurement, the two must score the same."""
    case = _case()
    case["pred"] = case["measured"]
    full = _score(monkeypatch, case, "full")
    assert full["zf_psnr"] == pytest.approx(full["psnr"], rel=1e-6)


def test_with_coils_dropped_the_per_coil_kspace_metrics_stay_on_the_kept_coils(monkeypatch) -> None:
    case = _case()
    full = _score(monkeypatch, case, "full")
    subset = _score(monkeypatch, case, "subset")
    for name in _JUDGE:
        assert full[name] == pytest.approx(subset[name], rel=1e-6, abs=1e-9), name


def test_skipping_the_reference_is_caught(monkeypatch) -> None:
    """PLANTED: a seam that never reads the reference scores what the subset pass scores."""
    case = _case()
    subset = _score(monkeypatch, case, "subset")
    patch_everywhere(monkeypatch, "full_coil_reference", lambda *_: None)
    skipped = _score(monkeypatch, case, "full")
    assert skipped["psnr"] == pytest.approx(subset["psnr"], rel=1e-6)


def test_every_kept_set_of_a_slice_is_scored_on_one_data_range(monkeypatch) -> None:
    """A bright spot only coil 3 sees falls outside the kept support when coil 3 is dropped;
    the range read off the support-zeroed target would then move with the kept set, and with
    it PSNR at equal error. Read off the full-coil image it is one range for every row."""
    case = _case()
    obj = _object()
    obj[:, :, 3 * _N // 4, 3 * _N // 4] = 20.0
    case["full"] = fft2c(obj * case["maps"])
    seen: list[float] = []
    real = metrics_passes.physical_unit_data_range
    patch_everywhere(monkeypatch, "physical_unit_data_range", lambda t: seen.append(float(real(t))) or real(t))
    for keep in ((0, 1, 2, 3), (0, 2, 3), (0, 1, 2), (1, 2)):
        mask = torch.zeros(_C, dtype=torch.bool)
        mask[list(keep)] = True
        kept = case["full"] * mask.view(1, -1, 1, 1)
        case.update(target=kept, pred=kept, measured=kept * case["mask"])
        _score(monkeypatch, case, "full", keep=mask.expand(_B, _C).clone())
    # The all-coils row's range is the oracle: its kept support covers the whole object.
    assert seen == pytest.approx([seen[0]] * 4, rel=1e-6)
    peak = float(reference_image(FullCoilReference(case["full"], _keep()), case["maps"]).max())
    assert seen[0] == pytest.approx(peak, rel=1e-6)


def test_every_kept_set_of_a_slice_is_scored_on_one_per_slice_range(monkeypatch) -> None:
    """The per-slice range (``clinical_ssim``) follows the full-coil reference, not the kept set."""
    case = _case()
    obj = _object()
    obj[:, :, 3 * _N // 4, 3 * _N // 4] = 20.0
    case["full"] = fft2c(obj * case["maps"])
    seen: list[torch.Tensor] = []
    real = metrics_merge_stage.physical_unit_slice_range_kwargs
    patch_everywhere(
        monkeypatch,
        "physical_unit_slice_range_kwargs",
        lambda t: seen.append(next(iter(real(t).values()))) or real(t),
    )
    for keep in ((0, 1, 2, 3), (0, 2, 3), (0, 1, 2), (1, 2)):
        mask = torch.zeros(_C, dtype=torch.bool)
        mask[list(keep)] = True
        kept = case["full"] * mask.view(1, -1, 1, 1)
        case.update(target=kept, pred=kept, measured=kept * case["mask"])
        _score(monkeypatch, case, "full", keep=mask.expand(_B, _C).clone())
    assert len(seen) == 4
    for row in seen[1:]:
        torch.testing.assert_close(row, seen[0])
    ref = reference_image(FullCoilReference(case["full"], _keep()), case["maps"])
    torch.testing.assert_close(seen[0], ref.reshape(_B, -1).amax(dim=1))


def test_a_full_reference_scored_without_the_sense_adjoint_raises(monkeypatch) -> None:
    """The full-coil target pairs only with the SENSE adjoint of the prediction."""
    with pytest.raises(ValueError, match="has no such pairing"):
        _score(monkeypatch, _case(), "full", transform="sense_magnitude")
