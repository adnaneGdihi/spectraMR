"""The baselines are validated on the cohort's masks, scale and metric names -- observed.

The comparability proof is :func:`test_rung_masks_equal_the_cohort_reference_bin_for_bin`:
the cohort reference arm loads multi-coil k-space and finds its acquired lines by their
exact zeros, while the baseline arms load the RSS-combined image, whose k-space has no
zeros left, beside the support the dataset measured before combining. Both masks are built
from one synthetic multi-coil acquisition, each the way its own arm sees it, and must agree
on every bin, for a centred and an off-centre band.
"""

from __future__ import annotations

import pytest
import torch
from spectramr_baselines.strategy import build_scoring_ladder

from spectramr.core.cascade_levels import CASCADE_ID_COLUMNS
from spectramr.core.validation_fingerprint import FINGERPRINT_KEY, input_checksum
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.diffusion.cold_rung import rung_mask
from tests.unit.plugins.baselines._cohort import (
    BANDS,
    METRICS,
    OFF_CENTRE,
    REFERENCE_ARM,
    Spy,
    baseline_input,
    batch_fields,
    ladder_config,
    make_strategy,
    multicoil,
    scoring_ladder_yaml,
    validate,
)


@pytest.fixture(scope="module")
def reference_process():
    """The cohort reference arm's own process, built as its generator builds it."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.models.diffusion.forward_process_registry import build_forward_process
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    ref = TrainingSettings.from_yaml(str(REFERENCE_ARM))
    kwargs = resolve_undersampling_kwargs(
        ref.undersampling,
        ref.model.model_kwargs,
        phase_encode_axis=ref.data.acquisition.phase_encode_axis,
    )
    return build_forward_process(
        ref.model.model_kwargs.get("kspace_process_type", "cartesian_mask"),
        num_timesteps=ref.training.diffusion.timesteps,
        **kwargs,
    )


@pytest.mark.parametrize("bands", [BANDS, OFF_CENTRE], ids=["centred", "off_centre"])
def test_rung_masks_equal_the_cohort_reference_bin_for_bin(
    monkeypatch, reference_process, bands
) -> None:
    kspace = multicoil(bands=bands)
    spy = Spy()
    strategy = make_strategy(spy, monkeypatch, bands=bands)
    rss_input = torch.complex(*baseline_input(kspace).unbind(1)).unsqueeze(1)
    assert bool(reference_process.acquired_lines(rss_input).all()), (
        "RSS combination left exact zeros; the cohort's zero test would then apply directly"
    )

    validate(strategy, kspace, bands)

    acquired = reference_process.acquired_lines(kspace)
    assert acquired.sum(-1).tolist() == [hi - lo for lo, hi in bands.values()]
    for level, rung in zip(
        strategy.scoring_ladder.levels, strategy.scoring_ladder.rungs, strict=True
    ):
        timesteps = torch.full((2,), int(rung.timestep), dtype=torch.long)
        cohort = rung_mask(reference_process, timesteps, kspace, acquired)
        assert torch.equal(spy.masks[level], cohort[:, :1]), f"R={level}"
        kept = spy.masks[level][:, 0, 0].bool()
        assert not bool((kept & ~acquired).any()), f"R={level}: a kept line was never acquired"


def test_a_declared_count_that_disagrees_with_the_field_raises(monkeypatch) -> None:
    strategy = make_strategy(Spy(), monkeypatch, bands={"T1": (30, 226), "FLAIR": (27, 225)})
    with pytest.raises(ValueError, match="T1: declared 196, measured 195"):
        validate(strategy, multicoil())


def test_an_absent_support_field_raises(monkeypatch) -> None:
    strategy = make_strategy(Spy(), monkeypatch)
    measured = baseline_input(multicoil())
    with pytest.raises(ValueError, match="carries no 'acquired_pe_support'"):
        strategy.validation_step(
            measured, measured, batch_data={"contrast": list(BANDS)}, batch_idx=0
        )


def test_an_all_zero_slice_raises_naming_the_sample(monkeypatch) -> None:
    kspace = multicoil()
    kspace[1] = 0
    strategy = make_strategy(Spy(), monkeypatch)
    with pytest.raises(ValueError, match=r"2022_FLAIR01:0"):
        validate(strategy, kspace)


def test_only_the_declared_levels_are_scored(monkeypatch) -> None:
    spy = Spy()
    metrics = validate(make_strategy(spy, monkeypatch, levels=[2, 8]), multicoil())
    assert sorted(spy.masks) == [2, 8]
    assert {k.rsplit("_", 1)[-1] for k in metrics if k.endswith("x")} == {"2x", "8x"}


@pytest.mark.parametrize("levels", [[2], [2, 8]])
def test_an_incomplete_ladder_publishes_partial_means_only(monkeypatch, levels) -> None:
    metrics = validate(make_strategy(Spy(), monkeypatch, levels=levels), multicoil())
    assert "val_hfen_vs_zf_mean" not in metrics
    assert "val_robust_mri_psnr_mean" not in metrics
    assert metrics["val_hfen_vs_zf_mean_partial"] == pytest.approx(1.0)
    assert "val_robust_mri_psnr_mean_partial" in metrics


def test_the_default_ladder_publishes_the_cohort_means(monkeypatch) -> None:
    metrics = validate(make_strategy(Spy(), monkeypatch, levels=[2, 8, 32]), multicoil())
    assert "val_hfen_vs_zf_mean" in metrics and "val_robust_mri_psnr_mean" in metrics
    assert not any(k.endswith("_mean_partial") for k in metrics)


def test_rows_carry_the_cohort_keys_and_the_measurement_fingerprint(monkeypatch) -> None:
    spy = Spy()
    strategy = make_strategy(spy, monkeypatch)
    kspace = multicoil()
    validate(strategy, kspace)
    rows = strategy._last_cascade_rows
    assert [r["acceleration_level"] for r in rows] == [2.0, 8.0, 32.0]
    image = strategy._ensure_image_domain_target(baseline_input(kspace))
    measured_k = fft2c(torch.complex(image[:, :1], image[:, 1:]))
    for row in rows:
        assert set(CASCADE_ID_COLUMNS) - {"iteration", "epoch"} <= set(row)
        mask = spy.masks[int(row["acceleration_level"])]
        assert int(row[FINGERPRINT_KEY]) == int(input_checksum(measured_k * mask, mask))
        assert {f"val_{m}" for m in METRICS} <= set(row)


def test_metric_names_are_the_cohorts_with_zero_filled_companions(monkeypatch) -> None:
    metrics = validate(make_strategy(Spy(), monkeypatch), multicoil())
    for level in (2, 8, 32):
        for m in METRICS:
            assert f"val_{m}_{level}x" in metrics
        for m in ("robust_mri_psnr", "hfen"):
            assert f"val_zf_{m}_{level}x" in metrics
            assert metrics[f"val_zf_delta_{m}_{level}x"] == pytest.approx(0.0, abs=1e-6), (
                "the spy returns the zero-filled measurement, so it must score as one"
            )
    for m in METRICS:
        assert f"val_{m}_mean" in metrics
    assert metrics["val_hfen_vs_zf_mean"] == pytest.approx(1.0)


def test_a_second_pass_on_the_same_batch_has_the_same_fingerprints(monkeypatch) -> None:
    strategy = make_strategy(Spy(), monkeypatch)
    kspace = multicoil()
    validate(strategy, kspace)
    first = [int(r[FINGERPRINT_KEY]) for r in strategy._last_cascade_rows]
    strategy._last_cascade_rows = []
    validate(strategy, kspace)
    assert [int(r[FINGERPRINT_KEY]) for r in strategy._last_cascade_rows] == first


def test_a_refusing_adapter_fails_validation_and_leaves_train_mode(monkeypatch) -> None:
    spy = Spy(refuse=True)
    with pytest.raises(RuntimeError, match="no reverse-sampling process"):
        validate(make_strategy(spy, monkeypatch), multicoil())
    assert spy.training


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"ladder": None}, r"training\.scoring_ladder is required"),
        ({"levels": [3]}, r"R=3 names no usable rung"),
        ({"acquired_pe_lines": "measured"}, "'measured' declares none"),
    ],
)
def test_a_missing_or_unusable_ladder_raises_at_setup(config, match) -> None:
    with pytest.raises(ValueError, match=match):
        build_scoring_ladder(ladder_config(**config), None)


def test_an_unvalidated_ladder_is_refused_not_revalidated() -> None:
    """The settings schema is the one validator; a raw mapping never reached it."""
    with pytest.raises(TypeError, match="must arrive validated by the settings schema"):
        build_scoring_ladder(ladder_config(ladder=scoring_ladder_yaml()), None)


def test_an_undeclared_acquisition_raises_at_setup() -> None:
    config = ladder_config()
    config.data.acquisition = None
    with pytest.raises(ValueError, match=r"data\.acquisition is required"):
        build_scoring_ladder(config, None)


def test_a_contrast_without_a_declared_count_raises(monkeypatch) -> None:
    strategy = make_strategy(Spy(), monkeypatch)
    kspace = multicoil()
    measured = baseline_input(kspace)
    fields = {**batch_fields(kspace), "contrast": ["T1", "T2"]}
    with pytest.raises(ValueError, match=r"holds contrast\(s\) \['T2'\]"):
        strategy.validation_step(measured, measured, batch_data=fields)
