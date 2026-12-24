"""The validation forwards behind ``ring_input_noise_gain_*``: when they run, on what, and how
their outputs are scored.

The generator stub applies hard DC after a linear proposal ``A * y``: the post-DC output keeps
the measured bins, so a gain read off it would be 1, while the pre-DC proposal reads ``A``.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.data.normalization.kspace_log import compress_kspace_log
from spectramr.infrastructure.physics.coil_sensitivity import (
    prepare_smaps_for_kspace_conditioning,
)
from spectramr.infrastructure.training.strategies import input_noise_gain_seam as seam
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin

NAMES = tuple(INPUT_NOISE_GAIN_METRICS)
A = 0.25


def _computer(names) -> ValidationMetricsComputer:
    return ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name(n) for n in names])
    )


def _interleaved(k: torch.Tensor) -> torch.Tensor:
    """Complex ``[B,C,H,W]`` -> ``[B,2C,H,W]`` as ``(re0, im0, re1, im1, ...)``."""
    b, c, h, w = k.shape
    return torch.view_as_real(k).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w)


def _data(batch: int = 2, size: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    shape = (batch, 1, size, size)
    y1 = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
    y2 = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
    return y1, y2


def _rows_mask(batch: int, size: int) -> torch.Tensor:
    mask = torch.zeros(batch, 1, size, size)
    mask[..., ::2, :] = 1.0
    return mask


# --- the generation seam ---------------------------------------------------------
def _strategy(
    names=NAMES, mask: torch.Tensor | None = None, *, multistep: bool = False, maps: bool = False
) -> MagicMock:
    """A cold-branch host; its forward proposes ``A * y`` and hard-DCs the measured bins."""
    mock = MagicMock()
    mock._is_cold_diffusion.return_value = True
    mock._is_latent_diffusion.return_value = False
    mock._contrast_idx_from_batch = DiffusionTrainingStrategy._contrast_idx_from_batch
    mock._cold_rung_input_and_mask = lambda *a, **k: (
        DiffusionTrainingStrategy._cold_rung_input_and_mask(mock, *a, **k)
    )
    gen = SimpleNamespace(last_reverse_stats=None)
    if multistep:
        gen.sample = lambda *a, **k: None
    mock.generator_model = gen
    mock.config = SimpleNamespace(
        # kspace_cold_diffusion takes coil maps; diffusion_unet skips the coil-map block.
        model=SimpleNamespace(model_type="kspace_cold_diffusion" if maps else "diffusion_unet"),
        validation=SimpleNamespace(
            loader=SimpleNamespace(chunk_size=64),
            sampling=SimpleNamespace(enable_multistep_cold=multistep),
        ),
        training=None,
    )
    mock.validation_metrics_computer = _computer(names)
    mock._measurement_noise_sigma.return_value = None
    mock._acquired_plane_of.return_value = None
    mock.generate_and_process_mask.side_effect = lambda **k: (
        mask if mask is not None else torch.ones(k["target_shape"][0], 1, *k["target_shape"][2:])
    )
    mock._apply_masking_and_verify.side_effect = lambda x, m, **_: x * m
    mock._resolve_validation_sampling_steps.return_value = 4
    mock._resolve_validation_ensemble.return_value = 1
    mock.seen = []
    mock.samples = []

    def _forward(model_input, timesteps=None, is_latent_diffusion=False, gen_kwargs=None):
        mock.seen.append((model_input, gen_kwargs))
        measured = gen_kwargs["kspace_measured"]
        proposal = A * model_input[:, : measured.shape[1]]
        m = gen_kwargs["mask"].expand_as(measured)
        out = m * measured + (1 - m) * proposal
        return (out, proposal) if gen_kwargs.get("return_pre_dc") else out

    def _sample(gen_, measurement, mask_, steps, **kwargs):
        mock.samples.append(measurement)
        gen_.last_reverse_stats = {"source": float(measurement.sum())}
        return 0.5 * measurement

    mock._forward_through_model.side_effect = _forward
    mock._sample_multistep_chunked.side_effect = _sample
    return mock


def _generate(mock, inp, batch_data, *, second: bool = True) -> torch.Tensor:
    return DiffusionTrainingStrategy._generate_validation_prediction(
        mock,
        input_batch=inp,
        target_batch=inp.clone(),
        timestep=torch.ones(inp.shape[0], dtype=torch.long),
        batch_data=batch_data,
        kwargs={},
        with_second_repetition=second,
    )


def test_declared_runs_two_pre_dc_forwards_beside_the_scored_one() -> None:
    y1, y2 = _data()
    mask = _rows_mask(2, 8)
    mock = _strategy(mask=mask)
    pred = _generate(mock, _interleaved(y1), {"heldout_a": y2})
    assert len(mock.seen) == 3
    (scored_in, scored_kw), (first_in, first_kw), (second_in, second_kw) = mock.seen
    assert "return_pre_dc" not in scored_kw
    assert first_kw["return_pre_dc"] and second_kw["return_pre_dc"]
    assert torch.equal(first_in, scored_in)
    # Same rung mask and conditioning; only the measurement differs.
    assert torch.equal(second_in, _interleaved(y2) * mask)
    assert torch.equal(second_kw["kspace_measured"], second_in)
    assert second_kw["mask"] is first_kw["mask"] is scored_kw["mask"]
    first, second = mock._rung_gain_proposals
    assert torch.equal(first, A * first_in) and torch.equal(second, A * second_in)
    # The scored prediction is the post-DC output, untouched by the gain.
    assert torch.equal(pred * mask, scored_in * mask)


@pytest.mark.parametrize(
    ("names", "second"), [(("psnr",), True), (NAMES, False)], ids=["undeclared", "unscored-call"]
)
def test_no_extra_forward_unless_declared_and_scored(names, second) -> None:
    y1, y2 = _data()
    mock = _strategy(names=names)
    _generate(mock, _interleaved(y1), {"heldout_a": y2}, second=second)
    assert len(mock.seen) == 1
    assert mock._rung_gain_proposals is None


def test_heldout_equal_to_the_input_reproduces_the_first_proposal_bitwise() -> None:
    """PLANTED against any layout or scale divergence between the two repetitions' paths."""
    y1, _ = _data()
    mock = _strategy()
    _generate(mock, _interleaved(y1), {"heldout_a": y1.clone()})
    assert torch.equal(mock.seen[1][0], mock.seen[2][0])
    first, second = mock._rung_gain_proposals
    assert torch.equal(first, second)


def test_a_rung_without_gain_forwards_does_not_inherit_the_previous_one() -> None:
    y1, y2 = _data()
    mock = _strategy()
    _generate(mock, _interleaved(y1), {"heldout_a": y2})
    assert mock._rung_gain_proposals is not None
    _generate(mock, _interleaved(y1), {"heldout_a": y2}, second=False)
    assert mock._rung_gain_proposals is None


def test_multistep_runs_the_reverse_loop_once_and_keeps_its_telemetry() -> None:
    """PLANTED: a second reverse loop on y2 would overwrite ``last_reverse_stats``."""
    y1, y2 = _data()
    plain = _strategy(names=("psnr",), multistep=True)
    pred_plain = _generate(plain, _interleaved(y1), {"heldout_a": y2})
    declared = _strategy(multistep=True)
    pred = _generate(declared, _interleaved(y1), {"heldout_a": y2})
    assert len(declared.samples) == len(plain.samples) == 1
    assert declared.generator_model.last_reverse_stats == plain.generator_model.last_reverse_stats
    assert torch.equal(pred, pred_plain)
    # The gain comes from the two single-step pre-DC proposals at the rung.
    assert [kw.get("return_pre_dc") for _, kw in declared.seen] == [True, True]
    assert declared._rung_gain_proposals is not None


def test_the_coil_map_branch_conditions_the_second_proposal_like_the_first() -> None:
    y1, y2 = _data()
    maps = torch.complex(torch.rand(2, 1, 8, 8) + 0.5, torch.zeros(2, 1, 8, 8))
    mock = _strategy(maps=True)
    mock._smaps_from_measured_input = lambda inp: maps
    _generate(mock, _interleaved(y1), {"heldout_a": y2})
    (_, scored_kw), (first_in, _), (second_in, second_kw) = mock.seen
    assert second_in.shape == first_in.shape == (2, 4, 8, 8)
    second = _interleaved(y2)
    assert torch.equal(second_in[:, :2], second)
    # The maps the strategy concatenates are the real-stacked ones, level-matched to y2.
    stacked = torch.view_as_real(maps).permute(0, 1, 4, 2, 3).reshape(2, -1, 8, 8)
    expected, _ = prepare_smaps_for_kspace_conditioning(stacked, second, channel_dim=1)
    assert torch.equal(second_in[:, 2:], expected)
    assert second_kw["smaps"] is scored_kw["smaps"]


def test_declared_without_the_repetition_or_on_an_off_grid_process_raises() -> None:
    y1, _ = _data()
    with pytest.raises(ValueError, match="heldout_a"):
        _generate(_strategy(), _interleaved(y1), {})
    with pytest.raises(ValueError, match="off the sampling grid"):
        seam.second_measurement(
            {"heldout_a": y1},
            _interleaved(y1),
            torch.ones(2, 1, 8, 8),
            SimpleNamespace(degrades_off_grid=True),
        )


def test_a_generator_that_ignores_return_pre_dc_raises() -> None:
    with pytest.raises(TypeError, match="pre-DC"):
        seam.pre_dc_proposal(torch.zeros(1))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"exposes_pre_dc": False}, "pre-DC"),
        ({"owns_validation": True}, "score-SDE"),
        ({"own_validation_path": True}, "overrides"),
    ],
)
def test_an_unscorable_gain_is_refused_at_strategy_build(kwargs, match) -> None:
    base = {"exposes_pre_dc": True, "owns_validation": False, "own_validation_path": False}
    seam.refuse_unscorable_gain(declared=True, **base)
    seam.refuse_unscorable_gain(declared=False, **{**base, **kwargs})
    with pytest.raises(ValueError, match=match):
        seam.refuse_unscorable_gain(declared=True, **{**base, **kwargs})


def test_the_build_gate_reads_the_scoring_list() -> None:
    declared = SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=[NAMES[0]]))
    )
    other = SimpleNamespace(validation=SimpleNamespace(scoring=SimpleNamespace(compute=["psnr"])))
    assert seam.gain_declared_in(declared) and not seam.gain_declared_in(other)


def test_the_complex_kspace_strategy_counts_as_its_own_validation_path() -> None:
    from spectramr.infrastructure.training.strategies.complex_kspace_diffusion_strategy import (
        ComplexKspaceDiffusionStrategy,
    )

    own = ComplexKspaceDiffusionStrategy._generate_validation_prediction
    assert own is not DiffusionTrainingStrategy._generate_validation_prediction


def test_the_zero_filled_baseline_is_its_own_first_proposal() -> None:
    refs = {"heldout_a": torch.ones(1), "heldout_b": torch.zeros(1)}
    pair = (torch.full((1,), 3.0), torch.full((1,), 2.0))
    model, zero_filled = seam.gain_references(refs, pair)
    assert model["gain_first"] is pair[0] and model["pred_alt"] is pair[1]
    assert "gain_first" not in zero_filled and zero_filled["pred_alt"] is refs["heldout_a"]
    assert seam.gain_references(refs, None) == (refs, refs)


# --- the scoring seam ------------------------------------------------------------
def _host() -> DiffusionTrainingStrategy:
    host = DiffusionTrainingStrategy.__new__(DiffusionTrainingStrategy)
    host._select_batch_compatible_smaps = lambda batch: None
    host.logging_service = SimpleNamespace(log_warning=lambda msg: None)
    return host


def test_the_measurement_aware_seam_scores_the_pre_dc_pair_not_the_prediction() -> None:
    """The post-DC prediction (gain 1 on measured bins) is not what the gain reads."""
    y1, y2 = _data(batch=4, size=16)
    mask = _rows_mask(4, 16)
    measured = _interleaved(y1) * mask
    post_dc = measured + (1 - mask) * A * _interleaved(y1)
    model_refs, zf_refs = seam.gain_references(
        {"heldout_a": _interleaved(y2)}, (A * measured, A * _interleaved(y2) * mask)
    )
    computer = _computer(NAMES)
    model = _host()._measurement_aware_metrics(
        post_dc, _interleaved(y1), measured, computer, mask, references=model_refs
    )
    zf = _host()._measurement_aware_metrics(
        measured, _interleaved(y1), measured, computer, mask, references=zf_refs
    )
    for name in NAMES:
        assert model[f"{name}_den"] > 0
        assert model[name] == pytest.approx(A, rel=1e-5)
        assert zf[name] == pytest.approx(1.0, rel=1e-5)


def test_without_gain_proposals_the_seam_asks_for_no_gain() -> None:
    """The t=0 probe: no proposals, so no gain column and no sums, not a raise."""
    y1, y2 = _data()
    measured = _interleaved(y1)
    out = _host()._measurement_aware_metrics(
        measured,
        measured,
        measured,
        _computer(NAMES),
        torch.ones(2, 1, 8, 8),
        references={"heldout_a": _interleaved(y2)},
    )
    assert not any(k.startswith("ring_input_noise_gain") for k in out)


def _consumer_host(proposals, measured, mask) -> MagicMock:
    """A host for the real ``_compute_validation_metrics`` on a log-scaled, scaled arm."""
    mock = MagicMock()
    mock.config = SimpleNamespace(
        metrics=None,
        validation=SimpleNamespace(
            scoring=SimpleNamespace(
                enable_image_metrics=True,
                domain="image",
                output_transform="ifft_sense_adjoint",
                measurement_maps="off",
            )
        ),
        model=SimpleNamespace(model_type="kspace_cold_diffusion", input_type="kspace"),
        data=SimpleNamespace(
            processing=DataProcessingConfigSchema(
                enable_kspace_normalization=True, enable_log_scaling=True
            )
        ),
    )
    mock._is_cold_diffusion = MagicMock(return_value=True)
    mock._metric_transform_views = MethodType(MetricsMixin._metric_transform_views, mock)
    mock._apply_metric_transforms = MethodType(MetricsMixin._apply_metric_transforms, mock)
    mock._measurement_aware_metrics = MethodType(
        DiffusionTrainingStrategy._measurement_aware_metrics, mock
    )
    mock._MEASUREMENT_AWARE_METRICS = DiffusionTrainingStrategy._MEASUREMENT_AWARE_METRICS
    mock._K_SPACE_METRICS = DiffusionTrainingStrategy._K_SPACE_METRICS
    mock._process_degrades_off_grid = lambda: False  # a Cartesian arm: the mask is the measured support
    mock._select_batch_compatible_smaps = lambda batch: torch.ones(
        batch, 1, *measured.shape[-2:], dtype=torch.complex64
    )
    mock._measure_prediction_scale = lambda pred, target: {
        "pred_above_target_fraction": 0.0,
        "target_abs_max": 1.0,
        "pred_target_scale_ratio": 1.0,
    }
    mock._convert_metrics_to_floats = lambda d: d
    mock._PRED_SCALE_WARN_FRACTION = DiffusionTrainingStrategy._PRED_SCALE_WARN_FRACTION
    mock._ZF_BASELINE_METRICS = DiffusionTrainingStrategy._ZF_BASELINE_METRICS
    mock.validation_metrics_computer = _computer(["psnr", *NAMES])
    mock._zf_measurement = measured
    mock._rung_mask = mask
    mock._rung_acquired = None
    mock._ensemble_members = None
    mock._rung_measured_maps = None
    mock._rung_gain_proposals = proposals
    return mock


def _compressed(k: torch.Tensor) -> torch.Tensor:
    return compress_kspace_log(_interleaved(k), channel_dim=1)


def test_the_production_consumer_decompresses_and_rescales_the_proposals() -> None:
    """PLANTED: dropping the proposals from the shared decompression, or their ``denom_scale``,
    moves the value off ``A`` (log1p is nonlinear; the scale is 3)."""
    y1, y2 = _data(batch=2, size=16)
    y1, y2 = 0.5 * y1, 0.5 * y2
    mask = _rows_mask(2, 16)
    proposals = (_compressed(A * y1 * mask), _compressed(A * y2 * mask))
    host = _consumer_host(proposals, _compressed(y1 * mask), mask)
    out = DiffusionTrainingStrategy._compute_validation_metrics(
        host,
        _compressed(y1),
        _compressed(y1),
        _compressed(y1),
        torch.zeros(2, dtype=torch.long),
        {"heldout_a": _compressed(y2)},
        torch.full((2,), 3.0),
    )
    for name in NAMES:
        assert out[f"val_{name}"] == pytest.approx(A, rel=1e-4), name
        assert out[f"val_zf_{name}"] == pytest.approx(1.0, rel=1e-4), name


def test_the_consumer_refuses_a_declared_gain_without_proposals() -> None:
    y1, _ = _data(batch=2, size=16)
    mask = _rows_mask(2, 16)
    host = _consumer_host(None, _interleaved(y1) * mask, mask)
    with pytest.raises(RuntimeError, match="no second forward"):
        DiffusionTrainingStrategy._compute_validation_metrics(
            host,
            _interleaved(y1),
            _interleaved(y1),
            _interleaved(y1),
            torch.zeros(2, dtype=torch.long),
            {},
            torch.ones(2),
        )
