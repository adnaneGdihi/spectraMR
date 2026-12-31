"""Tests for :mod:`spectramr.infrastructure.training.strategies.mixins.kspace`.

Focused on :meth:`KspaceMixin._prepare_model_input` domain classification.

Regression anchor (2026-06-28): the entire ``experiment_11`` k-space cohort
delivers **8-channel real-stacked** multi-coil k-space (4 coils x real/imag;
``cross_contrast`` = 16-ch). The classifier previously treated k-space input as
k-space only for complex-typed OR exactly 2-channel real tensors, so the 8/16-ch
arms were misclassified as *image* and an extra ``fft2c`` was applied. A second
forward FFT reflects the signal (``F{F{img}} = img(-x)``) -> the model's
"prepared k-space" became a 180-deg-rotated image (the "doubled brain"). These
tests pin the passthrough so no double-FFT can recur.
"""

import pytest
import torch

from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin


class _StubConfigModel:
    def __init__(self, model_domain: str, input_type: str) -> None:
        self.model_domain = model_domain
        self.input_type = input_type


class _StubConfig:
    def __init__(self, model_domain: str, input_type: str) -> None:
        self.model = _StubConfigModel(model_domain, input_type)


class _Harness(KspaceMixin):
    """Minimal carrier exposing only what ``_prepare_model_input`` reads."""

    def __init__(self, model_domain: str, input_type: str) -> None:
        self.config = _StubConfig(model_domain, input_type)
        self.device = torch.device("cpu")


def test_eight_channel_real_kspace_is_passthrough_no_double_fft():
    """8-ch real-stacked k-space with input_type=kspace must NOT be FFT'd."""
    h = _Harness(model_domain="kspace", input_type="kspace")
    x = torch.randn(1, 8, 16, 16)  # 4 coils x (real, imag)
    out = h._prepare_model_input(x)
    # Passthrough: identical object/values, no extra fft2c applied.
    assert out.shape == x.shape
    assert torch.equal(out, x)


def test_sixteen_channel_real_kspace_is_passthrough():
    """cross_contrast 16-ch real-stacked k-space must also pass through."""
    h = _Harness(model_domain="kspace", input_type="kspace")
    x = torch.randn(1, 16, 16, 16)
    out = h._prepare_model_input(x)
    assert torch.equal(out, x)


def test_a_five_d_real_kspace_volume_is_passthrough():
    """``(B, C, H, W, D)`` real-stacked k-space; classifying only 4-D fft2c'd it over (W, D)."""
    h = _Harness(model_domain="kspace", input_type="kspace")
    x = torch.randn(2, 8, 16, 12, 1)
    assert torch.equal(h._prepare_model_input(x), x)


def test_a_five_d_kspace_volume_into_an_image_model_is_refused():
    """ifft2c would transform (W, D), so the volume is refused rather than mis-transformed."""
    h = _Harness(model_domain="image", input_type="kspace")
    with pytest.raises(ValueError, match="k-space volume"):
        h._prepare_model_input(torch.randn(2, 8, 16, 12, 1))


def test_two_channel_real_kspace_still_passthrough():
    """Regression guard: the original 2-ch behaviour is preserved."""
    h = _Harness(model_domain="kspace", input_type="kspace")
    x = torch.randn(1, 2, 16, 16)
    out = h._prepare_model_input(x)
    assert torch.equal(out, x)


def test_image_input_to_kspace_model_still_transforms():
    """input_type=image into a k-space model must still get fft2c'd.

    Guards against over-broadening the passthrough: a genuine image-domain
    real/imag tensor declared ``input_type: image`` must NOT be treated as
    k-space, so the legitimate ``image_to_kspace`` transform still fires.
    """
    h = _Harness(model_domain="kspace", input_type="image")
    x = torch.randn(1, 8, 16, 16)
    out = h._prepare_model_input(x)
    # Transform applied -> not the identity tensor.
    assert not (out.shape == x.shape and torch.equal(out, x))


# ---------------------------------------------------------------------------
# setup_kspace_components: the accelerator kwargs it hands the mask generator
#
# Regression anchor (2026-08-16): a 1-rank probe of
# ``experiment_11_attention_none`` trained fine and then raised at the first
# validation step, when the strategy's generator lazily built its accelerator:
#
#     TypeError: ['adaptive', 'enable_dynamic_mask', ..., 'mask_seed', ...,
#     'use_gradient_checkpointing'] is not read by any registered k-space
#     accelerator, so DensityNestedKSpaceAccelerator would silently discard it.
#
# The mixin dumped the whole frozen ``AccelerationConfigSchema`` and removed
# exactly one key, so every schema default rode along and ``mask_seed`` was
# never translated to the accelerator's ``seed``. Training never noticed:
# masks arrive with the batch there, so the accelerator is not constructed
# until validation asks for one.
# ---------------------------------------------------------------------------


class _StubEnv:
    def __init__(self, generator) -> None:
        self.generator = generator


class _AccelHarness(KspaceMixin):
    """Carrier exposing only what ``setup_kspace_components`` reads."""

    def __init__(self, generator) -> None:
        from types import SimpleNamespace

        self.config = SimpleNamespace(
            physics=None,
            model=SimpleNamespace(model_type="kspace_cold_diffusion"),
        )
        self.env = _StubEnv(generator)
        self.device = torch.device("cpu")

    def _is_cold_diffusion(self) -> bool:
        return True


def _exp11_acceleration():
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    return AccelerationConfigSchema(
        acceleration_type="density_nested",
        base_acceleration=2.0,
        max_acceleration=32.0,
        center_fraction=0.08,
        min_center_fraction=0.02,
        acceleration_range=[2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0],
        mask_direction="phase",
        schedule_type="step",
        mask_seed=42,
        enforce_nested=True,
        enable_dynamic_mask=True,
    )


def _model_with_process(undersampling=None, *, timesteps: int = 28):
    """A stand-in for ``KSpaceColdDiffusionGenerator``, built the same way.

    The constructor resolves ``undersampling:`` through
    ``resolve_undersampling_kwargs`` and hands the result to
    ``KSpaceUndersamplingProcess``; reproducing exactly that here is what makes
    the borrow assertions below statements about the production handoff rather
    than about a mock.
    """
    from types import SimpleNamespace

    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
        resolve_undersampling_kwargs,
    )

    # ``phase_encode_axis`` rides in the generator's kwargs, as
    # ``resolve_generator_kwargs`` injects it from ``data.acquisition``.
    process = KSpaceUndersamplingProcess(
        num_timesteps=timesteps,
        **resolve_undersampling_kwargs(undersampling or {}, {"phase_encode_axis": -1}),
    )
    return SimpleNamespace(dc_layer=None, kspace_process=process)


def test_the_strategy_borrows_the_models_generator_rather_than_building_one():
    """THE pin for #2056. Two instances is the defect, not two log lines.

    They agreed on every accelerator kwarg -- both sides translate the same
    block through the same allowlist -- so the duplication was invisible except
    as ``Creating Accelerator`` appearing twice. Identity is the only assertion
    that a value comparison cannot pass by coincidence.
    """
    model = _model_with_process(_exp11_acceleration())
    h = _AccelHarness(model)
    h.setup_kspace_components()
    assert h.mask_generator is model.kspace_process.mask_generator


def test_one_accelerator_is_constructed_however_many_sides_ask_for_it(caplog):
    """The duplicate log line the cluster run showed, pinned as a count.

    ``_get_accelerator`` is lazy and memoises per pattern, so one shared
    generator logs once no matter how many callers materialise it; two
    generators log twice with byte-identical params, which is exactly what
    job 8592576 printed.
    """
    import logging

    model = _model_with_process(_exp11_acceleration())
    h = _AccelHarness(model)
    h.setup_kspace_components()

    with caplog.at_level(logging.INFO, logger="spectramr.infrastructure.physics.sampling"):
        h.mask_generator._get_accelerator(None)
        model.kspace_process.mask_generator._get_accelerator(None)

    created = [r for r in caplog.records if "Creating Accelerator" in r.getMessage()]
    assert len(created) == 1, f"expected one accelerator, got {len(created)}"


def test_a_ddp_wrapped_generator_is_unwrapped_before_the_lookup():
    """``kspace_process`` hangs off the module, not off the DDP wrapper.

    Without the unwrap the attribute lookup misses under distributed training
    and every multi-GPU cold-diffusion arm would hit the raise below.
    """
    from types import SimpleNamespace

    model = _model_with_process(_exp11_acceleration())
    wrapped = SimpleNamespace(module=model, dc_layer=None)
    h = _AccelHarness(wrapped)
    h.setup_kspace_components()
    assert h.mask_generator is model.kspace_process.mask_generator


def test_a_generator_without_a_process_raises_rather_than_building_a_second():
    """Non-negotiable 3. Falling back is what put two owners here."""
    from types import SimpleNamespace

    h = _AccelHarness(SimpleNamespace(dc_layer=None))
    with pytest.raises(ValueError, match="kspace_process"):
        h.setup_kspace_components()


def test_validation_accelerator_constructs_from_a_real_arm_config():
    """The exact construction that raised on the cluster must still succeed.

    ``_get_accelerator`` is where the kwargs are finally splatted, so calling it
    is the assertion -- the vocabulary gate raises on any unread name.
    """
    h = _AccelHarness(_model_with_process(_exp11_acceleration()))
    h.setup_kspace_components()
    assert h.mask_generator._get_accelerator(None) is not None


def test_mask_seed_reaches_the_accelerator_as_seed():
    """``seed=None`` would send masking to the global RNG (issue #1059).

    The cascade then re-draws a fresh permutation per call instead of
    truncating one fixed ranking, so ``M_{t+1} subset-of M_t`` no longer holds
    -- which cold diffusion's forward process assumes.
    """
    h = _AccelHarness(_model_with_process(_exp11_acceleration()))
    h.setup_kspace_components()
    assert h.mask_generator._accelerator_kwargs["seed"] == 42
    assert h.mask_generator._get_accelerator(None).seed == 42


def test_unread_schema_defaults_are_not_forwarded():
    """Anti-vacuity for the test above: a dump-and-filter would carry these."""
    h = _AccelHarness(_model_with_process(_exp11_acceleration()))
    h.setup_kspace_components()
    kwargs = h.mask_generator._accelerator_kwargs
    for junk in (
        "mixed_precision",
        "use_compile",
        "use_distributed",
        "gradient_accumulation_steps",
        "ground_truth_folder",
        "schedule_steps",
        "enable_dynamic_mask",
        "acceleration_type",
        "mask_seed",
    ):
        assert junk not in kwargs, f"{junk} would reach the accelerator"


def test_declared_values_survive_the_handoff():
    """Borrowing must not cost the arm its ladder.

    Filtering alone could pass the two tests above while dropping real values,
    and a borrow could pass the identity test while the MODEL's generator was
    the one built wrong.
    """
    h = _AccelHarness(_model_with_process(_exp11_acceleration()))
    h.setup_kspace_components()
    kwargs = h.mask_generator._accelerator_kwargs
    assert h.mask_generator.num_timesteps == 28, "the arm's schedule length must survive"
    assert h.mask_generator.default_pattern == "density_nested"
    assert kwargs["max_acceleration"] == 32.0
    assert kwargs["base_acceleration"] == 2.0
    assert kwargs["min_center_fraction"] == 0.02
    assert kwargs["acceleration_schedule"] == "step"
    assert kwargs["mask_direction"] == "phase"
    assert kwargs["phase_encode_axis"] == -1
    assert kwargs["enforce_nested"] is True
    assert kwargs["acceleration_range"] == [2.0, 4.0, 8.0, 10.0, 12.0, 16.0, 32.0]


def test_an_absent_undersampling_block_still_yields_one_owner():
    """The two sides agree even where there is nothing declared to agree on.

    This replaces a pin on the strategy's own "linear, no kwargs" default.
    That default existed to stop a strategy-side resolver from inventing a 32x
    ladder for an arm that declared none; with no strategy-side resolver left,
    the model's process is the only thing that can answer, and agreeing with it
    is the property worth holding.
    """
    model = _model_with_process(None)
    h = _AccelHarness(model)
    h.setup_kspace_components()
    assert h.mask_generator is model.kspace_process.mask_generator



def test_the_acceleration_log_line_stamps_the_applied_schedule_power():
    """The log line is the run's only record of the built ramp, so a declared
    ``schedule_power`` must appear there as the value the accelerator took."""
    from types import SimpleNamespace

    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    lines: list[str] = []
    h = _AccelHarness(
        _model_with_process(
            AccelerationConfigSchema(
                acceleration_type="density_nested",
                schedule_type="power_law",
                schedule_power=0.5,
                base_acceleration=1.0,
                max_acceleration=32.0,
            )
        )
    )
    h.logging_service = SimpleNamespace(
        log_info=lambda msg, **_: lines.append(msg), log_warning=lambda *a, **k: None
    )
    h.setup_kspace_components()
    stamped = [ln for ln in lines if "Acceleration config" in ln]
    assert stamped, lines
    assert "schedule=power_law" in stamped[0]
    assert "schedule_power=0.5" in stamped[0]

# ---------------------------------------------------------------------------
# _prepare_validation_data: the published scale must match the tensor it scales
#
# Regression anchor (2026-08-19): a 40-iteration cluster relaunch of
# ``experiment_11_attention_none`` trained fine and died at the first
# validation step with ``RuntimeError: The size of tensor a (36) must match
# the size of tensor b (2) at non-singleton dimension 0``.
#
# ``36 = 2 subjects x 18 slices``. ``train.py._preprocess_validation_tensor``
# flattens depth into the batch axis for ``val_batch.input``/``.target`` and
# leaves per-sample batch fields alone, so ``kspace_scale`` stayed length 2.
# This method sized ``scale_factor`` correctly from ``input_batch.size(0)`` and
# then REPLACED it with the length-2 field via ``view(-1, 1, 1, 1)``.
#
# The method's own 5D branch cannot compensate: the tensor arrives already 4D,
# so ``input_batch.dim() == 5`` is False and no expansion runs.
# ---------------------------------------------------------------------------


class _ValidationHarness(KspaceMixin):
    """Carrier exposing only what ``_prepare_validation_data`` reads."""

    def __init__(self, *, enable_kspace_normalization: bool = True) -> None:
        from types import SimpleNamespace

        self.config = SimpleNamespace(
            model=SimpleNamespace(in_channels=1),
            data=SimpleNamespace(
                processing=SimpleNamespace(enable_kspace_normalization=enable_kspace_normalization)
            ),
        )
        self.device = torch.device("cpu")
        self.adapter_chains: dict = {}  # set by BaseTrainingStrategy construction


def test_per_subject_scale_expands_to_a_pre_flattened_batch():
    """The exact cluster shapes: a length-2 scale must become length 36."""
    h = _ValidationHarness()
    # Already flattened by train.py: 2 subjects x 18 slices.
    input_batch = torch.ones(36, 1, 8, 8)
    target_batch = torch.ones(36, 1, 8, 8)
    batch_data = {"kspace_scale": torch.tensor([224.36, 198.15])}

    _, _, scale_factor = h._prepare_validation_data(None, input_batch, target_batch, batch_data)

    assert scale_factor.shape == (36, 1, 1, 1)
    # The multiply that raised on the cluster.
    assert (input_batch * scale_factor).shape == (36, 1, 8, 8)


def test_the_expansion_is_subject_major_not_interleaved():
    """Anti-vacuity for the shape check above.

    ``repeat`` yields the identical shape and applies subject 0's scale to
    subject 1's slices -- silently wrong metrics rather than a crash. Pinned by
    value, with D=3 so the two orderings differ.
    """
    h = _ValidationHarness()
    input_batch = torch.ones(6, 1, 4, 4)
    batch_data = {"kspace_scale": torch.tensor([10.0, 20.0])}

    _, _, scale_factor = h._prepare_validation_data(
        None, input_batch, input_batch.clone(), batch_data
    )

    assert scale_factor.flatten().tolist() == [10.0, 10.0, 10.0, 20.0, 20.0, 20.0]


def test_a_published_scale_is_not_recomputed():
    """Guard the branch boundary: the ``else`` arm divides a second time.

    Reaching the quantile fallback with a scale already published is the defect
    that ``read_batch_field`` fixed upstream; this pins that the aligned path is
    still the one taken.
    """
    h = _ValidationHarness()
    input_batch = torch.full((4, 1, 4, 4), 3.0)
    batch_data = {"kspace_scale": torch.tensor([2.0, 5.0])}

    out_input, _, scale_factor = h._prepare_validation_data(
        None, input_batch, input_batch.clone(), batch_data
    )

    # Published path: tensors pass through undivided ("Do not divide again!").
    assert torch.equal(out_input, input_batch)
    assert scale_factor.flatten().tolist() == [2.0, 2.0, 5.0, 5.0]


def test_a_scalar_published_scale_still_covers_the_batch():
    """The one arm of the old ndim ladder that was already correct."""
    h = _ValidationHarness()
    input_batch = torch.ones(4, 1, 4, 4)
    batch_data = {"kspace_scale": torch.tensor(9.0)}

    _, _, scale_factor = h._prepare_validation_data(
        None, input_batch, input_batch.clone(), batch_data
    )

    assert scale_factor.shape == (4, 1, 1, 1)
    assert scale_factor.flatten().tolist() == [9.0] * 4


def _gated_harness(phase_encode_axis: int, center_fraction: float = 0.08):
    """A validation harness whose generator carries a real row- or column-mask process."""
    from types import SimpleNamespace

    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    h = _ValidationHarness(enable_kspace_normalization=False)
    h.config.model.in_channels = 2
    process = KSpaceUndersamplingProcess(
        num_timesteps=4,
        max_acceleration=8.0,
        base_acceleration=2.0,
        center_fraction=center_fraction,
        mask_type="equispaced",
        schedule_type="linear",
        mask_direction="phase",
        phase_encode_axis=phase_encode_axis,
    )
    h.generator_model = SimpleNamespace(kspace_process=process)
    return h, process


def _partial_fov_val_batch() -> torch.Tensor:
    """``(B, C, H, W, D)`` k-space, 40x64 plane, never-acquired columns at both edges.

    D=3 differs from both plane sizes, so a gate that read the depth axis as
    the plane's last would find no zero line and pass as inconclusive.
    """
    x = torch.randn(1, 2, 40, 64, 3)
    x[:, :, :, :7] = 0
    x[:, :, :, -5:] = 0
    return x


def test_the_validation_gate_raises_when_the_mask_removes_readout_lines():
    """PLANTED (#2160): a row mask on data whose unacquired lines are columns."""
    from spectramr.infrastructure.physics.line_axis_gate import LineAxisMismatchError

    h, _ = _gated_harness(phase_encode_axis=-2)
    batch = _partial_fov_val_batch()
    with pytest.raises(LineAxisMismatchError, match="dim -1"):
        h._prepare_validation_data(None, batch, batch.clone(), None)


def test_the_validation_gate_records_agreement_once():
    h, process = _gated_harness(phase_encode_axis=-1)
    batch = _partial_fov_val_batch()
    h._prepare_validation_data(None, batch, batch.clone(), None)
    record = process.line_axis_gate["validation"]
    assert record["verdict"] == "agree" and record["zero_lines_dim_-1"] == 12
    assert record["shape"] == [40, 64]


def test_an_unalignable_scale_raises_instead_of_reaching_the_multiply():
    """A length that does not divide has no benign reading (non-negotiable 3).

    Before this change the mismatch surfaced ~40 frames downstream as a bare
    ``RuntimeError`` at ``hr_fakes * denom_scale`` with no field named.
    """
    import pytest

    h = _ValidationHarness()
    input_batch = torch.ones(36, 1, 8, 8)
    # Non-identity, so loader_normalization reads it as applied and the alignment is reached.
    batch_data = {"kspace_scale": torch.full((5,), 2.0)}

    with pytest.raises(ValueError, match="kspace_scale"):
        h._prepare_validation_data(None, input_batch, input_batch.clone(), batch_data)


# ---------------------------------------------------------------------------
# #2452 -- the diffusion state holds the target contrast alone, so the mask
# builder degrades every channel it is given. A source contrast reaches the
# generator as its reference and never passes through here.
# ---------------------------------------------------------------------------


class _MaskHarness(KspaceMixin):
    """Carrier exposing only what ``generate_and_process_mask`` reads."""

    def __init__(self, target_channels: int | None, out_channels: int) -> None:
        from types import SimpleNamespace

        from spectramr.infrastructure.training.utils.kspace_masks import (
            KSpaceMaskGenerator,
        )

        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            data=SimpleNamespace(domain=SimpleNamespace(target_channels=target_channels)),
            model=SimpleNamespace(out_channels=out_channels),
        )
        self.mask_generator = KSpaceMaskGenerator(num_timesteps=1000)


def _run_mask(h: "_MaskHarness", mask: torch.Tensor, c_total: int) -> torch.Tensor:
    b, _, height, width = mask.shape
    return h.generate_and_process_mask(
        batch_size=b,
        timesteps=torch.zeros(b, dtype=torch.long),
        target_shape=(b, c_total, height, width),
        current_step=0,
        batch_data={"mask": mask},
    )


@pytest.mark.parametrize("target_channels", [8, None])
def test_no_channel_is_forced_fully_sampled(target_channels):
    """A channel count wider than target_channels no longer marks a source half.

    The carve-out that wrote 1.0 into the leading channels was one of four
    spellings of the source split (#2452); planted here on the shape it fired on.
    """
    h = _MaskHarness(target_channels=target_channels, out_channels=4)
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, :, ::2] = 1.0

    out = _run_mask(h, mask, c_total=16)

    assert out.shape == (2, 16, 8, 8)
    assert torch.equal(out, mask.expand(-1, 16, -1, -1))


def test_mask_builder_does_not_mutate_the_caller_s_batch():
    h = _MaskHarness(target_channels=8, out_channels=8)
    mask = torch.zeros(2, 16, 8, 8)
    before = mask.clone()

    _run_mask(h, mask, c_total=16)

    assert torch.equal(mask, before), "generate_and_process_mask mutated its input"


def test_expand_mask_to_channels_still_returns_a_cheap_broadcast_view():
    """The producer must NOT be "fixed" by making its result contiguous.

    Ten of the eleven callers only multiply by the mask, inside the training
    loop. Materialising C copies there to spare the single mutating caller a
    ``clone()`` would be a needless per-step allocation (non-negotiable 9).
    This pins the cheap contract so that trade-off has to be made deliberately.
    """
    from spectramr.infrastructure.training.utils.kspace_masks import (
        KSpaceMaskGenerator,
    )

    widened = KSpaceMaskGenerator(num_timesteps=1000).expand_mask_to_channels(torch.zeros(2, 1, 8, 8), 16)

    assert widened.shape == (2, 16, 8, 8)
    assert widened.stride()[1] == 0, "channel dim must still alias, not be copied"


def _declared(h, acquired_pe_lines):
    from types import SimpleNamespace

    h.config.data.acquisition = SimpleNamespace(
        phase_encode_axis=-1, acquired_pe_lines=acquired_pe_lines
    )
    return h


def test_a_declared_count_that_disagrees_with_the_validation_batch_raises():
    """PLANTED (#2160): the batch acquires 52 of 64 columns, the arm declares 60."""
    h, _ = _gated_harness(phase_encode_axis=-1)
    _declared(h, {"T1": 60})
    batch = _partial_fov_val_batch()
    with pytest.raises(ValueError, match="T1: declared 60, measured 52"):
        h._prepare_validation_data(None, batch, batch.clone(), {"contrast": ["T1"]})


def test_a_matching_declared_count_is_recorded_once():
    # A 6-line core cannot fit under the 6-line top budget of a 52-of-64 scan at R=8.
    h, process = _gated_harness(phase_encode_axis=-1, center_fraction=0.04)
    _declared(h, {"T1": 52})
    batch = _partial_fov_val_batch()
    h._prepare_validation_data(None, batch, batch.clone(), {"contrast": ["T1"]})
    assert process.line_axis_gate["validation_acquired_lines"]["measured"] == [52]


def test_the_validation_measurement_mask_counts_r_over_acquired_lines():
    """The rung that builds ``masked_input`` uses the same support as training."""
    h, process = _gated_harness(phase_encode_axis=-1, center_fraction=0.04)
    h.mask_generator = process.mask_generator
    batch = _partial_fov_val_batch().movedim(-1, 1).flatten(0, 1)
    acquired = process.acquired_lines(batch)
    mask = h.generate_and_process_mask(
        batch.shape[0], torch.full((batch.shape[0],), 3), batch.shape, acquired=acquired
    )
    lines = (mask[:, 0] > 0).any(dim=-2)
    assert not bool((lines & ~acquired).any())


# ---------------------------------------------------------------------------
# The mask INFO line (and its ``mask.sum().item()``) fires on a real step only:
# validation passes ``current_step=0``, which satisfied the modulo every call.
# ---------------------------------------------------------------------------


class _LogHarness(KspaceMixin):
    def __init__(self) -> None:
        import logging
        from types import SimpleNamespace
        from unittest.mock import MagicMock, create_autospec

        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            data=SimpleNamespace(domain=SimpleNamespace(target_channels=None)),
            model=SimpleNamespace(out_channels=1),
        )
        self.mask_generator = SimpleNamespace(
            default_pattern="stub",
            generate_batch_masks=lambda batch_size, timesteps, image_shape, pattern: torch.ones(
                batch_size, 1, *image_shape
            ),
            expand_mask_to_channels=lambda m, c: m,
        )
        self._cached_log_interval = 10
        from spectramr.infrastructure.services.logging_service import LoggingService

        # Autospec enforces log_info's real signature; a MagicMock accepted printf args.
        self.logging_service = create_autospec(LoggingService, instance=True)
        self.logging_service.logger = MagicMock()
        self.logging_service.logger.isEnabledFor = lambda lvl: lvl >= logging.INFO


def _gen_mask(h: "_LogHarness", step: int) -> int:
    """Run the generator; return how many ``Tensor.item`` calls it made."""
    calls = 0
    original = torch.Tensor.item

    def _counted(self):
        nonlocal calls
        calls += 1
        return original(self)

    torch.Tensor.item = _counted
    try:
        h.generate_and_process_mask(
            batch_size=2,
            timesteps=torch.zeros(2, dtype=torch.long),
            target_shape=(2, 1, 8, 8),
            current_step=step,
            batch_data=None,
        )
    finally:
        torch.Tensor.item = original
    return calls


def test_step_zero_neither_syncs_nor_logs_the_mask_line():
    h = _LogHarness()
    assert _gen_mask(h, 0) == 0
    h.logging_service.log_info.assert_not_called()


def test_a_real_step_on_the_interval_still_logs_the_mask_line():
    h = _LogHarness()
    assert _gen_mask(h, 10) > 0
    h.logging_service.log_info.assert_called_once()


def test_a_conversion_is_recorded_for_the_snapshot():
    """The snapshot renders ``input_prepared`` by what was converted, not by the declared domain."""
    h = _Harness(model_domain="image", input_type="kspace")
    h._prepare_model_input(torch.randn(1, 2, 16, 16))
    assert h._input_converted_to_image is True
    k = _Harness(model_domain="kspace", input_type="kspace")
    k._prepare_model_input(torch.randn(1, 8, 16, 16))
    assert k._input_converted_to_image is False
    assert not hasattr(k, "_prepared_input_domain")


def test_a_dict_passthrough_claims_no_conversion():
    h = _Harness(model_domain="image", input_type="kspace")
    h._prepare_model_input(torch.randn(1, 2, 16, 16))
    h._prepare_model_input({"input": torch.randn(1, 2, 16, 16)})
    assert h._input_converted_to_image is False


def test_the_first_batch_gate_refuses_the_sparsest_declared_scan():
    """A dense first batch passes the count check; the declared 144-line contrast cannot hold
    the 5-line core at R=32, so the run stops before its first step (#2160 review)."""
    from types import SimpleNamespace

    from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
        resolve_undersampling_kwargs,
    )

    arm = {
        "acceleration_type": "density_nested",
        "base_acceleration": 1.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "mask_direction": "phase",
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": True,
    }
    process = KSpaceUndersamplingProcess(
        num_timesteps=6, **resolve_undersampling_kwargs(arm, phase_encode_axis=-1)
    )
    h = SimpleNamespace(
        generator_model=SimpleNamespace(kspace_process=process),
        config=SimpleNamespace(data=SimpleNamespace(acquisition=None)),
    )
    kspace = torch.zeros(1, 2, 8, 256)
    kspace[..., 30:225] = 1.0  # 195 acquired lines
    for lines, refused in (({"T1": 195, "T2": 195}, False), ({"T1": 195, "T2": 144}, True)):
        process.line_axis_gate.clear()
        h.config.data.acquisition = DataAcquisitionSchema(
            phase_encode_axis=-1, acquired_pe_lines=lines
        )
        if refused:
            with pytest.raises(ValueError, match="144 of 256 lines"):
                KspaceMixin._check_acquired_lines(h, kspace, {"contrast": ["T1"]}, "train")
        else:
            KspaceMixin._check_acquired_lines(h, kspace, {"contrast": ["T1"]}, "train")


def test_every_batch_is_checked_against_the_declared_count_without_a_host_read():
    """The first batch records the verdict and the realised R; a later batch with a different
    count is refused by a device-side assert, not skipped."""
    from types import SimpleNamespace

    from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema
    from spectramr.models.diffusion.kspace_process import (
        KSpaceUndersamplingProcess,
        resolve_undersampling_kwargs,
    )

    arm = {
        "acceleration_type": "density_nested",
        "base_acceleration": 1.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "mask_direction": "phase",
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": True,
    }
    process = KSpaceUndersamplingProcess(
        num_timesteps=6, **resolve_undersampling_kwargs(arm, phase_encode_axis=-1)
    )
    h = SimpleNamespace(
        generator_model=SimpleNamespace(kspace_process=process),
        config=SimpleNamespace(
            data=SimpleNamespace(
                acquisition=DataAcquisitionSchema(
                    phase_encode_axis=-1, acquired_pe_lines={"T1": 195, "FLAIR": 198}
                )
            )
        ),
    )

    def batch(lines: int) -> torch.Tensor:
        kspace = torch.zeros(1, 2, 8, 256)
        kspace[..., 30 : 30 + lines] = 1.0
        return kspace

    KspaceMixin._check_acquired_lines(h, batch(195), {"contrast": ["T1"]}, "train")
    record = process.line_axis_gate["train_acquired_lines"]["rung_realised_r"]
    assert sorted(record) == [195, 198]
    KspaceMixin._check_acquired_lines(h, batch(198), {"contrast": ["FLAIR"]}, "train")
    with pytest.raises(ValueError, match="disagrees with a batch"):
        KspaceMixin._check_acquired_lines(h, batch(190), {"contrast": ["T1"]}, "train")


# ---------------------------------------------------------------------------
# One owner of the image -> k-space bridge for the model input
#
# The cold-diffusion arms on an image loader declare ``pre_model: fft_image_to_kspace``.
# ``_prepare_model_input`` used to apply its own fft2c first, so the model saw
# fft2c(fft2c(img)) = img(-x): a flipped image, masked as if it were k-space.
# ---------------------------------------------------------------------------


def _declared_fft_harness(input_type: str) -> _Harness:
    from spectramr.config.schemas.adapters import AdaptersConfigSchema

    h = _Harness(model_domain="kspace", input_type=input_type)
    h.config.adapters = AdaptersConfigSchema(pre_model=[{"name": "fft_image_to_kspace"}])
    return h


def _flipped(img: torch.Tensor) -> torch.Tensor:
    """``img(-x)`` on the centred grid, which is what a second centred FFT returns."""
    return torch.roll(torch.flip(img, dims=(-2, -1)), shifts=(1, 1), dims=(-2, -1))


def test_a_declared_bridge_is_the_only_fft_the_input_receives():
    from spectramr.data.adapters.fourier import FFTImageToKspace
    from spectramr.infrastructure.builders.leaf.adapter_builders import apply_pre_model
    from spectramr.infrastructure.physics.fft_ops import fft2c
    from spectramr.infrastructure.training.strategies.mixins.utils import (
        interleave_complex_channels,
    )
    from tests.utils.arm_stub_run import phantom

    img = phantom()
    h = _declared_fft_harness("kspace")
    assert h._prepare_model_input(img) is img
    prepared = interleave_complex_channels(
        apply_pre_model({"pre_model": [FFTImageToKspace()]}, h._prepare_model_input(img))
    )
    torch.testing.assert_close(prepared, interleave_complex_channels(fft2c(img)))
    # The shape this guards against: both bridges applied give the flipped image.
    doubled = FFTImageToKspace()(KspaceMixin._prepare_model_input(_Harness("kspace", "kspace"), img))
    torch.testing.assert_close(doubled.real, _flipped(img), atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    "x",
    [torch.randn(1, 2, 16, 16), torch.randn(1, 1, 16, 16, dtype=torch.complex64)],
    ids=["real_stacked_kspace", "complex_kspace"],
)
def test_a_declared_bridge_on_input_that_is_already_kspace_is_refused(x):
    with pytest.raises(ValueError, match="already reads as k-space"):
        _declared_fft_harness("kspace")._prepare_model_input(x)


def test_without_a_declaration_the_mixin_still_bridges():
    out = _Harness(model_domain="kspace", input_type="image")._prepare_model_input(
        torch.randn(1, 1, 16, 16)
    )
    assert out.shape == (1, 2, 16, 16)


_DIFFUSION_ARM = "experiments/inprogress/ulf_physics/exp_ulf_03_physics_guided_diffusion.yaml"


def test_a_cold_diffusion_arm_masks_fft2c_of_its_image_and_fits_an_oracle(tmp_path):
    """DiffusionTrainingStrategy on a real arm: the cold process degrades fft2c(img) once,
    with the rung's own mask, and the clean k-space answer scores zero loss."""
    from spectramr.infrastructure.physics.fft_ops import fft2c
    from spectramr.infrastructure.training.strategies.mixins.utils import (
        interleave_complex_channels,
    )
    from tests.utils.arm_stub_run import (
        build_arm_strategy,
        phantom,
        strategy_services,
        train_step_loss,
    )

    img = phantom()
    clean = interleave_complex_channels(fft2c(img))
    with strategy_services(tmp_path) as logging_service:
        strategy, gen = build_arm_strategy(_DIFFUSION_ARM, logging_service)
        seen = {}
        q_sample = gen.kspace_process.q_sample

        def _spy(x, t, *args, **kwargs):
            out, mask = q_sample(x, t, *args, **kwargs)
            seen.update(x=x.detach(), t=t, mask=mask)
            return out, mask

        gen.kspace_process.q_sample = _spy
        gen.answer = clean
        assert train_step_loss(strategy, img) > 1e-3  # the unnormalised answer is wrong
        x0 = seen["x"]
        scale = x0.flatten(1).norm(dim=1) / clean.flatten(1).norm(dim=1)
        torch.testing.assert_close(x0, clean * scale.view(-1, 1, 1, 1))
        for i, t in enumerate(seen["t"].tolist()):
            rung = gen.kspace_process.mask_at(int(t), tuple(img.shape[-2:]))
            assert torch.equal(seen["mask"][i].reshape(rung.shape).bool(), rung.bool())
        gen.answer = clean * scale.view(-1, 1, 1, 1)
        assert train_step_loss(strategy, img) < 1e-8


def test_a_mapping_without_input_raises_instead_of_taking_another_value():
    h = _Harness("image", "image")
    x = torch.zeros(1, 2, 4, 4)
    assert h._prepare_model_input({"input": x}) is x
    with pytest.raises(KeyError, match="input"):
        h._prepare_model_input({"kspace": x})


def test_an_unknown_model_domain_raises():
    h = _Harness("complex", "image")
    with pytest.raises(ValueError, match="complex"):
        h._prepare_model_input(torch.zeros(1, 2, 4, 4))


def test_a_solver_of_kspace_is_not_handed_an_inverse_transformed_input():
    from types import SimpleNamespace
    from typing import Any

    from spectramr.models.generators.classical_recon import ClassicalRecon

    harness: Any = _Harness(model_domain="image", input_type="image")
    solver = ClassicalRecon(8, 2, method="cg_sense")
    harness.env = SimpleNamespace(generator=solver)
    k = torch.randn(1, 4, 16, 16, dtype=torch.complex64)
    with pytest.raises(ValueError, match=r"Declare model\.model_domain: kspace"):
        harness._prepare_model_input(k)
    harness.config.model.model_domain = "kspace"
    assert harness._prepare_model_input(k).shape[-2:] == (16, 16)
