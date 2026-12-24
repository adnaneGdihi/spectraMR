"""The validation twin: input-mode refusals at the startup peek and the corruption itself."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.held_out import HeldOutTwinConfigSchema
from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.measurement_corruption import resolve_input_layout
from spectramr.infrastructure.training.held_out_twin import (
    agree_across_ranks,
    build_validation_twin,
    resolve_coil_mode,
    validation_twin_blocker,
)

CPU = torch.device("cpu")


def _config(levels=(1.0, 1.25, 1.5, 1.75), input_type="image", **twin):
    dt = DigitalTwinConfig(
        **{"enabled": True, "marker_type": "none", "enable_motion": True, **twin}
    )
    gates = SimpleNamespace(
        held_out_severity_eval=True,
        held_out_severity_grid=None,
        held_out_twin=HeldOutTwinConfigSchema(levels=list(levels), twin=dt),
    )
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        logging=SimpleNamespace(identity=SimpleNamespace(experiment="test_arm")),
        model=SimpleNamespace(input_type=input_type, model_kwargs={}),
        physics=SimpleNamespace(field_strength=3.0),
        data=SimpleNamespace(
            acquisition=SimpleNamespace(phase_encode_axis=None),
            sampling=SimpleNamespace(patch_size=[8, 8]),
        ),
    )


def _attach(x, coil_maps=None, strategy=None, **twin):
    strategy = strategy if strategy is not None else SimpleNamespace()
    return build_validation_twin(strategy, _config(**twin), CPU, x, coil_maps), strategy


def _image(dtype=torch.complex64, channels=1):
    torch.manual_seed(0)
    return torch.randn(2, channels, 16, 12, dtype=dtype).abs().to(dtype) + 1.0


def test_complex_input_keeps_its_dtype_and_layout() -> None:
    x = _image()
    adapter, strategy = _attach(x)
    y = adapter.corrupt(x, 1.0, batch_idx=0)
    assert not hasattr(strategy, "validation_twin") and adapter.layout == "complex"
    assert y.dtype == torch.complex64 and y.shape == x.shape


def test_a_real_odd_channel_input_is_a_magnitude_and_comes_back_real() -> None:
    x = _image(torch.float32)
    adapter, _ = _attach(x)
    y = adapter.corrupt(x, 1.5, batch_idx=0)
    assert adapter.layout == "magnitude" and y.dtype == torch.float32 and bool((y >= 0).all())
    assert adapter.provenance()["layout"] == "magnitude"


def test_a_real_input_with_even_channels_is_ambiguous_and_refused() -> None:
    with pytest.raises(ConfigurationError, match="real/imaginary interleaved"):
        resolve_input_layout(torch.zeros(1, 2, 8, 8))


def test_a_phase_borne_axis_on_a_magnitude_input_is_refused() -> None:
    with pytest.raises(ConfigurationError, match=r"\['b0'\] act through phase"):
        _attach(_image(torch.float32), enable_b0=True)


def test_b1_on_channels_without_coil_maps_is_refused_and_maps_lift_it() -> None:
    x = _image(channels=3)
    with pytest.raises(ConfigurationError, match="no coil maps"):
        _attach(x, enable_b1=True)
    adapter, _ = _attach(x, coil_maps=torch.ones_like(x), enable_b1=True)
    assert adapter.coil_mode == "coil_maps"
    assert resolve_coil_mode(x[:, :1], None) == "single_channel"


@pytest.mark.parametrize(
    ("strategy", "match"),
    [
        (SimpleNamespace(validation_reads_context_measurement=True), "batch context"),
        (SimpleNamespace(dc_layer=object()), "data-consistency layer"),
    ],
)
def test_a_step_that_scores_something_other_than_the_input_is_refused(strategy, match) -> None:
    with pytest.raises(ConfigurationError, match=match):
        _attach(_image(), strategy=strategy)


def test_the_nominal_level_is_not_identity_because_noise_is_always_on() -> None:
    x = _image()
    adapter, _ = _attach(x, enable_motion=False)
    assert not torch.equal(adapter.corrupt(x, 1.0, batch_idx=0), x)


def test_draws_are_pinned_per_batch_and_leave_the_caller_rng_alone() -> None:
    x = _image()
    adapter, _ = _attach(x)
    before = torch.get_rng_state()
    first, again = (adapter.corrupt(x, 1.0, batch_idx=3) for _ in range(2))
    assert torch.equal(first, again) and torch.equal(torch.get_rng_state(), before)
    assert not torch.equal(adapter.corrupt(x, 1.0, batch_idx=4), first)
    assert not torch.equal(adapter.corrupt(x, 1.5, batch_idx=3), first)
    assert torch.equal(x, _image())  # the loaded input is not corrupted in place


def test_a_batch_of_another_mode_is_refused_mid_pass() -> None:
    adapter, _ = _attach(_image())
    with pytest.raises(RuntimeError, match="mixes input layouts"):
        adapter.corrupt(_image(torch.float32), 1.0, batch_idx=0)


def test_kspace_model_input_is_refused_at_load() -> None:
    assert "do not commute with sampling" in validation_twin_blocker(_config(input_type="kspace"))
    assert validation_twin_blocker(_config()) is None


def test_a_level_beyond_a_law_bound_is_refused_at_load() -> None:
    # The default SNR floor (about 7 dB) leaves under 1 dB at 3x the noise std.
    assert "SNR floor" in validation_twin_blocker(_config(levels=(1.0, 3.0)))


def test_a_loaded_volume_is_corrupted_slice_by_slice_in_its_own_layout() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 1, 16, 12, 3, dtype=torch.complex64)  # the loader's (B, C, H, W, D)
    adapter, _ = _attach(x)
    y = adapter.corrupt(x, 1.75, batch_idx=0)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert not torch.equal(y[..., 0], x[..., 0])


def test_a_twin_that_cannot_carry_the_batch_fails_at_the_peek(monkeypatch) -> None:
    from spectramr.infrastructure.training.held_out_twin import ValidationTwinAdapter

    def broken(self, raw_input, level, *, batch_idx):
        raise ValueError(f"planted: cannot hold level {level}")

    monkeypatch.setattr(ValidationTwinAdapter, "corrupt", broken)
    with pytest.raises(ValueError, match=r"cannot hold level 1\.75"):
        _attach(_image())


def test_a_single_process_peek_raises_the_local_refusal() -> None:
    with pytest.raises(ConfigurationError, match="rank 0: ValueError: planted"):
        agree_across_ranks(ValueError("planted"), None)
    agree_across_ranks(None, SimpleNamespace(layout="complex"))


@pytest.mark.parametrize(("dtype", "level"), [(torch.float32, 1.0), (torch.float32, 1.5), (torch.complex64, 1.75)])
def test_an_image_arm_is_corrupted_exactly_as_before_the_kspace_domain(dtype, level) -> None:
    from spectramr.infrastructure.training.held_out_twin import TWIN_DRAW_SEED

    x = _image(dtype)
    adapter, _ = _attach(x)
    twin = adapter._twins.for_size((16, 12))
    with twin.at_severity(dict.fromkeys(adapter.axes, level)) if level != 1.0 else nullcontext():
        before, _m, _c = twin(x.to(torch.complex64), degradation_only=True, seed=TWIN_DRAW_SEED + 4)
    before = before.abs() if dtype == torch.float32 else before
    assert adapter.domain == "image"
    assert torch.equal(adapter.corrupt(x, level, batch_idx=4), before.to(dtype))
