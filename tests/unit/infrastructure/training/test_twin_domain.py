"""The validation twin's domain: derived from the loader, and the inputs refused in k-space."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.enums import TwinDomain
from spectramr.config.schemas.held_out import HeldOutTwinConfigSchema
from spectramr.config.schemas.physics import (
    CoilOutputConfig,
    CoilProcessingConfig,
    DigitalTwinConfig,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.held_out_twin import (
    build_validation_twin,
    validation_twin_blocker,
)
from spectramr.infrastructure.training.twin_domain import twin_domain

CPU = torch.device("cpu")
#: The owner's nominal k-space twin (2026-11-20): SNR 7-22 dB, spikes 1e-4, zipper 0.05.
NOMINAL = {
    "snr_min": 6.9897,
    "snr_max": 21.9897,
    "enable_spike_noise": True,
    "spike_probability": 1e-4,
    "enable_rf_zipper": True,
    "rf_zipper_intensity": 0.05,
}


def _config(dataset_type="kspace", input_type="kspace", coil_output=None, **twin):
    dt = DigitalTwinConfig(**{"enabled": True, "marker_type": "none", **NOMINAL, **twin})
    gates = SimpleNamespace(
        held_out_severity_eval=True,
        held_out_severity_grid=None,
        held_out_twin=HeldOutTwinConfigSchema(levels=[1.0, 1.25, 1.5, 1.75], twin=dt),
    )
    physics = SimpleNamespace(field_strength=3.0)
    if coil_output is not None:
        physics.coil_processing = CoilProcessingConfig(output=CoilOutputConfig(**coil_output))
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        logging=SimpleNamespace(identity=SimpleNamespace(experiment="test_arm")),
        model=SimpleNamespace(input_type=input_type, model_kwargs={}),
        physics=physics,
        data=SimpleNamespace(
            dataset_type=dataset_type,
            acquisition=SimpleNamespace(phase_encode_axis=None),
            sampling=SimpleNamespace(patch_size=[8, 8]),
        ),
    )


def _kspace(coils=2):
    torch.manual_seed(0)
    k = fft2c(torch.randn(2, coils, 16, 16, dtype=torch.complex64))
    k[..., 1::3] = 0
    return k


def _peek(x, config=None, strategy=None):
    config = config if config is not None else _config()
    return build_validation_twin(strategy or SimpleNamespace(), config, CPU, x, None)


def test_the_domain_is_the_one_the_loader_serves() -> None:
    assert twin_domain(_config()) is TwinDomain.KSPACE
    assert twin_domain(_config(dataset_type="image", input_type="image")) is TwinDomain.IMAGE


def test_the_owner_nominal_twin_passes_at_every_level_in_kspace() -> None:
    assert validation_twin_blocker(_config()) is None


def test_a_non_measurement_axis_is_refused_in_kspace() -> None:
    assert "not additive measurement" in validation_twin_blocker(_config(enable_motion=True))


def test_log_scaled_kspace_is_refused(monkeypatch) -> None:
    from spectramr.infrastructure.training.utils import kspace_view

    monkeypatch.setattr(kspace_view, "log_scaling_enabled", lambda config: True)
    assert "log1p-compressed" in validation_twin_blocker(_config())


def test_a_calibrated_dc_noise_level_is_refused_with_noise(monkeypatch) -> None:
    from spectramr.infrastructure.physics import dc_settings

    monkeypatch.setattr(dc_settings, "noise_sigma_source", lambda config: "committed")
    assert "calibrated noise" in validation_twin_blocker(_config())


def test_an_image_loader_with_a_kspace_model_is_still_refused() -> None:
    why = validation_twin_blocker(_config(dataset_type="image"))
    assert "do not commute with sampling" in why


def test_complex_kspace_is_corrupted_on_its_support_and_stamped() -> None:
    k = _kspace()
    adapter = _peek(k)
    corrupted = adapter.corrupt(k, 1.75, batch_idx=2)
    assert bool((corrupted[k == 0] == 0).all()) and not torch.equal(corrupted, k)
    record = adapter.provenance()
    assert record["domain"] == "kspace" and record["support"] == "acquired"
    assert record["noise_reference"] == "acquired_kspace_rms"
    assert record["peek_acquired_fraction"] == pytest.approx(
        11 / 16
    )  # columns 1, 4, 7, 10, 13 zeroed


def test_declared_real_interleaved_kspace_is_corrupted_in_its_own_layout() -> None:
    k = _kspace()
    x = torch.stack([k.real, k.imag], dim=2).flatten(1, 2)
    adapter = _peek(x, _config(coil_output={"channels": "real_interleaved"}))
    y = adapter.corrupt(x, 1.0, batch_idx=0)
    assert adapter.layout == "real_interleaved" and y.dtype == x.dtype and y.shape == x.shape
    assert bool((y[x == 0] == 0).all())


def test_undeclared_even_real_channels_are_refused() -> None:
    k = _kspace()
    with pytest.raises(ConfigurationError, match="real/imaginary interleaved"):
        _peek(torch.cat([k.real, k.imag], dim=1))


@pytest.mark.parametrize(
    ("x", "coil_output"),
    [
        (torch.rand(2, 1, 16, 16), None),
        (torch.rand(2, 1, 16, 16), {"channels": "magnitude"}),
    ],
)
def test_magnitude_kspace_is_refused(x, coil_output) -> None:
    with pytest.raises(ConfigurationError, match="magnitude k-space"):
        _peek(x, _config(coil_output=coil_output))


def test_a_declared_coil_domain_that_disagrees_with_the_loader_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="declares image, but the loader serves kspace"):
        _peek(_kspace(), _config(coil_output={"domain": "image"}))
    assert _peek(_kspace(), _config(coil_output={"domain": "source"})) is not None
    # The default domain (kspace) is not a declaration, so an image arm is not refused.
    image = _config(dataset_type="image", input_type="image", coil_output={})
    assert _peek(torch.rand(2, 1, 16, 16, dtype=torch.complex64), image).domain == "image"


def test_a_dc_layer_is_refused_unless_the_strategy_measures_the_loaded_input() -> None:
    class _Measures:
        dc_measures_loaded_input = True

        def __init__(self) -> None:
            self.dc_layer = object()

    with pytest.raises(ConfigurationError, match="data-consistency layer"):
        _peek(_kspace(), strategy=SimpleNamespace(dc_layer=object()))
    assert _peek(_kspace(), strategy=_Measures()) is not None
