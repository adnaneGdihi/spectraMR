"""multi_param_mapping: the registry builds the real model, and its maps feed the TSE render."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch

from spectramr.models.construction.construct import construct_generator
from spectramr.models.generators.multi_param_mapping import MultiParamMapping

_TINY: dict[str, Any] = {"base_channels": 4, "depth": 2}


def test_registry_builds_the_real_model() -> None:
    from spectramr.models.registry import MODEL_REGISTRY

    model = construct_generator(
        model_type="multi_param_mapping",
        in_channels=3,
        out_channels=1,
        _declared_keys=frozenset(_TINY),
        **_TINY,
    )
    assert MODEL_REGISTRY["multi_param_mapping"]["class"] is MultiParamMapping
    assert isinstance(model, MultiParamMapping)


def test_maps_are_positive_and_named_for_the_render() -> None:
    from spectramr.infrastructure.physics.tse_forward import tse_signal

    model = MultiParamMapping(**_TINY).eval()
    with torch.no_grad():
        maps = model.predict_parameters(torch.randn(2, 3, 16, 16))
    assert set(maps) == {"rho", "t1", "t2"}
    assert all(m.shape == (2, 1, 16, 16) and bool((m > 0).all()) for m in maps.values())
    render = tse_signal(
        maps["rho"],
        maps["t1"],
        maps["t2"],
        family=0,
        tr=5500.0,
        te=128.0,
        ti=0.0,
        esp=16.0,
        etl=15,
        refocus_deg=160.0,
    )
    assert torch.isfinite(render).all()


def test_segmentation_head_is_built_only_when_asked_and_bad_sizes_raise() -> None:
    assert "segmentation" not in MultiParamMapping(**_TINY)(torch.randn(1, 3, 16, 16))
    out = MultiParamMapping(**_TINY, num_seg_classes=3)(torch.randn(1, 3, 16, 16))
    assert out["segmentation"].shape == (1, 3, 16, 16)
    with pytest.raises(ValueError, match="2-D"):
        MultiParamMapping(spatial_dims=3)


def test_adc_from_diffusion_weighs_the_measurement_against_the_expected_adc():
    protocols = [(500.0, 15.0, 0.0), (4000.0, 90.0, 0.0), (4000.0, 90.0, 1000.0)]
    model = MultiParamMapping(**_TINY, adc_from_diffusion=True, adc_scale=1e-3)
    adc = torch.full((1, 1, 16, 16), 0.5e-3)
    adc[..., 8:] = 1.4e-3
    x = torch.cat([torch.ones_like(adc), torch.full_like(adc, 0.3), 0.3 * (-1000 * adc).exp()], 1)
    start = model(x, protocols)["adc"]
    expected = torch.tensor(2.0).log() * 1e-3
    torch.testing.assert_close(start, (adc * expected).sqrt(), rtol=1e-4, atol=0)
    start.log().sum().backward()
    assert cast(Any, model.adc_trust).weight.grad.any()
    assert cast(Any, model.head.adc_head).weight.grad.any()
    torch.nn.init.constant_(cast(Any, model.adc_trust).bias, 30.0)
    torch.testing.assert_close(model(x, protocols)["adc"], adc, rtol=1e-4, atol=0)
    with pytest.raises(ValueError, match="TR, TE, b"):
        model(x)
    with pytest.raises(ValueError, match="needs adc_scale"):
        MultiParamMapping(**_TINY, adc_from_diffusion=True)


def test_conditioning_and_uncertainty_are_off_by_default_and_start_at_unit_variance():
    kw: dict[str, Any] = {"in_channels": 2, "base_channels": 4, "depth": 1, "adc_scale": 1e-3}
    plain = MultiParamMapping(**kw)
    assert not any(k.startswith(("acquisition", "log_var")) for k in plain.state_dict())
    both = MultiParamMapping(**kw, acquisition_conditioning=True, uncertainty=True)
    out = both(torch.rand(1, 2, 8, 8), acquisition=torch.rand(1, 2, 12))
    assert {k for k in out if k.endswith("log_var")} == {
        "t1_ms_log_var",
        "t2_ms_log_var",
        "pd_log_var",
        "adc_log_var",
    }
    assert out["t1_ms_log_var"].abs().max() == 0
    with pytest.raises(ValueError, match="acquisition"):
        both(torch.rand(1, 2, 8, 8))
    with pytest.raises(ValueError, match="acquisition"):
        plain(torch.rand(1, 2, 8, 8), acquisition=torch.rand(1, 2, 12))


def test_neighbour_slices_are_extra_channels_and_follow_the_withheld_contrasts():
    model = MultiParamMapping(in_channels=2, base_channels=4, depth=1, neighbor_slices=1).eval()
    x, neighbors = torch.rand(1, 2, 8, 8), torch.rand(1, 4, 8, 8)
    present = torch.tensor([[1.0, 0.0]])
    changed = neighbors.clone()
    changed[:, [1, 3]] += 1.0  # the withheld contrast, in both neighbour slices
    a = model(x, neighbors=neighbors, present=present)["t1_ms"]
    assert torch.equal(a, model(x, neighbors=changed, present=present)["t1_ms"])
    with pytest.raises(ValueError, match="neighbor"):
        model(x)
    with pytest.raises(ValueError, match="channels"):
        model(x, neighbors=neighbors[:, :2])


@pytest.mark.parametrize(
    "extra",
    [
        {"adc_scale": 1e-3, "adc_from_diffusion": True},
        {"acquisition_conditioning": True, "neighbor_slices": 1},
    ],
)
def test_the_probe_inputs_are_those_the_forward_reads(extra: dict) -> None:
    model = MultiParamMapping(in_channels=4, **_TINY, **extra).eval()
    x = torch.rand(2, 4, 16, 16)
    out = model(x, **model.synthetic_forward_probe_kwargs(x))
    assert out["t1_ms"].shape == (2, model.synthetic_forward_probe_output_channels, 16, 16)
    assert model.in_channels == 4
