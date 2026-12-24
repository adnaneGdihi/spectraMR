"""A classical SENSE solver in the cold-diffusion generator's backbone seat."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.normalization.kspace_log import compress_kspace_log
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.models.generators.classical_sense_backbone import (
    ClassicalSenseBackbone,
    classical_knob_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator
from tests.unit.models.generators._node_support import to_node

H = 32
_KNOBS = {"classical_regularization": "none", "classical_num_iterations": 30}


def _interleaved(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(x).movedim(-1, 2).flatten(1, 2)


def _problem():
    """A smooth 4-coil object, its full k-space, a line mask and the masked measurement."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, H), indexing="ij")
    image = torch.exp(-3 * ((1.5 * xx) ** 2 + (1.5 * yy) ** 2)) * (1 + 0.3 * torch.sin(6 * xx))
    image = image.to(torch.complex64)[None, None]
    corners = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    maps = torch.stack(
        [
            torch.exp(-((xx - a) ** 2 + (yy - b) ** 2) / 2) * torch.exp(0.5j * (a * xx + b * yy))
            for a, b in corners
        ]
    )[None].to(torch.complex64)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    full = MulticoilEIOperator(maps, torch.ones(1, 1, H, H), where="test").forward(image)
    mask = torch.zeros(1, 1, H, H)
    mask[..., ::2] = 1
    mask[..., 12:20] = 1
    return _interleaved(full), mask, maps, _interleaved(full * mask)


def _generator(**extra):
    kwargs = {
        "in_channels": 8,
        "out_channels": 8,
        "base_channels": 8,
        "num_layers": 2,
        "attention_type": "none",
        "force_pure_kspace": True,
        "condition_with_smaps": False,
        "timesteps": 8,
        "sampling_steps": 8,
        "dc_method": "hard",
        "reverse_sampling_mode": "single_call_dc",
        "kspace_log_scaled": False,
        **_KNOBS,
        **extra,
    }
    return KSpaceColdDiffusionGenerator(**to_node({"backbone_type": "classical_sense", **kwargs})).eval()


def _error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def test_the_solver_fills_the_unmeasured_lines_through_the_generator() -> None:
    full, mask, maps, measured = _problem()
    gen = _generator()
    with torch.no_grad():
        out = gen(
            measured, timesteps=torch.tensor([3]), mask=mask, smaps=maps, kspace_measured=measured
        )
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == full.shape
    assert _error(out, full) < 0.05 * _error(measured, full)


def test_sample_hands_the_stashed_maps_to_the_solver() -> None:
    full, mask, maps, measured = _problem()
    gen = _generator()
    with torch.no_grad():
        out = gen.sample(
            measurement=measured,
            mask=mask.expand(1, 8, H, H).contiguous(),
            smaps=maps,
            inference_timesteps=1,
        )
    out = out[0] if isinstance(out, tuple) else out
    assert _error(out, full) < 0.05 * _error(measured, full)


def test_the_generator_holds_no_weight_and_names_its_solver() -> None:
    gen = _generator()
    assert sum(p.numel() for p in gen.parameters()) == 0
    assert isinstance(gen.classical_solver, ClassicalSenseBackbone)
    assert gen.solver_record["regularization"] == "none"
    assert gen.solver_record["num_iterations"] == 30


def test_a_network_backbone_names_no_solver() -> None:
    kwargs = dict.fromkeys(_KNOBS)
    gen = _generator(backbone_type="complex_unet", **kwargs)
    assert gen.classical_solver is None and gen.solver_record is None


def _solver(log_scaled: bool | None = False, **knobs):
    return ClassicalSenseBackbone(8, kspace_log_scaled=log_scaled, knobs={**_KNOBS, **knobs})


def test_a_compressed_field_is_solved_in_linear_units() -> None:
    _, mask, maps, measured = _problem()
    with torch.no_grad():
        a = _solver(False)(measured, mask=mask, smaps=maps)
        b = _solver(True)(compress_kspace_log(measured, channel_dim=1), mask=mask, smaps=maps)
    torch.testing.assert_close(b, compress_kspace_log(a, channel_dim=1), atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("drop", ["mask", "smaps"])
def test_a_missing_mask_or_map_raises(drop: str) -> None:
    _, mask, maps, measured = _problem()
    kwargs = {"mask": mask, "smaps": maps}
    kwargs[drop] = None
    with pytest.raises(ValueError, match=f"no `{drop}` reached"):
        _solver()(measured, **kwargs)


def test_an_undeclared_domain_raises() -> None:
    with pytest.raises(ValueError, match="kspace_log_scaled"):
        _solver(None)


_WAVELET = {
    "classical_regularization": "wavelet",
    "classical_lambda": 0.01,
    "classical_wavelet": "db4",
    "classical_levels": 2,
}


@pytest.mark.parametrize(
    "knobs",
    [
        _WAVELET,
        {"classical_regularization": "identity", "classical_lambda": 0.01},
        {"classical_regularization": "tv", "classical_lambda": 0.01, "classical_step_size": 0.5},
    ],
)
def test_every_method_the_config_can_select_runs_and_is_recorded(knobs) -> None:
    full, mask, maps, measured = _problem()
    solver = _solver(**knobs)
    with torch.no_grad():
        out = solver(measured, mask=mask, smaps=maps)
    assert out.shape == full.shape and torch.isfinite(out).all()
    record = solver.solver_record
    assert record["regularization"] == knobs["classical_regularization"]
    assert record["lambda_reg"] == knobs["classical_lambda"]
    assert ("wavelet" in record) == (knobs["classical_regularization"] == "wavelet")


def test_the_penalty_weight_changes_the_solution() -> None:
    _, mask, maps, measured = _problem()
    with torch.no_grad():
        weak = _solver(**{**_WAVELET, "classical_lambda": 1e-4})(measured, mask=mask, smaps=maps)
        strong = _solver(**{**_WAVELET, "classical_lambda": 1.0})(measured, mask=mask, smaps=maps)
    assert not torch.allclose(weak, strong)


@pytest.mark.parametrize(
    ("knobs", "match"),
    [
        ({"classical_regularization": "grappa"}, "must be one of"),
        ({"classical_regularization": None}, "must be one of"),
        ({"classical_num_iterations": 0}, "positive integer"),
        ({"classical_lambda": 0.1}, "not read under classical_regularization: none"),
        ({"classical_regularization": "tv"}, "needs classical_lambda > 0"),
        ({"classical_regularization": "wavelet", "classical_lambda": 0.1}, "classical_wavelet"),
        ({"classical_wavelet": "db4"}, "read only under classical_regularization: wavelet"),
        ({"classical_step_size": -1.0}, "classical_step_size"),
    ],
)
def test_a_misdeclared_knob_is_named(knobs, match) -> None:
    assert any(match in d for d in classical_knob_defects({**_KNOBS, **knobs}))
    with pytest.raises(ValueError, match="classical_sense"):
        _solver(**knobs)


def test_the_audit_reads_the_same_defects_and_refuses_strays() -> None:
    base = {"backbone": {"type": "classical_sense"}, "force_pure_kspace": True}
    assert not [d for d in backbone_kwargs_defects({**base, **_KNOBS}) if "classical" in d]
    assert any("must be one of" in d for d in backbone_kwargs_defects(base))
    stray = backbone_kwargs_defects({**base, **_KNOBS, "classical_lamda": 0.1})
    assert any("classical_lamda" in d for d in stray)
    elsewhere = backbone_kwargs_defects({"backbone": {"type": "complex_unet"}, "classical_lambda": 0.1})
    assert any("read only by backbone_type: classical_sense" in d for d in elsewhere)


def test_the_solver_declares_that_it_reads_the_coil_maps() -> None:
    """The generator's one gate for handing ``smaps`` to a backbone reads this declaration."""
    from spectramr.models.generators.backbone_capabilities import backbone_capabilities

    assert backbone_capabilities("classical_sense").reads_coil_maps is True
    assert _generator()._backbone_reads_coil_maps
