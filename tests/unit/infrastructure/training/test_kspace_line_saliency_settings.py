"""The launch adapter reads the config the table needs; the caps resolve per forward kind."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.logging_diagnostics import KSpaceLineSaliencyConfigSchema
from spectramr.infrastructure.training.kspace_line_saliency_settings import (
    applied_settings,
    kspace_line_saliency_admission,
)


def _config(
    axis: int | None,
    direction: str | None,
    *,
    model_type: str = "standard_unet",
    ensemble: int = 1,
    rung: float | None = None,
    model_kwargs: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, model_kwargs=model_kwargs or {}),
        data=SimpleNamespace(
            acquisition=None if axis is None else SimpleNamespace(phase_encode_axis=axis),
            source=SimpleNamespace(test_pass="train_end"),
            multislice_enabled=False,
            coils=SimpleNamespace(eval_keep=None, eval_keep_reference="subset"),
        ),
        undersampling=SimpleNamespace(mask_direction=direction, base_acceleration=2.0),
        adapters=None,
        validation=SimpleNamespace(
            scoring=SimpleNamespace(recorrupted_inference=None, coil_manifold_projection=False),
            sampling=SimpleNamespace(ensemble_samples=ensemble),
            cascade=SimpleNamespace(levels=[2, 8, 32]),
        ),
        optimization=SimpleNamespace(compile=SimpleNamespace(enabled=False)),
        logging=SimpleNamespace(
            diagnostics=SimpleNamespace(
                kspace_line_saliency=KSpaceLineSaliencyConfigSchema(enabled=True, cascade_rung=rung)
            )
        ),
    )


@pytest.fixture(autouse=True)
def _declared(monkeypatch: pytest.MonkeyPatch) -> None:
    import spectramr.infrastructure.builders.directors.test_split as test_split
    import spectramr.infrastructure.training.utils.domain_inference as domain

    monkeypatch.setattr(test_split, "declares_test_set", lambda config: True)
    monkeypatch.setattr(domain, "loader_serves_kspace", lambda config: True)


def _admit(config, strategy):
    return kspace_line_saliency_admission(
        config, strategy, world_size=1, sanity_check=False, validate_only=False
    )


@pytest.mark.parametrize(
    ("axis", "direction", "key"),
    [
        (-1, "phase", None),
        (-2, "phase", None),
        (-1, "readout", "mask_not_on_pe_axis"),
        (-1, "x", None),
        (-1, "y", "mask_not_on_pe_axis"),
        (None, "phase", "axis_undeclared"),
        (-2, None, "mask_direction_undeclared"),
    ],
)
def test_the_adapter_reads_the_declared_axis_and_resolves_the_mask_direction(
    axis: int | None, direction: str | None, key: str | None
) -> None:
    strategy = SimpleNamespace(kspace_line_saliency_forward="single")
    assert _admit(_config(axis, direction), strategy).key == key


def test_the_mask_direction_is_the_generators_resolved_one() -> None:
    """A direction declared only in model_kwargs is the one the generator builds."""
    strategy = SimpleNamespace(kspace_line_saliency_forward="single")
    only_kwargs = _config(-1, None, model_kwargs={"mask_direction": "readout"})
    assert _admit(only_kwargs, strategy).key == "mask_not_on_pe_axis"
    with pytest.raises(ValueError, match="mask_direction"):
        _admit(_config(-1, "phase", model_kwargs={"mask_direction": "readout"}), strategy)


_COLD = "kspace_cold_diffusion"


@pytest.mark.parametrize(
    ("kwargs", "seam", "key"),
    [
        ({"model_type": _COLD}, True, None),
        ({"model_type": "diffusion_unet"}, True, "sampler_seam_absent"),
        ({"model_type": _COLD}, False, "sampler_seam_absent"),
        ({"model_type": _COLD, "ensemble": 4}, True, "ensemble"),
        ({"model_type": _COLD, "rung": 4.0}, True, "cascade_rung_off_ladder"),
        ({"model_type": _COLD, "rung": 8.0}, True, None),
    ],
)
def test_a_sampler_is_admitted_only_through_the_cold_seam(
    kwargs: dict, seam: bool, key: str | None
) -> None:
    strategy = SimpleNamespace(
        kspace_line_saliency_forward="sampler", kspace_line_saliency_sampler_seam=seam
    )
    assert _admit(_config(-1, "phase", **kwargs), strategy).key == key


def test_the_null_caps_resolve_per_forward_kind() -> None:
    config = _config(-1, "phase", model_type=_COLD)
    knob = config.logging.diagnostics.kspace_line_saliency
    single = applied_settings(knob, config, "single")
    sampler = applied_settings(knob, config, "sampler")
    assert (single.max_slices, single.line_stride, single.cascade_rung) == (4, 1, None)
    assert (sampler.max_slices, sampler.line_stride, sampler.cascade_rung) == (2, 4, 2.0)
    declared = KSpaceLineSaliencyConfigSchema(enabled=True, max_slices=1, line_stride=8)
    assert applied_settings(declared, config, "sampler").as_dict()["line_stride"] == 8
