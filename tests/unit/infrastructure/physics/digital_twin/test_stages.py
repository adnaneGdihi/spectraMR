"""The twin's stage functions are bound into the class and reached from the forward pass."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.digital_twin import (
    forward_pass,
    stages_embed,
    stages_image,
    stages_kspace,
)
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator


def test_the_class_binds_the_lifted_forward_pass_functions() -> None:
    for name in ("_native_stages", "_forward_impl", "_apply_motion", "_input_geometry"):
        assert getattr(DigitalTwinSimulator, name) is getattr(forward_pass, name)


def test_a_forward_call_reaches_every_stage_function(monkeypatch) -> None:
    seen: list[str] = []
    for mod, name in (
        (stages_embed, "embed_markers"),
        (stages_image, "apply_image_space_stages"),
        (stages_kspace, "apply_kspace_stages"),
    ):
        real = getattr(mod, name)

        def spy(*a, _real=real, _name=name, **k):
            seen.append(_name)
            return _real(*a, **k)

        monkeypatch.setattr(forward_pass, name, spy)
    twin = DigitalTwinSimulator(
        im_size=(8, 8), enable_motion=False, enable_b0=False, enable_b1=False
    )
    x = torch.complex(torch.randn(1, 1, 8, 8), torch.randn(1, 1, 8, 8))
    twin(x, snr_target=30.0, degradation_only=True, seed=0)
    assert seen == ["embed_markers", "apply_image_space_stages", "apply_kspace_stages"]
