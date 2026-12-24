"""KSpaceFormer: the claims its module makes, each on a small field.

A full-resolution path beside the tokens, no term added identically to every patch, a
registered builder that reads the arm's knobs, and the input residual owned by the generator.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.backbone_builders import (
    BackboneBuildContext,
)
from spectramr.models.generators.kspace_former_backbone import (
    KSpaceFormerBackbone,
    TokenUnpatchify,
)
from tests.unit.models.generators._node_support import build_flat

SIZE, CHANNELS = 32, 8


def _net(domain: str = "kspace", **over: object) -> KSpaceFormerBackbone:
    torch.manual_seed(0)
    kwargs: dict[str, object] = {
        "in_channels": CHANNELS,
        "out_channels": CHANNELS,
        "image_size": SIZE,
        "dim": 64,
        "depth": 2,
        "heads": 4,
        "patch_size": 4,
        "stem_channels": 16,
        "feature_domain": domain,
        **over,
    }
    return KSpaceFormerBackbone(**kwargs)


@pytest.mark.parametrize("domain", ["kspace", "image"])
def test_output_matches_the_input_field(domain: str) -> None:
    out = _net(domain)(torch.randn(2, CHANNELS, SIZE, SIZE), timesteps=torch.zeros(2))
    assert out.shape == (2, CHANNELS, SIZE, SIZE)
    assert torch.isfinite(out).all()


def test_a_zeroed_head_emits_zero() -> None:
    """The trunk adds no input of its own; the generator's output_residual owns that."""
    net = _net()
    torch.nn.init.zeros_(net.head.weight)
    out = net(torch.randn(2, CHANNELS, SIZE, SIZE), timesteps=torch.zeros(2))
    assert torch.count_nonzero(out) == 0


def test_one_coefficient_reaches_the_output_without_the_tokens() -> None:
    """The full-resolution path: with every token block and the un-patchify silenced, a single
    changed input coefficient still changes the prediction, and only near that coefficient."""
    net = _net()
    torch.nn.init.zeros_(net.unpatchify.proj.weight)
    x = torch.randn(1, CHANNELS, SIZE, SIZE)
    bumped = x.clone()
    bumped[0, 0, 16, 16] += 5.0
    t = torch.zeros(1)
    delta = (net(bumped, timesteps=t) - net(x, timesteps=t)).abs().sum(dim=1)[0]
    assert float(delta[16, 16]) > 0
    far = torch.ones_like(delta, dtype=torch.bool)
    far[8:25, 8:25] = False
    # The image view of the lift is global, so "far" is small rather than exactly zero.
    assert float(delta[far].max()) < float(delta[16, 16])


def test_the_unpatchify_adds_no_term_shared_by_every_patch() -> None:
    """Zero tokens give a zero field: there is no bias to repeat on the patch grid."""
    unpatchify = TokenUnpatchify(dim=64, channels=16, patch_size=4)
    out = unpatchify(torch.zeros(2, 64, 64), torch.randn(2, 64), (8, 8))
    assert out.shape == (2, 16, 32, 32)
    assert torch.count_nonzero(out) == 0


def test_the_stem_and_head_wrap_around_the_grid() -> None:
    """A DFT grid is periodic: a circular shift of the input shifts the local path with it."""
    net = _net()
    x = torch.randn(1, net.lift.out_channels, SIZE, SIZE)
    shifted = torch.roll(x, shifts=(5, -3), dims=(-2, -1))
    assert torch.allclose(
        net.stem(shifted), torch.roll(net.stem(x), shifts=(5, -3), dims=(-2, -1)), atol=1e-5
    )


def test_a_patch_that_does_not_tile_the_field_raises() -> None:
    with pytest.raises(ValueError, match="does not tile"):
        _net()(torch.randn(1, CHANNELS, 30, 32), timesteps=torch.zeros(1))


def test_the_timestep_reaches_the_prediction() -> None:
    """adaLN-Zero starts as the identity, so the gates are opened before comparing two steps."""
    net = _net()
    with torch.no_grad():
        for block in net.blocks:
            torch.nn.init.normal_(block.modulation[-1].weight, std=0.5)
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    early = net(x, timesteps=torch.zeros(2), timestep_scale="integer")
    late = net(x, timesteps=torch.full((2,), 20.0), timestep_scale="integer")
    assert not torch.allclose(early, late, atol=1e-6)


def test_the_registered_builder_reads_the_arms_knobs() -> None:
    ctx = BackboneBuildContext(
        in_channels=CHANNELS,
        out_channels=CHANNELS,
        features=(64,),
        img_size=(SIZE, SIZE),
        feature_domain="kspace",
        kspace_log_scaled=False,
        kspace_channels=CHANNELS,
    )
    net = build_flat("kspace_former", (ctx, {"depth": 3, "patch_size": 2, "stem_channels": 24}))
    assert isinstance(net, KSpaceFormerBackbone)
    assert len(net.blocks) == 3 and net.patch_size == 2
    assert net.head.in_channels == 24


def test_the_generator_builds_and_calls_the_trunk() -> None:
    """Reachability: the cold-diffusion generator resolves the name and its forward runs the trunk."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    torch.manual_seed(0)
    gen = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=32,
        num_layers=2,
        backbone={
            "type": "kspace_former",
            "params": {"num_layers": 1, "num_heads": 2, "patch_size": 4, "stem_channels": 16},
        },
        attention_type="none",
        image_size=32,
        timesteps=4,
        sampling_steps=2,
        dc_method="hard",
        kspace_log_scaled=False,
        force_pure_kspace=True,
        condition_with_smaps=False,
    )
    trunk = gen.backbone.backbone
    assert isinstance(trunk, KSpaceFormerBackbone)
    assert trunk.lift.geometry_channels == 2 * gen.kspace_geometry_channels
    calls: list[tuple[int, ...]] = []
    trunk.register_forward_hook(lambda _m, _i, out: calls.append(tuple(out.shape)))
    x = torch.randn(2, 8, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    mask[..., 12:20] = 1.0
    gen.eval()
    with torch.no_grad():
        out = gen(x * mask, torch.tensor([1, 2]), mask=mask, kspace_measured=x * mask)
    out = out[0] if isinstance(out, tuple) else out
    assert calls and out.shape == (2, 8, 32, 32)


_PARITY_KW: dict[str, object] = {
    "in_channels": 2,
    "out_channels": 2,
    "base_channels": 32,
    "num_layers": 2,
    "backbone": {
        "type": "kspace_former",
        "params": {"num_layers": 1, "num_heads": 2, "patch_size": 4, "stem_channels": 8},
    },
    "attention_type": "none",
    "image_size": 16,
    "timesteps": 8,
    "sampling_steps": 3,
    "dc_method": "none",
    "reverse_dc": "unconstrained",
    "reverse_sampling_mode": "replace_freeze_dc",
    "kspace_log_scaled": False,
    "force_pure_kspace": True,
    "condition_with_smaps": False,
    "dc_noise_sigma_source": "whitened",
}


def _add_own_input(module: torch.nn.Module, args: tuple, out: torch.Tensor) -> torch.Tensor:
    """The removed ``input_residual`` line, verbatim: ``out + x[:, : out_channels]``."""
    return out + args[0][:, : module.out_channels]


_MARKERS = ("output_residual_input", "output_residual_none")


def _weights(gen) -> dict[str, torch.Tensor]:
    """The state dict without the residual markers: what a pre-deletion checkpoint carried."""
    return {k: v for k, v in gen.state_dict().items() if k not in _MARKERS}


def _resolved_generator(**model_kwargs: object):
    """Built through the production resolver."""
    from types import SimpleNamespace

    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    config = SimpleNamespace(model=SimpleNamespace(model_kwargs={**_PARITY_KW, **model_kwargs}))
    torch.manual_seed(0)
    kwargs = resolve_generator_kwargs(config, model_cls=KSpaceColdDiffusionGenerator)
    return KSpaceColdDiffusionGenerator(**kwargs).eval()


def _parity_generator(units: str, **residual: object):
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(
        **_PARITY_KW, network_kspace_units=units, **residual
    ).eval()


def _parity_outputs(gen, units: str) -> dict[str, torch.Tensor]:
    """The generator's forward on a full state and its sample() on a half-sampled measurement."""
    x = 5.0 * torch.randn(2, 2, 16, 16, generator=torch.Generator().manual_seed(1))
    mask = torch.zeros(2, 1, 16, 16)
    mask[..., ::2] = 1.0
    sigma = {"measurement_noise_sigma": torch.tensor([0.5, 4.0])} if units != "none" else {}
    with torch.no_grad():
        fwd = gen(x, timesteps=torch.tensor([3, 3]), mask=mask, **sigma)
        torch.manual_seed(7)
        smp = gen.sample(
            measurement=x * mask, mask=mask.expand_as(x), inference_timesteps=3, **sigma
        )
    return {
        "forward": fwd[0] if isinstance(fwd, tuple) else fwd,
        "sample": smp[0] if isinstance(smp, tuple) else smp,
    }


@pytest.mark.parametrize("units", ["none", "noise"])
def test_the_removed_input_residual_equals_the_generator_output_residual(units: str) -> None:
    """Characterisation (#17): both residuals add the backbone's own input inside the units seat.

    The trunk's former residual is replayed as a forward hook. PLANTED: a build with neither
    residual differs by about |x|, so the comparison can fail.
    """
    own = _parity_generator(units)
    own.backbone.backbone.register_forward_hook(_add_own_input)
    bridge = _parity_generator(units, output_residual="input")
    bare = _parity_generator(units)
    own_sd, bridge_sd = _weights(own), _weights(bridge)
    assert set(own_sd) == set(bridge_sd)
    assert all(torch.equal(own_sd[k], bridge_sd[k]) for k in own_sd)
    expected, got, without = (_parity_outputs(g, units) for g in (own, bridge, bare))
    for key in ("forward", "sample"):
        torch.testing.assert_close(got[key], expected[key], rtol=0, atol=0)
        assert float((without[key] - expected[key]).abs().max()) > 1.0


@pytest.mark.parametrize("value", [True, False])
def test_a_direct_build_refuses_input_residual(value: bool) -> None:
    with pytest.raises(ValueError, match="output_residual: input"):
        _parity_generator("none", input_residual=value)


@pytest.mark.parametrize("value", [True, False])
def test_a_resolved_build_refuses_input_residual(value: bool) -> None:
    """The legacy fold is gone: an old config names its replacement instead of building."""
    with pytest.raises(ValueError, match="output_residual: input"):
        _resolved_generator(input_residual=value)


def test_the_legacy_fold_and_checkpoint_converter_stay_deleted() -> None:
    from spectramr.models.generators import kspace_cold_diffusion_generator as mod

    assert not hasattr(mod, "fold_legacy_input_residual")
    assert not hasattr(mod.KSpaceColdDiffusionGenerator, "fold_legacy_model_kwargs")
    assert not hasattr(mod.KSpaceColdDiffusionGenerator, "_convert_legacy_kspace_former")


def _pre_deletion_checkpoint() -> dict[str, torch.Tensor]:
    """What a kspace_former run trained before the deletion saved: weights, no residual marker."""
    return _weights(_parity_generator("none"))


@pytest.mark.parametrize("residual", ["none", "input"])
def test_a_markerless_checkpoint_is_refused(residual: str) -> None:
    """PLANTED: without the refusal a strict=False load into a none build accepts it silently."""
    gen = _resolved_generator(output_residual=residual)
    with pytest.raises(Exception, match="predates output_residual"):
        gen.load_state_dict(_pre_deletion_checkpoint(), strict=False)


def test_a_new_none_checkpoint_still_loads_into_a_none_build() -> None:
    """The none marker is what tells a current checkpoint from a pre-deletion one."""
    _resolved_generator().load_state_dict(_resolved_generator().state_dict())


def test_the_registered_trunk_refuses_input_residual_on_its_direct_route() -> None:
    with pytest.raises(ValueError, match="output_residual: input"):
        _net(input_residual=True)
