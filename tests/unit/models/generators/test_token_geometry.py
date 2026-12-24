"""Token geometry (stem, tail, grid) of dit/uvit/diffit: tiny CPU builds only."""

from __future__ import annotations

import hashlib

import pytest
import torch

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.patch_periodicity import ghost_ratio
from spectramr.models.generators import diffusion_transformer_views as views
from spectramr.models.generators.backbone_builders import BackboneBuildContext
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator
from spectramr.models.generators.token_geometry import (
    TOKEN_GEOMETRY_KEY,
    TokenGeometry,
    token_geometry_defects,
)
from spectramr.models.generators.token_stem_modules import (
    CircularTail,
    OverlapPatchEmbed,
    crop_nyquist,
)
from spectramr.models.initialization.initializer import initialize_weights
from spectramr.models.initialization.planning import plan_initialization
from tests.unit.models.generators._node_support import build_flat

BACKBONES = ["dit", "uvit", "diffit"]
DEPTH = {"dit": 2, "uvit": 3, "diffit": 2}
#: sha256[:16] of repr(sorted (key, shape)) for the tiny builds below, recorded on dev 4263f21e8f
#: before this module existed. Image and k-space builds share keys.
DEV_KEYS = {"dit": "111838f0c06b145b", "uvit": "ab7210144f89cbc0", "diffit": "30bbe5aca53fbdbe"}


def _ctx(name: str, side: int = 32, domain: str = "kspace", **kw):
    ctx = BackboneBuildContext(
        in_channels=6,
        out_channels=4,
        features=(32,),
        img_size=(side, side),
        feature_domain=domain,
        kspace_log_scaled=False,
        kspace_channels=4,
        geometry_channels=2,
    )
    return ctx, {"depth": DEPTH[name], "heads": 2, "patch_size": 8, **kw}


def _keys(model: torch.nn.Module) -> str:
    keys = sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())
    return hashlib.sha256(repr(keys).encode()).hexdigest()[:16]


@pytest.mark.parametrize("name", BACKBONES)
@pytest.mark.parametrize("domain", ["kspace", "image"])
def test_default_build_keeps_dev_keys_and_adds_no_buffer(name: str, domain: str) -> None:
    explicit = {"token_stem": "patch", "token_tail": "none", "token_grid": "even"}
    for kw in ({}, explicit):
        model = build_flat(name, _ctx(name, domain=domain, **kw))
        assert _keys(model) == DEV_KEYS[name]
        assert TOKEN_GEOMETRY_KEY not in dict(model.named_buffers())
        assert len(model._load_state_dict_pre_hooks) == 1  # the arch-version hook only


def test_overlap_kernel_exceeds_stride_and_keeps_the_grid() -> None:
    embed = OverlapPatchEmbed(2, 4, 8)
    assert embed.conv.kernel_size[0] > embed.conv.stride[0] == 8
    assert embed(torch.randn(1, 2, 32, 32)).shape == (1, 4, 4, 4)


def _last_token_sees_column_zero(embed: OverlapPatchEmbed) -> bool:
    delta = torch.zeros(1, 1, 32, 32)
    delta[..., 0] = 1.0
    response = embed(delta) - embed(torch.zeros_like(delta))
    return bool(response[..., -1].abs().sum() > 0)


def test_a_delta_at_column_zero_reaches_the_last_token() -> None:
    torch.manual_seed(0)
    assert _last_token_sees_column_zero(OverlapPatchEmbed(1, 1, 8))


def test_zero_padding_would_leave_the_last_token_blind() -> None:
    """Planted: the same stem with zero padding fails the check above."""
    torch.manual_seed(0)
    embed = OverlapPatchEmbed(1, 1, 8)
    embed.conv.padding_mode = "zeros"
    assert not _last_token_sees_column_zero(embed)


def _dc_offset(side: int, patch: int, odd: bool) -> tuple[int, int]:
    k = fft2c(torch.ones(1, 1, side, side, dtype=torch.complex64))[0, 0].abs()
    if odd:
        k = crop_nyquist(k)
    row, col = divmod(int(k.argmax()), k.shape[-1])
    return row % patch, col % patch


def test_odd_grid_puts_dc_at_a_token_centre() -> None:
    assert _dc_offset(256, 5, odd=True) == (2, 2)
    assert _dc_offset(256, 15, odd=True) == (7, 7)


def test_even_patch_puts_dc_on_a_token_corner() -> None:
    """Planted: the default grid, the reason the odd grid exists."""
    assert _dc_offset(256, 8, odd=False) == (0, 0)


def _closed_under_negation(n: int, patch: int, odd: bool) -> bool:
    index = torch.arange(n)
    dc = int(fft2c(torch.ones(1, 1, 1, n, dtype=torch.complex64))[0, 0, 0].abs().argmax())
    tiles = (crop_nyquist(index.expand(2, n))[0] if odd else index).reshape(-1, patch)
    as_sets = {frozenset(t.tolist()) for t in tiles}
    return all(frozenset(((2 * dc - t) % n).tolist()) in as_sets for t in tiles)


def test_odd_grid_is_closed_under_k_to_minus_k() -> None:
    assert _closed_under_negation(256, 5, odd=True)
    assert not _closed_under_negation(256, 8, odd=False)


@pytest.mark.parametrize(
    ("domain", "kw", "match"),
    [
        ("kspace", {"token_stem": "conv"}, "token_stem"),
        ("kspace", {"token_tail": "circular5x5"}, "token_tail"),
        ("kspace", {"token_grid": "odd"}, "token_grid"),
        ("image", {"token_grid": "odd_dc_centred", "patch_size": 5}, "force_pure_kspace"),
        ("kspace", {"token_grid": "odd_dc_centred", "patch_size": 8}, "odd patch_size"),
        ("kspace", {"token_grid": "odd_dc_centred", "patch_size": 7}, "does not divide"),
        ("kspace", {"token_stem": "overlap", "patch_size": 1}, "patch_size >= 2"),
    ],
)
def test_each_defect_raises_at_build_and_at_audit(domain: str, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_flat("dit", _ctx("dit", side=256, domain=domain, **kw))
    audit = {
        "backbone": {"type": "dit"},
        "force_pure_kspace": domain == "kspace",
        "image_size": 256,
        **kw,
    }
    assert any(match in d for d in backbone_kwargs_defects(audit))


@pytest.mark.parametrize(
    "backbone", ["kspace_ar", "kspace_masked", "hat", "kspace_former", "complex_unet"]
)
def test_token_knobs_on_another_backbone_are_a_defect(backbone: str) -> None:
    kw = {"backbone": {"type": backbone}, "force_pure_kspace": True, "token_grid": "odd_dc_centred"}
    defects = [d for d in backbone_kwargs_defects(kw) if "token_grid" in d]
    assert len(defects) == 1 and "dit/uvit/diffit" in defects[0]
    assert token_geometry_defects("uvit", "kspace", 5, 256, kw) == []


def test_a_misspelt_token_knob_is_named() -> None:
    from pydantic import ValidationError

    from spectramr.models.generators.backbone_params import PatchTransformerParams

    with pytest.raises(ValidationError, match="token_stme"):
        PatchTransformerParams.model_validate({"token_stme": "overlap"})


def test_tail_at_init_equals_tail_off() -> None:
    off = build_flat("dit", _ctx("dit"))
    on = build_flat("dit", _ctx("dit", token_tail="circular3x3"))
    extra = {k: v for k, v in on.state_dict().items() if k not in off.state_dict()}
    assert set(extra) == {"head.tail.conv.weight", TOKEN_GEOMETRY_KEY}
    on.load_state_dict({**off.state_dict(), **extra})
    x, t = torch.randn(2, 6, 32, 32), torch.tensor([0.2, 0.9])
    with torch.no_grad():
        torch.testing.assert_close(on(x, t), off(x, t), rtol=0, atol=0)
        on.head.tail.conv.weight.fill_(0.1)
        assert not torch.allclose(on(x, t), off(x, t))  # the head's output passes through the tail


@pytest.mark.parametrize("name", BACKBONES)
def test_odd_grid_crops_after_the_lift_and_restores_zero_nyquist(name: str, monkeypatch) -> None:
    seen: list[tuple[int, int]] = []
    for fn in (fft2c, ifft2c):
        monkeypatch.setattr(
            views, fn.__name__, lambda z, _f=fn: seen.append(tuple(z.shape[-2:])) or _f(z)
        )
    geometry = {
        "token_grid": "odd_dc_centred",
        "token_stem": "overlap",
        "token_tail": "circular3x3",
    }
    model = build_flat(name, _ctx(name, side=16, patch_size=5, **geometry))
    with torch.no_grad():
        out = model(torch.randn(1, 6, 16, 16), torch.tensor([0.5]))
    assert seen and set(seen) == {(16, 16)}
    assert out.shape == (1, 4, 16, 16)
    assert out[..., 0, :].abs().max() == 0 and out[..., :, 0].abs().max() == 0
    assert out[..., 1:, 1:].abs().max() > 0
    assert model.stem.grid(16, 16) == (3, 3) == (model.positions.reference_grid,) * 2


def test_stamp_refuses_a_checkpoint_of_another_geometry() -> None:
    tail = build_flat("dit", _ctx("dit", token_tail="circular3x3"))
    both = build_flat("dit", _ctx("dit", token_tail="circular3x3", token_stem="overlap"))
    assert tail.get_buffer(TOKEN_GEOMETRY_KEY).tolist() == TokenGeometry(tail="circular3x3").code()
    state = {**tail.state_dict(), TOKEN_GEOMETRY_KEY: both.get_buffer(TOKEN_GEOMETRY_KEY)}
    with pytest.raises(ConfigurationError, match="token geometry"):
        tail.load_state_dict(state)
    state.pop(TOKEN_GEOMETRY_KEY)
    with pytest.raises(ConfigurationError, match="default"):
        tail.load_state_dict(state, strict=False)


def test_unknown_value_raises_on_direct_construction() -> None:
    with pytest.raises(ValueError, match="token_grid"):
        TokenGeometry(grid="odd")


def _edge_deficit(n: int, patch: int, depth: float = 0.1) -> torch.Tensor:
    h = torch.ones(patch, patch)
    for edge in (h[0, :], h[-1, :], h[:, 0], h[:, -1]):
        edge -= depth
    return h.repeat(n // patch, n // patch)


def test_a_smoothing_tail_cuts_the_ghost_copies_of_a_head_response() -> None:
    """A shared head under-predicting tile edges at p=4; the tail acts on that response.

    A fixed box tail applied to the whole prediction also blurs the object's k-space and
    raises the ratio, so this pins what the tail can remove, not what training will find.
    """
    n, patch = 64, 4
    yy, xx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing="ij")
    noise = torch.randn(n, n, generator=torch.Generator().manual_seed(3)).to(torch.complex64)
    tex = ifft2c(fft2c(noise) * torch.exp(-(xx**2 + yy**2) / 50.0)).real
    support = ((xx / 20.0) ** 2 + (yy / 25.0) ** 2 < 1).float()
    k = fft2c(
        (support * (1.0 + 0.5 * tex / tex.std())).to(torch.complex64)
    )  # test_patch_periodicity's object
    err = k * (_edge_deficit(n, patch) - 1.0)
    tail = CircularTail(2)
    as_field = torch.stack([err.real, err.imag])[None]
    with torch.no_grad():
        assert torch.equal(tail(as_field), as_field)
        # Residual: conv = box - delta makes x + conv(x) the 3x3 box smoothing.
        tail.conv.weight[0, 0] = tail.conv.weight[1, 1] = 1.0 / 9.0
        tail.conv.weight[0, 0, 1, 1] = tail.conv.weight[1, 1, 1, 1] = 1.0 / 9.0 - 1.0
        smoothed = tail(as_field)[0]
    reduction = ghost_ratio(err, k, patch) / ghost_ratio(torch.complex(*smoothed), k, patch)
    assert float(reduction) > 3.0


def test_the_generator_builds_and_runs_the_declared_geometry() -> None:
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=32,
        num_layers=2,
        attention_type="none",
        backbone={
            "type": "dit",
            "params": {
                "num_layers": 1,
                "num_heads": 2,
                "patch_size": 5,
                "token_stem": "overlap",
                "token_tail": "circular3x3",
                "token_grid": "odd_dc_centred",
            },
        },
        condition_with_smaps=False,
        timesteps=29,
        dc_method="none",
        reverse_sampling_mode="replace_freeze_dc",
        reverse_dc="unconstrained",
        kspace_log_scaled=False,
        force_pure_kspace=True,
        image_size=(16, 16),
    ).eval()
    kinds = {type(m) for m in model.modules()}
    assert {OverlapPatchEmbed, CircularTail} <= kinds
    tails = [m for m in model.modules() if isinstance(m, CircularTail)]
    assert not tails[0].conv.weight.any()
    kaiming = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")
    assert "backbone.backbone.head.tail.conv" in plan_initialization(model, kaiming).protected
    initialize_weights(model, kaiming, seed=0)
    assert not tails[0].conv.weight.any()  # the generator's init pass leaves the residual at zero
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., ::2] = 1
    with torch.no_grad():
        out = model(torch.randn(1, 2, 16, 16) * mask, timesteps=torch.tensor([3]), mask=mask)
    assert out.shape == (1, 2, 16, 16) and torch.isfinite(out).all()


@pytest.mark.parametrize(
    "acquisition",
    [
        None,
        {"acceleration_type": "random"},
        {"acceleration_type": "variable_density"},
        {"acceleration_type": "equispaced"},  # no mask_direction: a 2-D point pattern
    ],
)
@pytest.mark.parametrize("kind", ["physical", "learned_physical"])
@pytest.mark.parametrize("backbone", ["dit", "kspace_masked"])
def test_a_physical_code_needs_a_line_mask(backbone: str, kind: str, acquisition) -> None:
    """Every row and column of a point mask is measured somewhere, so the distances read 0."""
    kw = {"backbone": {"type": backbone}, "force_pure_kspace": True, "token_positions": kind}
    if acquisition is not None:
        kw["acceleration_config"] = acquisition
    assert any("1-D Cartesian line mask" in d for d in backbone_kwargs_defects(kw))
    lines = {"acceleration_type": "equispaced", "mask_direction": "y"}
    assert backbone_kwargs_defects({**kw, "acceleration_config": lines}) == []
    assert backbone_kwargs_defects({**kw, "token_positions": "learned"}) == []
