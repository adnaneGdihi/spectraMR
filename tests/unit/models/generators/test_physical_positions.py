"""Physical-unit position codes (``token_positions``): tiny CPU builds only."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
from spectramr.infrastructure.training.snapshot_provenance import _token_geometry
from spectramr.infrastructure.training.weight_decay_exclusion import (
    WEIGHT_DECAY_EXCLUDE_CATEGORIES,
    classify_parameters,
)
from spectramr.models.generators import (
    diffit_backbone,
    dit_backbone,
    kspace_ar_backbone,
    kspace_masked_backbone,
    uvit_backbone,
)
from spectramr.models.generators.backbone_builders import BackboneBuildContext
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator
from spectramr.models.generators.physical_positions import (
    POSITION_PARTS,
    PhysicalLinePositions,
    PhysicalPatchPositions,
    distance_to_measured,
)
from spectramr.models.generators.token_geometry import TOKEN_GEOMETRY_KEY, TOKEN_GEOMETRY_KNOBS
from tests.unit.models.generators._node_support import build_flat, to_node

CODES = (PhysicalPatchPositions, PhysicalLinePositions)
PATCH = ["dit", "uvit", "diffit"]
LINE = ["kspace_ar", "kspace_masked"]
DEPTH = {"dit": 2, "uvit": 3, "diffit": 2, "kspace_ar": 2, "kspace_masked": 2}
MODULE = {"dit": dit_backbone, "uvit": uvit_backbone, "diffit": diffit_backbone}
MODULE |= {"kspace_ar": kspace_ar_backbone, "kspace_masked": kspace_masked_backbone}
#: sha256[:16] of repr(sorted (key, shape)) of the default builds, recorded on dev 9a01952553.
DEV_KEYS = {"dit": "111838f0c06b145b", "uvit": "ab7210144f89cbc0", "diffit": "30bbe5aca53fbdbe"}
DEV_KEYS |= dict.fromkeys(LINE, "1c5d0cd4dc2d862b")
#: Whole rows (dim -2): the acquisition a physical code's distance features can read.
LINE_ACQUISITION = {"acceleration_type": "equispaced", "mask_direction": "y"}
_CTX = {"in_channels": 6, "out_channels": 4, "features": (32,), "kspace_log_scaled": False}
_CTX |= {"kspace_channels": 4, "geometry_channels": 2}


def _ctx(name: str, side: int = 32, domain: str = "kspace", **kw):
    base = {"depth": DEPTH[name], "heads": 2}
    if name in PATCH:
        base["patch_size"] = 8
    sizes = {"img_size": (side, side), "feature_domain": domain}
    return BackboneBuildContext(**_CTX, **sizes), {**base, **kw}


def _keys(model: torch.nn.Module) -> str:
    keys = sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())
    return hashlib.sha256(repr(keys).encode()).hexdigest()[:16]


def _line_mask(side: int = 32, batch: int = 2) -> torch.Tensor:
    mask = torch.zeros(batch, 1, side, side)
    mask[..., ::3] = 1
    mask[..., side // 2 - 2 : side // 2 + 2] = 1
    return mask


def _run(model: torch.nn.Module, mask: torch.Tensor) -> torch.Tensor:
    x = torch.randn(2, 6, 32, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        return model(x, torch.tensor([0.2, 0.9]), mask=mask)


def _brute_distance(support: torch.Tensor) -> torch.Tensor:
    b, n = support.shape
    out = torch.full((b, n), float(n))
    for r in range(b):
        measured = [j for j in range(n) if support[r, j]]
        for i in range(n):
            if measured:
                out[r, i] = min(abs(i - j) for j in measured)
    return out


def test_distance_to_measured_equals_brute_force_and_is_zero_on_measured_lines() -> None:
    g = torch.Generator().manual_seed(0)
    for n, p in [(16, 0.3), (37, 0.1), (64, 0.5), (8, 0.0)]:
        support = torch.rand(6, n, generator=g) < p
        support[0] = False  # no measured line at all: the sentinel N
        dist = distance_to_measured(support)
        assert torch.equal(dist, _brute_distance(support))
        assert not dist[support].any()


@pytest.mark.parametrize("grid", ["even", "odd_dc_centred"])
def test_a_tile_reads_its_nearest_line_and_abs_k(grid: str) -> None:
    """With only the extra-feature weights on, the code IS [log1p|k|, row, col distance]."""
    pos = PhysicalPatchPositions(3, grid, 5)
    with torch.no_grad():
        for p in pos.parameters():
            p.zero_()
        pos.code.extra_weight.copy_(torch.eye(3))
    odd = grid == "odd_dc_centred"
    side = 15 + odd
    mask = torch.zeros(1, 1, side, side)
    mask[..., [odd + 1, odd + 12]] = 1
    even, _ = pos.parts((3, 3), mask)
    col = distance_to_measured(mask[0, 0, 0, odd:].bool()[None])[0]
    nearest = torch.log1p(col.reshape(3, 5).amin(-1))
    assert torch.equal(even[0, 0, :, 2], nearest) and nearest.tolist()[1] > 0
    assert not even[..., 1].any()  # every row is measured
    centres = pos.centres(3)
    torch.testing.assert_close(even[0, 0, 0, 0], torch.log1p(centres[0].abs() * 2**0.5))


def _symmetric_columns(side: int) -> torch.Tensor:
    """A [1, 1, side, side] line mask closed under column f -> (side - f) mod side."""
    cols = torch.zeros(side, dtype=torch.bool)
    for f in (0, 1, 3, side // 2 - 1, side // 2):
        cols[f] = cols[(side - f) % side] = True
    return cols.expand(side, side)[None, None].float()


def _ulp_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    # The symmetry is exact in the maths; a GEMM may round mirrored rows differently per CPU.
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-5)


def _randomised(module: torch.nn.Module) -> torch.nn.Module:
    """Every parameter non-zero, so a zero-initialised term cannot hide a broken symmetry."""
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    return module


@pytest.mark.parametrize(("side", "patch"), [(16, 5), (16, 3), (256, 5), (256, 15)])
def test_odd_grid_partner_tokens_code_e_minus_o_exactly(side: int, patch: int) -> None:
    pos = _randomised(PhysicalPatchPositions(8, "odd_dc_centred", patch))
    grid = ((side - 1) // patch,) * 2
    with torch.no_grad():
        even, odd = pos.parts(grid, _symmetric_columns(side))
        code = pos(grid, _symmetric_columns(side)).reshape(1, *grid, 8)
    _ulp_equal(even, even.flip(1, 2))
    _ulp_equal(odd, -odd.flip(0, 1))
    _ulp_equal(code.flip(1, 2), even - odd)
    assert odd.abs().max() > 0


def test_token_centres_are_symmetric_about_dc_only_on_the_odd_grid() -> None:
    odd = PhysicalPatchPositions(4, "odd_dc_centred", 5).centres(51)
    assert torch.equal(odd, -odd.flip(0)) and odd[0] == -125 and odd[25] == 0
    even = PhysicalPatchPositions(4, "even", 8).centres(32)  # planted: the default grid
    assert not torch.equal(even, -even.flip(0)) and even[0] == -124.5


@pytest.mark.parametrize("n", [16, 256])
def test_line_partner_is_n_minus_i_mod_n(n: int) -> None:
    pos = _randomised(PhysicalLinePositions(8))
    support = torch.zeros(1, n, dtype=torch.bool)
    for i in (1, 2, n // 2 - 3, n // 2):
        support[0, i] = support[0, (n - i) % n] = True
    with torch.no_grad():
        even, odd = pos.parts(support)
    partner = torch.tensor([(n - i) % n for i in range(n)])
    # Line 0 is Nyquist, its own partner, and has no -k bin to pair with.
    _ulp_equal(even[:, 1:], even[:, partner][:, 1:])
    _ulp_equal(odd[1:], -odd[partner][1:])
    assert not torch.allclose(odd, -odd.flip(0))  # planted: (n - 1 - i) is not the partner


@pytest.mark.parametrize("name", PATCH + LINE)
def test_default_build_keeps_dev_keys_and_the_dev_forward(name: str, monkeypatch) -> None:
    torch.manual_seed(0)
    default = build_flat(name, _ctx(name)).eval()
    torch.manual_seed(0)
    explicit = build_flat(name, _ctx(name, token_positions="learned")).eval()
    assert _keys(default) == _keys(explicit) == DEV_KEYS[name]
    assert TOKEN_GEOMETRY_KEY not in dict(default.named_buffers())
    assert default.physical_positions is None
    records = _token_geometry(default, [])
    assert records == [] if name in LINE else records[0]["positions"] == "learned"
    out = _run(default, _line_mask())
    assert torch.equal(out, _run(explicit, _line_mask()))
    # The dev expression: the learned table alone.
    fn = "line_position_code" if name in LINE else "patch_position_code"
    monkeypatch.setattr(MODULE[name], fn, lambda learned, physical, size, _: learned(size))
    assert torch.equal(out, _run(default, _line_mask()))


@pytest.mark.parametrize("kind", ["physical", "learned_physical"])
@pytest.mark.parametrize("name", PATCH)
def test_the_odd_grid_backbone_reads_the_full_field_mask(name: str, kind: str) -> None:
    odd = {"token_grid": "odd_dc_centred", "patch_size": 5, "token_positions": kind}
    model = build_flat(name, _ctx(name, side=16, **odd)).eval()
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., 8] = 1  # the DC column: the outer tiles lie lines from the data
    x = torch.randn(1, 6, 16, 16)
    with torch.no_grad():
        out, full = (model(x, torch.tensor([0.5]), mask=m) for m in (mask, mask + 1))
    assert out.shape == (1, 4, 16, 16) and not torch.equal(out, full)


@pytest.mark.parametrize("kind", ["physical", "learned_physical"])
@pytest.mark.parametrize("name", PATCH + LINE)
def test_the_code_reads_the_mask_and_is_stamped(name: str, kind: str) -> None:
    model = build_flat(name, _ctx(name, token_positions=kind)).eval()
    assert (model.positions is not None) == (kind == "learned_physical")
    code = model.get_buffer(TOKEN_GEOMETRY_KEY).tolist()
    assert code[-1] == TOKEN_GEOMETRY_KNOBS["token_positions"].index(kind)
    assert any(r.get("positions") == kind for r in _token_geometry(model, []))
    other = torch.zeros(2, 1, 32, 32)
    other[..., 14:18] = 1  # tiles away from the centre now lie lines from the data
    if name in PATCH:  # the line backbones also read the mask through their mask token
        assert not torch.equal(_run(model, _line_mask()), _run(model, other))
    with pytest.raises(ValueError, match="mask"):
        _run(model, None)


@pytest.mark.parametrize("kind", ["physical", "learned_physical"])
@pytest.mark.parametrize("name", PATCH + LINE)
def test_every_code_parameter_is_a_position_parameter(name: str, kind: str) -> None:
    model = build_flat(name, _ctx(name, token_positions=kind))
    code = [m for m in model.modules() if isinstance(m, CODES)]
    owned = [p for m in code for p in m.parameters()]
    assert len(code) == 1 and len(owned) == 4
    if kind == "learned_physical":
        owned += list(model.positions.parameters())
    for categories in (("position",), WEIGHT_DECAY_EXCLUDE_CATEGORIES):
        found = classify_parameters(model, categories)
        assert all(found.get(id(p)) == "position" for p in owned)


@pytest.mark.parametrize("kind", ["physical", "learned_physical"])
def test_a_physical_code_is_refused_in_the_image_domain(kind: str) -> None:
    with pytest.raises(ValueError, match="force_pure_kspace"):
        build_flat("dit", _ctx("dit", domain="image", token_positions=kind))
    kw = to_node({"backbone_type": "dit", "force_pure_kspace": False, "token_positions": kind})
    assert any("force_pure_kspace" in d for d in backbone_kwargs_defects(kw))


@pytest.mark.parametrize("name", PATCH + LINE)
def test_an_unknown_kind_raises_at_build_and_at_audit(name: str) -> None:
    assert tuple(POSITION_PARTS) == TOKEN_GEOMETRY_KNOBS["token_positions"]
    with pytest.raises(ValueError, match="token_positions"):
        build_flat(name, _ctx(name, token_positions="sinusoidal"))
    kw = {"backbone": {"type": name}, "force_pure_kspace": True, "token_positions": "sinusoidal"}
    assert any("token_positions" in d for d in backbone_kwargs_defects(kw))


@pytest.mark.parametrize("name", PATCH + LINE)
def test_the_knob_is_legal_on_its_readers_only(name: str) -> None:
    kw = {"force_pure_kspace": True, "token_positions": "learned_physical"}
    kw |= {"acceleration_config": LINE_ACQUISITION}
    assert backbone_kwargs_defects({"backbone": {"type": name}, **kw}) == []
    hat = backbone_kwargs_defects({"backbone": {"type": "hat"}, **kw})
    assert any("token_positions" in d and "kspace_masked" in d for d in hat)


_GEN_KW: dict[str, object] = {"in_channels": 2, "out_channels": 2, "base_channels": 32}
_GEN_KW |= {"num_layers": 2, "depth": 1, "heads": 2, "image_size": 16, "timesteps": 8}
_GEN_KW |= {"sampling_steps": 3, "dc_method": "none", "attention_type": "none"}
_GEN_KW |= {"reverse_dc": "unconstrained", "reverse_sampling_mode": "replace_freeze_dc"}
_GEN_KW |= {"kspace_log_scaled": False, "force_pure_kspace": True, "condition_with_smaps": False}
_GEN_KW |= {"acceleration_config": LINE_ACQUISITION}
#: The cascade adds rows (dim -2), so the line backbones tokenise rows.
_GEN_EXTRA = {n: {"patch_size": 4} for n in PATCH} | {n: {"phase_encode_axis": -2} for n in LINE}
_GEN_EXTRA["uvit"] = {"patch_size": 4, "depth": 3}


@pytest.mark.parametrize("name", PATCH + LINE)
def test_the_mask_reaches_the_code_in_forward_and_every_sample_step(name: str) -> None:
    """Invariant 16: observed on the generator, not on the bare backbone."""
    gen = KSpaceColdDiffusionGenerator(
        **to_node({**_GEN_KW, **_GEN_EXTRA[name], "backbone_type": name, "token_positions": "physical"})
    ).eval()
    seen: list[torch.Tensor] = []
    (code,) = [m for m in gen.modules() if isinstance(m, CODES)]
    code.register_forward_hook(lambda _m, args, _o: seen.append(args[-1].float().mean()))
    x = torch.randn(2, 2, 16, 16, generator=torch.Generator().manual_seed(1))
    mask = torch.zeros(2, 1, 16, 16)
    mask[..., ::2, :] = 1
    with torch.no_grad():
        gen(x, timesteps=torch.tensor([3, 3]), mask=mask)
        assert len(seen) == 1 and float(seen[0]) == 0.5
        gen.sample(measurement=x * mask, mask=mask.expand_as(x), inference_timesteps=3)
    steps = [float(s) for s in seen[1:]]
    assert len(steps) >= 3 and steps[-1] > steps[0]  # the support grows over the reverse loop


@pytest.mark.parametrize("name", ["dit", "kspace_masked"])
def test_the_knob_reaches_the_build_through_the_config_resolver(name: str) -> None:
    declared = to_node(
        {**_GEN_KW, **_GEN_EXTRA[name], "backbone_type": name, "token_positions": "physical"}
    )
    config = SimpleNamespace(model=SimpleNamespace(model_kwargs=declared))
    kwargs = resolve_generator_kwargs(config, model_cls=KSpaceColdDiffusionGenerator)
    assert any(isinstance(m, CODES) for m in KSpaceColdDiffusionGenerator(**kwargs).modules())
