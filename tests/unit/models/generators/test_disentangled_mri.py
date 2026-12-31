"""Regression tests for ``BiasFieldGenerator`` order dispatch.

Pitfall #9 / CLAUDE.md non-negotiable #3: an unknown ``order`` value must
RAISE at construction time, not silently build no head and crash later with
``UnboundLocalError`` in ``forward`` (where ``bias_field`` is never assigned).

Pre-fix: ``BiasFieldGenerator(order="polynomial3")`` constructs without error,
then ``forward`` raises ``UnboundLocalError``. Post-fix: construction raises a
clear ``ValueError`` naming the offending value and the advertised set.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.constants import BIAS_FIELD_MAX_VALUE, BIAS_FIELD_MIN_VALUE
from spectramr.models.generators.disentangled_mri import BiasFieldGenerator


def test_unknown_order_raises_at_construction() -> None:
    # Deliberate typo: 'polynomial3' (missing underscore) must fail loud.
    with pytest.raises(ValueError, match="Unknown bias_field order"):
        BiasFieldGenerator(in_dim=8, order="polynomial3")


@pytest.mark.parametrize("order", ["polynomial_3", "lowrank_unet"])
def test_valid_orders_construct_and_forward(order: str) -> None:
    torch.manual_seed(0)
    gen = BiasFieldGenerator(in_dim=8, order=order, output_resolution=(16, 16))
    features = torch.randn(2, 8, 16, 16, device="cpu")
    field = gen(features)
    assert field.shape == (2, 1, 16, 16)
    # lowrank_unet path is bounded to [MIN, MAX] exactly; polynomial path is a
    # smoothed tanh-scaled field which stays within the same target range.
    assert torch.isfinite(field).all()
    assert field.min().item() >= BIAS_FIELD_MIN_VALUE - 1e-3
    assert field.max().item() <= BIAS_FIELD_MAX_VALUE + 1e-3


def _disentangled():
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    return DisentangledMRI(in_channels=1, style_dim=8, num_downsample=2)


def test_physics_projection_is_registered_before_forward() -> None:
    """Built lazily it missed the optimizer and a fresh state_dict (#2388)."""
    model = _disentangled()
    assert "phys_to_style_proj.weight" in dict(model.named_parameters())
    assert "phys_to_style_proj.weight" in model.state_dict()


def test_physics_vector_routes_through_the_projection() -> None:
    model = _disentangled().eval()
    phys = torch.rand(1, 4)
    _, mu, _ = model(torch.randn(1, 1, 32, 32), phys)
    assert torch.allclose(mu, model.phys_to_style_proj(phys))


def test_style_vector_of_unknown_width_raises() -> None:
    with pytest.raises(ValueError, match="expected style_dim"):
        _disentangled()(torch.randn(1, 1, 32, 32), torch.rand(1, 5))


def test_vae_physics_posterior_has_a_learned_variance_head() -> None:
    """use_vae learns logvar for the physics style code; zero-init starts at unit variance."""
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    det = _disentangled()
    assert det.phys_to_style_logvar is None
    model = DisentangledMRI(in_channels=1, style_dim=8, num_downsample=2, use_vae=True)
    assert "phys_to_style_logvar.weight" in model.state_dict()
    phys = torch.rand(2, 4)
    _, mu, logvar = model(torch.randn(2, 1, 32, 32), phys)
    assert torch.allclose(mu, model.phys_to_style_proj(phys))
    assert torch.equal(logvar, torch.zeros_like(logvar))
    torch.nn.init.normal_(model.phys_to_style_logvar.weight)
    _, _, logvar = model(torch.randn(2, 1, 32, 32), phys)
    assert torch.allclose(logvar, model.phys_to_style_logvar(phys).clamp(-10.0, 10.0))


def test_vae_rejects_a_ready_style_code_as_style_source() -> None:
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    model = DisentangledMRI(in_channels=1, style_dim=8, num_downsample=2, use_vae=True)
    with pytest.raises(ValueError, match="carries no posterior"):
        model(torch.randn(1, 1, 32, 32), torch.rand(1, 8))


def _tissue_model():
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    return DisentangledMRI(
        in_channels=1, style_dim=8, num_downsample=2, output_mode="tissue_params",
        enable_bias_field=True, num_classes=3,
    ).eval()


def test_decode_tissue_is_the_one_tissue_decode() -> None:
    """Training, validation, forward and decode all run this (one owner)."""
    model = _tissue_model()
    content = model.enc_c(torch.randn(1, 1, 32, 32))
    out = model.decode_tissue(content, torch.zeros(1, 8))
    assert {"rho", "t1", "t2", "predicted_tr", "predicted_te", "bias_field"} <= set(out)


def test_forward_and_decode_agree_with_decode_tissue() -> None:
    model = _tissue_model()
    x = torch.randn(1, 1, 32, 32)
    style = model.encode_style(x)
    via_decode = model.decode(model.enc_c(x), style)
    via_method = model.decode_tissue(model.enc_c(x), style)
    assert set(via_decode) == set(via_method)
    assert torch.allclose(via_decode["predicted_tr"], via_method["predicted_tr"])


def test_restyle_tissue_equals_a_second_decode_of_the_same_content() -> None:
    model = _tissue_model().train()
    content = model.enc_c(torch.randn(1, 1, 32, 32))
    first = model.decode_tissue(content, torch.zeros(1, 8))
    before = dict(first)
    style = torch.randn(1, 8)
    restyled, again = model.restyle_tissue(first, style), model.decode_tissue(content, style)
    assert set(restyled) == set(again)
    assert all(torch.equal(restyled[k], again[k]) for k in again)
    assert all(first[k] is before[k] for k in before)


def test_decode_tissue_applies_the_bias_field_to_an_image_output() -> None:
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    model = DisentangledMRI(in_channels=1, style_dim=8, num_downsample=2, enable_bias_field=True).eval()
    # BiasFieldGenerator emits a fixed 256x256 field, so the image must be 256x256.
    content = model.enc_c(torch.randn(1, 1, 256, 256))
    style = torch.zeros(1, 8)
    assert torch.allclose(
        model.decode_tissue(content, style),
        model.gen(content, style) * model.bias_field_generator(content),
    )


def test_condition_style_adds_the_clamped_class_embedding() -> None:
    model = _tissue_model()
    style = torch.zeros(1, 8)
    out = model.condition_style(style, torch.tensor([7]))
    assert torch.allclose(out, model.class_embedding(torch.tensor([2])))
    assert model.condition_style(style, None) is style


def test_return_content_is_the_code_encode_content_gives() -> None:
    model = _disentangled().eval()
    x, phys = torch.randn(2, 1, 16, 16), torch.randn(2, 4)
    out, mu, logvar, content = model(x, phys, return_content=True)
    assert torch.equal(content, model.encode_content(x))
    plain = model(x, phys)
    assert len(plain) == 3
    for got, want in zip((out, mu, logvar), plain, strict=True):
        assert torch.equal(got, want)


def test_unknown_weight_init_raises_and_he_normal_is_kaiming() -> None:
    """An unlisted ``weight_init`` used to fall through to N(0, 0.02) without notice."""
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    with pytest.raises(ValueError, match="Unknown weight_init"):
        DisentangledMRI(in_channels=1, style_dim=8, num_downsample=2, weight_init="orthogonal")
    model = DisentangledMRI(in_channels=1, style_dim=8, num_downsample=2, weight_init="he_normal")
    assert model.weight_init == "kaiming"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_check_nan_names_the_bad_map_and_reads_the_host_once(bad: float) -> None:
    from spectramr.models.generators.disentangled_mri import DisentangledMRI
    from tests.utils.host_reads import host_reads

    maps = {k: torch.zeros(2, 1, 4, 4) for k in ("rho", "t1", "t2")}
    assert host_reads(lambda: DisentangledMRI._check_nan(maps, "Generator Output")) == 1

    maps["t1"][0, 0, 1, 1] = bad
    with pytest.raises(RuntimeError, match=r"detected in Generator Output\[t1\]"):
        DisentangledMRI._check_nan(maps, "Generator Output")


def test_a_constant_bias_field_stays_constant_at_the_border() -> None:
    gen = BiasFieldGenerator(in_dim=8, output_resolution=(16, 16))
    coeffs = torch.zeros(1, 10)
    coeffs[0, 0] = 1.0
    gen.poly_head = torch.nn.Flatten()  # ty: ignore[invalid-assignment]
    field = gen(coeffs[..., None, None])
    assert torch.allclose(field, field[..., 8:9, 8:9].expand_as(field))


@pytest.mark.parametrize("order", ["polynomial_3", "lowrank_unet"])
def test_the_bias_field_takes_the_decoded_size(order: str) -> None:
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    model = DisentangledMRI(
        in_channels=1, style_dim=8, num_downsample=2, enable_bias_field=True, bias_field_order=order
    ).eval()
    content = model.enc_c(torch.randn(1, 1, 32, 48))
    assert model.decode_tissue(content, torch.zeros(1, 8)).shape[-2:] == (32, 48)


@pytest.mark.parametrize("use_vae", [False, True])
def test_generate_decodes_as_forward_does(use_vae: bool) -> None:
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    model = DisentangledMRI(
        in_channels=1, style_dim=8, num_downsample=2, use_vae=use_vae, enable_bias_field=True
    ).eval()
    x = torch.rand(1, 1, 32, 32)
    assert torch.allclose(model.generate(x), model(x)[0])


def _depth_model(**kwargs):
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    torch.manual_seed(0)
    model = DisentangledMRI(
        in_channels=2, dim=4, style_dim=4, num_downsample=1, num_res=1, **kwargs
    ).eval()
    if not model.output_tissue_params:
        torch.nn.init.normal_(next(model.gen.final[0].parameters()), std=0.1)
    return model


@pytest.mark.parametrize("tissue", [False, True])
def test_a_depth_last_volume_matches_slice_by_slice(tissue) -> None:
    model = _depth_model(output_tissue_params=tissue)
    volume = torch.rand(2, 2, 16, 24, 3)  # [B, C, H, W, D], D != H != W
    output, mu, _ = model(volume)
    for d in range(3):
        sliced, mu_d, _ = model(volume[..., d])
        if tissue:
            for key, value in sliced.items():
                assert torch.allclose(output[key][..., d], value, atol=1e-6), key
        else:
            assert torch.allclose(output[..., d], sliced, atol=1e-6)
        assert torch.allclose(mu[d::3], mu_d, atol=1e-6)


def test_a_style_slab_gives_each_volume_one_code_over_its_slices() -> None:
    model = _depth_model()
    volume, slab = torch.rand(2, 2, 16, 16, 5), torch.rand(2, 2, 16, 16, 3)
    output, mu, _ = model(volume, slab, pool_style_over_depth=True)

    codes = torch.stack([model.enc_s(slab[..., k]) for k in range(3)]).mean(dim=0)
    assert torch.allclose(mu, codes.repeat_interleave(5, dim=0), atol=1e-6)
    for d in range(5):
        sliced, _, _ = model(volume[..., d], codes)
        assert torch.allclose(output[..., d], sliced, atol=1e-6)


def test_a_variational_model_refuses_a_style_slab() -> None:
    model = _depth_model(use_vae=True)
    with pytest.raises(ValueError, match="use_vae"):
        model(
            torch.rand(1, 2, 16, 16, 4),
            torch.rand(1, 2, 16, 16, 2),
            pool_style_over_depth=True,
        )


def test_style_codes_are_pooled_only_when_asked() -> None:
    model = _depth_model()
    volume = torch.rand(1, 2, 16, 16, 4)
    _, mu, _ = model(volume, volume)
    assert not torch.allclose(mu[0], mu[1])
    with pytest.raises(ValueError, match="not pooled"):
        model(volume, volume[..., :1])
    with pytest.raises(ValueError, match="pool_style_over_depth"):
        model(volume[..., 0], volume[..., 0], pool_style_over_depth=True)


def test_a_nan_in_a_pooled_style_slab_is_replaced_with_zero() -> None:
    model = _depth_model()
    volume, slab = torch.rand(1, 2, 16, 16, 4), torch.rand(1, 2, 16, 16, 3)
    slab[0, 0, 0, 0, 0] = float("nan")
    got = model(volume, slab, pool_style_over_depth=True)[0]
    want = model(volume, torch.nan_to_num(slab), pool_style_over_depth=True)[0]
    assert torch.equal(got, want)


def test_a_3d_model_keeps_its_depth_second_reading() -> None:
    model = _depth_model(spatial_dims=3)
    output, _, _ = model(torch.rand(1, 2, 16, 16, 16))
    assert output.shape == (1, 1, 16, 16)  # one map from the 16-slice slab
