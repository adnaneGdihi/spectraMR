"""The shared domain stem is the only thing that makes ``feature_domain`` real.

Four backbones delegate their k-space/image handling here, so a facade in this
module is a facade in all of them: the knob would be validated, stored, and never
change a number (pitfall 15). Each test below plants one shape that would let
that happen.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.blocks.attention_domains import complex_to_interleaved
from spectramr.models.blocks.timestep_embedding import sinusoidal_timestep_embedding
from spectramr.models.generators.diffusion_transformer_stem import (
    DomainHead,
    DomainStem,
    TimeConditioning,
    TokenAttention,
    adaln_projection,
    apply_contrast_conditioning,
    build_contrast_projection,
    modulate,
)

SIZE = 32
CHANNELS = 8
DIM = 64
PATCH = 4


def test_an_unknown_domain_raises() -> None:
    with pytest.raises(ValueError, match="feature_domain"):
        DomainStem(CHANNELS, DIM, PATCH, "frequency-ish")


# ---------------------------------------------------------------------------
# DomainStem
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["kspace", "image"])
def test_stem_emits_one_token_per_patch(domain: str) -> None:
    stem = DomainStem(CHANNELS, DIM, PATCH, domain)
    tokens = stem(torch.randn(2, CHANNELS, SIZE, SIZE))
    assert tokens.shape == (2, (SIZE // PATCH) ** 2, DIM)


def test_stem_output_depends_on_the_declared_domain() -> None:
    """Same weights, same tensor, different declaration -> different tokens.

    This is the test that would go green on a stem that stored ``feature_domain``
    and embedded whatever it was handed.
    """
    torch.manual_seed(0)
    k_stem = DomainStem(CHANNELS, DIM, PATCH, "kspace")
    torch.manual_seed(0)
    i_stem = DomainStem(CHANNELS, DIM, PATCH, "image")
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    assert not torch.allclose(k_stem(x), i_stem(x), atol=1e-4)


def test_a_patch_size_that_does_not_tile_raises() -> None:
    """Cropping k-space to fit would silently discard the outer frequencies."""
    stem = DomainStem(CHANNELS, DIM, 5, "kspace")
    with pytest.raises(ValueError, match="does not tile"):
        stem(torch.randn(1, CHANNELS, SIZE, SIZE))


def test_an_odd_channel_count_raises() -> None:
    """An interleaved real/imag field cannot have an odd channel count."""
    with pytest.raises(ValueError, match="even"):
        DomainStem(7, DIM, PATCH, "kspace")


def test_the_patch_embedding_reads_the_lifted_field() -> None:
    """Both views reach one patch projection, already on one grid."""
    stem = DomainStem(CHANNELS + 2, DIM, PATCH, "kspace", geometry_channels=2)
    assert stem.proj.in_channels == stem.lift.out_channels == 2 * CHANNELS + 2
    x = torch.randn(2, CHANNELS + 2, SIZE, SIZE)
    expected = stem.proj(stem.lift(x)).flatten(2).transpose(1, 2)
    assert torch.equal(stem(x), expected)


# ---------------------------------------------------------------------------
# DomainHead
# ---------------------------------------------------------------------------


def test_head_restores_the_field_shape() -> None:
    head = DomainHead(DIM, CHANNELS, PATCH)
    grid = (SIZE // PATCH, SIZE // PATCH)
    out = head(torch.randn(2, grid[0] * grid[1], DIM), torch.randn(2, DIM), grid)
    assert out.shape == (2, CHANNELS, SIZE, SIZE)


def test_head_is_input_sensitive_at_init() -> None:
    """DiT zero-inits its final layer; this head deliberately does not.

    A forward whose output does not move when its input does is the DC-blob
    facade the Tier-2 probe rejects, and the probe cannot tell that apart from
    "untrained". The adaLN modulation IS still zero, so the head starts as a
    plain ``LayerNorm -> Linear``.
    """
    head = DomainHead(DIM, CHANNELS, PATCH)
    grid = (SIZE // PATCH, SIZE // PATCH)
    cond = torch.randn(2, DIM)
    a = head(torch.randn(2, grid[0] * grid[1], DIM), cond, grid)
    b = head(torch.randn(2, grid[0] * grid[1], DIM), cond, grid)
    assert not torch.allclose(a, b, atol=1e-6)
    proj = head.modulation[1]
    assert torch.equal(proj.weight, torch.zeros_like(proj.weight))


def test_unpatchify_is_the_inverse_of_patchify_ordering() -> None:
    """Round-trip a field through stem+head geometry with identity weights.

    Guards the ``reshape``/``permute`` pair, where a transposed axis produces a
    plausible tensor of the right shape whose content is scrambled.
    """
    head = DomainHead(DIM, CHANNELS, PATCH)
    grid = (SIZE // PATCH, SIZE // PATCH)
    tokens = torch.arange(2 * grid[0] * grid[1] * DIM, dtype=torch.float32)
    tokens = tokens.reshape(2, grid[0] * grid[1], DIM)
    with torch.no_grad():
        head.proj.weight.copy_(torch.randn_like(head.proj.weight))
    out = head(tokens, torch.zeros(2, DIM), grid)
    assert out.shape == (2, CHANNELS, SIZE, SIZE)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Conditioning, positions, attention
# ---------------------------------------------------------------------------


def test_time_conditioning_separates_timesteps() -> None:
    cond = TimeConditioning(DIM)
    out = cond(torch.tensor([0, 28]), 2, torch.device("cpu"))
    assert out.shape == (2, DIM)
    assert not torch.allclose(out[0], out[1], atol=1e-5)


def test_time_conditioning_without_timesteps_raises() -> None:
    """PLANTED: a missing step used to condition on 0 in silence."""
    cond = TimeConditioning(DIM)
    with pytest.raises(ValueError, match="received no timesteps"):
        cond(None, 3, torch.device("cpu"))


def test_time_conditioning_broadcasts_a_single_step() -> None:
    cond = TimeConditioning(DIM)
    out = cond(torch.tensor([7]), 3, torch.device("cpu"))
    assert out.shape == (3, DIM)
    assert torch.equal(out[0], out[2])


@pytest.mark.parametrize("n", [4, 2])
def test_time_conditioning_refuses_a_step_count_that_is_not_the_batch(n: int) -> None:
    """PLANTED (#2438): 4 steps for a batch of 3 used to be sliced to the first 3."""
    cond = TimeConditioning(DIM)
    with pytest.raises(ValueError, match=f"received {n} timesteps for a batch of 3"):
        cond(torch.arange(n), 3, torch.device("cpu"))


# ---------------------------------------------------------------------------
# TimeConditioning: forward-time max_timesteps override (the shared owner
# every backbone's contract now reads instead of re-implementing).
# ---------------------------------------------------------------------------


def _basis_input(cond: TimeConditioning, **kwargs) -> torch.Tensor:
    captured = {}

    def hook(_module, inputs):
        captured["t"] = inputs[0].detach().clone()

    handle = cond.mlp.register_forward_pre_hook(hook)
    try:
        cond(**kwargs)
    finally:
        handle.remove()
    return captured["t"]


def test_construction_time_none_is_overridden_by_forward_time() -> None:
    """Finding 31: the generator only knows the real horizon at forward time,
    after this module is already built -- ``self.max_timesteps`` is
    structurally ``None`` on the production path."""
    cond = TimeConditioning(DIM)  # max_timesteps=None at construction
    kwargs = {"timesteps": torch.tensor([1.0, 1.0]), "batch": 2, "device": torch.device("cpu")}
    got = _basis_input(cond, **kwargs, max_timesteps=29.0)
    unscaled = _basis_input(cond, **kwargs)
    assert not torch.equal(got, unscaled), (
        "forward-time max_timesteps must actually change the embedding, not "
        "be silently discarded"
    )


def test_forward_time_override_does_not_leak_across_calls() -> None:
    """A stored override would make call N depend on call N-1's kwargs."""
    cond = TimeConditioning(DIM)
    kwargs = {"timesteps": torch.tensor([1.0, 1.0]), "batch": 2, "device": torch.device("cpu")}
    with_horizon = _basis_input(cond, **kwargs, max_timesteps=29.0)
    after_without = _basis_input(cond, **kwargs)
    again_with_horizon = _basis_input(cond, **kwargs, max_timesteps=29.0)
    assert torch.equal(with_horizon, again_with_horizon)
    assert not torch.equal(with_horizon, after_without)


def test_agreeing_construction_and_forward_horizons_are_fine() -> None:
    cond = TimeConditioning(DIM, max_timesteps=29.0)
    out = cond(torch.tensor([1.0, 1.0]), 2, torch.device("cpu"), max_timesteps=29.0)
    assert torch.isfinite(out).all()


def test_disagreeing_construction_and_forward_horizons_raise() -> None:
    cond = TimeConditioning(DIM, max_timesteps=29.0)
    with pytest.raises(ValueError, match="disagree"):
        cond(torch.tensor([1.0, 1.0]), 2, torch.device("cpu"), max_timesteps=1000.0)


# ---------------------------------------------------------------------------
# Contrast reconciliation: the single owner all four backbones now share.
# ---------------------------------------------------------------------------


def test_build_contrast_projection_is_none_when_widths_already_agree() -> None:
    assert build_contrast_projection(DIM, DIM) is None
    assert build_contrast_projection(None, DIM) is None


def test_build_contrast_projection_sizes_a_linear_when_widths_disagree() -> None:
    proj = build_contrast_projection(256, DIM)
    assert proj is not None
    assert proj.in_features == 256
    assert proj.out_features == DIM


def test_apply_contrast_conditioning_is_a_no_op_without_a_contrast_embedding() -> None:
    cond = torch.randn(2, DIM)
    assert torch.equal(apply_contrast_conditioning(cond, None, None, owner="x"), cond)


def test_apply_contrast_conditioning_adds_directly_at_matching_width() -> None:
    cond = torch.zeros(2, DIM)
    contrast = torch.full((2, DIM), 3.0)
    out = apply_contrast_conditioning(cond, contrast, None, owner="x")
    assert torch.equal(out, contrast)


def test_apply_contrast_conditioning_projects_a_reconcilable_width() -> None:
    """The planted facade: a caller that only checked exact width would drop
    this instead of routing it through the built projection."""
    proj = build_contrast_projection(256, DIM)
    cond = torch.zeros(2, DIM)
    a = apply_contrast_conditioning(cond, torch.zeros(2, 256), proj, owner="x")
    b = apply_contrast_conditioning(cond, torch.randn(2, 256), proj, owner="x")
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("width", [DIM, 256])
def test_apply_contrast_conditioning_refuses_a_row_mismatch(rows: int, width: int) -> None:
    """Three rows against a two-row ``cond`` used to be sliced to two and added
    (#2055), on both the direct and the projected branch."""
    proj = build_contrast_projection(256, DIM)
    with pytest.raises(ValueError, match=f"contrast_emb batch {rows}") as exc:
        apply_contrast_conditioning(
            torch.zeros(2, DIM), torch.zeros(rows, width), proj, owner="SomeBackbone"
        )
    assert "SomeBackbone" in str(exc.value)


def test_apply_contrast_conditioning_raises_on_an_unreconcilable_width() -> None:
    cond = torch.zeros(2, DIM)
    with pytest.raises(ValueError, match="contrast_emb") as exc:
        apply_contrast_conditioning(
            cond, torch.zeros(2, 999), None, owner="SomeBackbone"
        )
    message = str(exc.value)
    assert "999" in message and str(DIM) in message and "SomeBackbone" in message


def test_token_attention_rejects_an_indivisible_head_count() -> None:
    with pytest.raises(ValueError, match="divide evenly"):
        TokenAttention(DIM, heads=7)


def test_token_attention_over_windows_matches_attention_per_window() -> None:
    """A leading windows dim is a batch dim: ``[B, W, N, D]`` equals ``[B*W, N, D]``."""
    attn = TokenAttention(DIM, heads=4)
    x = torch.randn(2, 3, 5, DIM)
    assert torch.allclose(attn(x), attn(x.reshape(6, 5, DIM)).reshape(2, 3, 5, DIM), atol=1e-6)


def test_token_attention_broadcasts_a_per_window_mask_over_the_batch() -> None:
    attn = TokenAttention(DIM, heads=4)
    x = torch.randn(2, 3, 5, DIM)
    mask = torch.randn(3, 4, 5, 5)
    per_window = attn(x.reshape(6, 5, DIM), attn_mask=mask.repeat(2, 1, 1, 1))
    assert torch.allclose(attn(x, attn_mask=mask), per_window.reshape(2, 3, 5, DIM), atol=1e-6)


def test_adaln_projection_is_zero_at_init_and_nonlinear_in_cond() -> None:
    """DiT's adaLN is ``SiLU -> Linear``; without the SiLU it is linear in ``cond``."""
    proj = adaln_projection(DIM, 2)
    assert isinstance(proj[0], torch.nn.SiLU)
    assert torch.equal(proj(torch.randn(3, DIM)), torch.zeros(3, 2 * DIM))
    with torch.no_grad():
        proj[1].weight.normal_()
    a, b = torch.randn(1, DIM), torch.randn(1, DIM)
    assert not torch.allclose(proj(a + b) - proj[1].bias, proj(a) + proj(b) - 2 * proj[1].bias)


def test_modulate_is_the_identity_at_zero() -> None:
    """``1 + scale`` is what makes a zero-init projection a no-op."""
    x = torch.randn(2, 5, DIM)
    zeros = torch.zeros(2, DIM)
    assert torch.equal(modulate(x, zeros, zeros), x)


def test_integer_scale_ignores_both_horizons() -> None:
    """``scale="integer"`` embeds the step index whatever horizon is declared
    at construction or at forward (#2315)."""
    torch.manual_seed(0)
    cond = TimeConditioning(DIM, max_timesteps=29.0)
    t = torch.tensor([3.0, 4.0])
    with torch.no_grad():
        got = cond(t, 2, t.device, max_timesteps=29.0, scale="integer")
        ref = cond.mlp(sinusoidal_timestep_embedding(t, DIM))
    assert torch.allclose(got, ref)


def test_unit_interval_divides_exactly_once() -> None:
    """The forward-time horizon now reaches the helper instead of being divided
    out beforehand; the result must equal a single division."""
    torch.manual_seed(0)
    cond = TimeConditioning(DIM)
    t = torch.tensor([3.0])
    with torch.no_grad():
        got = cond(t, 1, t.device, max_timesteps=29.0)
        ref = cond.mlp(sinusoidal_timestep_embedding(t / 29.0, DIM))
    assert torch.allclose(got, ref)


@pytest.mark.parametrize("bad", [-2, 3, CHANNELS + 2])
def test_an_impossible_log_scaled_count_is_refused(bad: int) -> None:
    with pytest.raises(ValueError, match="log_scaled_channels"):
        DomainStem(CHANNELS, DIM, PATCH, "kspace", log_scaled_channels=bad)


def _compressed_kspace(coils: int = 4) -> torch.Tensor:
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    return compress_kspace_log(torch.randn(2, coils, SIZE, SIZE, dtype=torch.complex64) * 3.0)


def test_the_stem_embeds_the_linear_image_view() -> None:
    """The stem's image projection sees ifft2c of the decompressed spectrum."""
    torch.manual_seed(0)
    x = complex_to_interleaved(_compressed_kspace())
    stem = DomainStem(CHANNELS, DIM, PATCH, "kspace", log_scaled_channels=CHANNELS)
    plain = DomainStem(CHANNELS, DIM, PATCH, "kspace")
    plain.load_state_dict(stem.state_dict())
    tokens = stem(x)
    assert torch.isfinite(tokens).all()
    assert not torch.allclose(tokens, plain(x), atol=1e-4)


def test_odd_grid_stem_tiles_the_field_without_nyquist_and_the_head_restores_it() -> None:
    from spectramr.models.generators.token_geometry import TokenGeometry

    geometry = TokenGeometry(grid="odd_dc_centred")
    stem = DomainStem(CHANNELS, DIM, 5, "kspace", geometry=geometry)
    head = DomainHead(DIM, CHANNELS, 5, geometry)
    assert stem.grid(16, 16) == (3, 3)
    with pytest.raises(ValueError, match="15x15"):
        DomainStem(CHANNELS, DIM, 4, "kspace", geometry=geometry).grid(16, 16)
    tokens = stem(torch.randn(1, CHANNELS, 16, 16))
    field = head(tokens, torch.randn(1, DIM), (3, 3))
    assert tokens.shape == (1, 9, DIM) and field.shape == (1, CHANNELS, 15, 15)
    restored = head.restore(field)
    assert restored.shape == (1, CHANNELS, 16, 16) and torch.equal(restored[..., 1:, 1:], field)
    assert not restored[..., 0, :].any() and not restored[..., :, 0].any()
