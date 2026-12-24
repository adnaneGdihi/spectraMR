"""Tests for the k-space down/up block attention registry."""

import subprocess
import sys

import pytest
import torch
from torch import nn

from spectramr.models.blocks import kspace_attention_registry as reg
from spectramr.models.blocks.attention_domains import FEATURE_DOMAINS
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.attention_defects import (
    generator_attention_kwargs_defects,
)

pytestmark = pytest.mark.unit

# The characterisation of the two retired if/elif chains: name -> class built at
# (use_complex_conv=True, use_complex_conv=False). Identical in both chains except
# ``spatial``, which only the up chain ever built.
_CLASS_TABLE = {
    "none": ("Identity", "Identity"),
    "self": ("LinearAttention", "LinearAttention"),
    "kernelized": ("KernelizedAttention", "KernelizedAttention"),
    "sparse": ("WindowAttention", "WindowAttention"),
    "channel": ("ComplexChannelAttention", "ChannelAttention"),
    "spatial": ("CBAMSpatialAttention", "CBAMSpatialAttention"),
    "dual_domain": ("DualDomainAttention", "DualDomainAttention"),
    "null_space_dual_domain": ("NullSpaceDualDomainAttention", "NullSpaceDualDomainAttention"),
    "hermitian_null_space": ("HermitianNullSpaceAttention", "HermitianNullSpaceAttention"),
    "kan_dual_domain": ("KANGatedDualDomainAttention", "KANGatedDualDomainAttention"),
    "wavelet_freq": ("WaveletFreqAttentionBlock", "WaveletFreqAttentionBlock"),
    "bridge_only": ("Identity", "Identity"),
}

# The keys the old wavelet branch filtered to; the signature-derived set must equal it.
_OLD_WAVELET_KEYS = {
    "num_heads",
    "num_levels",
    "score_fn",
    "topk_k",
    "gate_type",
    "kan_grid_size",
    "kan_spline_order",
    "kan_hidden",
}


def _site(complex_conv: bool = True, domain: str = "kspace") -> reg.AttentionSite:
    return reg.AttentionSite(8, domain, 16, complex_conv)


def test_registered_set_is_the_characterised_set():
    assert reg.registered_kspace_attention() == frozenset(_CLASS_TABLE) | {"cross_contrast_olmpa"}
    assert reg.registered_kspace_attention("up") == frozenset(_CLASS_TABLE)
    assert reg.registered_kspace_attention("down") == frozenset(_CLASS_TABLE) - {"spatial"}
    assert reg.registered_kspace_attention("bottleneck") == {"cross_contrast_olmpa"}


def test_every_registered_name_supports_both_feature_domains_today():
    for name in reg.registered_kspace_attention():
        assert reg.kspace_attention_entry(name).domains == FEATURE_DOMAINS, name


def test_a_single_domain_entry_refuses_the_other_domain_at_build(monkeypatch):
    """PLANTED: the ratchet a future single-domain block registers against."""
    planted = reg.KSpaceAttentionEntry(
        "planted_kspace_only",
        lambda s, k: nn.Identity(),
        frozenset(),
        frozenset({"down", "up"}),
        frozenset({"kspace"}),
    )
    monkeypatch.setitem(reg._REGISTRY, "planted_kspace_only", planted)
    reg.build_kspace_attention("planted_kspace_only", _site(), {}, position="down")
    with pytest.raises(ValueError, match="does not support feature_domain='image'"):
        reg.build_kspace_attention(
            "planted_kspace_only", _site(domain="image"), {}, position="down"
        )


@pytest.mark.parametrize("name", sorted(_CLASS_TABLE))
@pytest.mark.parametrize("complex_conv", [True, False])
def test_each_type_builds_its_characterised_class(name, complex_conv):
    torch.manual_seed(0)
    module = reg.build_kspace_attention(name, _site(complex_conv), {}, position="up")
    assert type(module).__name__ == _CLASS_TABLE[name][0 if complex_conv else 1]


@pytest.mark.parametrize("name", sorted(set(_CLASS_TABLE) - {"spatial"}))
def test_down_and_up_build_identical_modules(name):
    torch.manual_seed(0)
    down = reg.build_kspace_attention(name, _site(), {}, position="down")
    torch.manual_seed(0)
    up = reg.build_kspace_attention(name, _site(), {}, position="up")
    assert down.state_dict().keys() == up.state_dict().keys()
    assert all(torch.equal(v, up.state_dict()[k]) for k, v in down.state_dict().items())


def test_unknown_name_raises_naming_the_registered_set():
    with pytest.raises(ValueError, match=r"Unsupported attention_type.*registered: \["):
        reg.build_kspace_attention("bogus", _site(), {}, position="down")


def test_spatial_raises_in_the_down_block():
    with pytest.raises(ValueError, match="in the down block"):
        reg.build_kspace_attention("spatial", _site(), {}, position="down")


def test_planted_unread_kwarg_is_refused():
    with pytest.raises(ValueError, match="num_bands"):
        reg.build_kspace_attention("wavelet_freq", _site(), {"num_bands": 8}, position="down")
    assert reg.attention_kwargs_defects("self", {"num_heads": 4})
    assert reg.attention_kwargs_defects("null_space_dual_domain", {"num_features": 8})
    assert not reg.attention_kwargs_defects("null_space_dual_domain", {"num_heads": 2})


def test_kwargs_reach_the_block():
    wavelet = reg.build_kspace_attention(
        "wavelet_freq", _site(), {"num_levels": 2, "gate_type": "mlp"}, position="up"
    )
    assert wavelet.gate_type == "mlp"

    def count(kw: dict) -> int:
        built = reg.build_kspace_attention("hermitian_null_space", _site(), kw, position="up")
        return sum(p.numel() for p in built.parameters())

    assert count({"num_features": 16}) != count({})


def test_wavelet_accepts_exactly_the_keys_the_old_filter_kept():
    assert reg.accepted_attention_kwargs("wavelet_freq") == _OLD_WAVELET_KEYS


def test_kan_accepts_every_named_constructor_knob():
    assert {"num_heads", "num_bands", "disable_branches", "max_dense_attn_tokens"} <= (
        reg.accepted_attention_kwargs("kan_dual_domain")
    )
    assert "feature_domain" not in reg.accepted_attention_kwargs("kan_dual_domain")


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        (
            {"attention_type": "wavelet_freq", "kan_dual_domain_kwargs": {"num_bands": 8}},
            "num_bands",
        ),
        ({"kan_dual_domain_kwargs": {"num_heads": 2}}, "'none'"),
        (
            {"attention_type": "cross_contrast_olmpa", "kan_dual_domain_kwargs": {"num_heads": 2}},
            "'none'",
        ),
    ],
)
def test_generator_defects_mirror_the_resolution(kw, fragment):
    defects = generator_attention_kwargs_defects("complex_unet", kw)
    assert defects and fragment in defects[0]


def test_generator_defects_pass_clean_and_flag_other_backbones():
    clean = {"attention_type": "wavelet_freq", "kan_dual_domain_kwargs": {"num_levels": 2}}
    assert generator_attention_kwargs_defects("complex_unet", clean) == []
    assert generator_attention_kwargs_defects("complex_unet", {"attention_type": "x"}) == []
    assert generator_attention_kwargs_defects("unet", clean)


def test_registration_refuses_a_duplicate_name_a_bad_position_or_a_bad_domain():
    with pytest.raises(ValueError, match="already registered"):
        reg.register_kspace_attention("self", domains=FEATURE_DOMAINS)
    with pytest.raises(ValueError, match="positions"):
        reg.register_kspace_attention("planted", domains=FEATURE_DOMAINS, positions=frozenset({"mid"}))
    with pytest.raises(ValueError, match="domains"):
        reg.register_kspace_attention("planted", domains=frozenset({"frequency"}))
    with pytest.raises(ValueError, match="domains"):
        reg.register_kspace_attention("planted", domains=frozenset())


def test_none_builds_identity_explicitly():
    assert isinstance(reg.build_kspace_attention("none", _site(), {}, position="down"), nn.Identity)


def test_reachable_from_a_cold_import_of_the_generator_module():
    """Registered is not reachable: this process may have imported the registry itself."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spectramr.models.generators.kspace_cold_diffusion_generator as g;"
            "from spectramr.models.blocks.kspace_attention_registry import "
            "registered_kspace_attention as r; print(len(r('down')), len(r('up')))",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**__import__("os").environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"},
    )
    assert out.stdout.strip().splitlines()[-1] == "11 12"


@pytest.mark.parametrize(
    ("attention_type", "builds"), [("none", False), ("bridge_only", False), ("channel", True)]
)
def test_builds_block_is_false_exactly_where_the_builder_returns_identity(attention_type, builds):
    assert reg.kspace_attention_entry(attention_type).builds_block is builds
    site = reg.AttentionSite(
        out_channels=8, feature_domain="kspace", time_embedding_dim=None, use_complex_conv=False
    )
    block = reg.build_kspace_attention(attention_type, site, None, position="down")
    assert isinstance(block, nn.Identity) is not builds


def test_cross_contrast_olmpa_builds_only_at_the_bottleneck():
    site = reg.AttentionSite(16, "kspace", None, True)
    block = reg.build_kspace_attention("cross_contrast_olmpa", site, {}, position="bottleneck")
    assert type(block).__name__ == "CrossContrastOLMPA"
    with pytest.raises(ValueError, match="in the down block"):
        reg.build_kspace_attention("cross_contrast_olmpa", site, {}, position="down")
