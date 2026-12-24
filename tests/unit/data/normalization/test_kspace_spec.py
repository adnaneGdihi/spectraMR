"""``data/normalization/kspace_spec.py``: the k-space normalization resolver."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec, enabled_kspace_spec


def test_unknown_options_raise_at_construction():
    with pytest.raises(ValueError, match="scale_domain"):
        KSpaceNormalizationSpec(scale_domain="fourier")
    with pytest.raises(ValueError, match="phase_encode_axis"):
        KSpaceNormalizationSpec(scale_domain="acs", center_fraction=0.1)


def test_log_compressed_needs_the_spec_enabled():
    assert not KSpaceNormalizationSpec(log_scaling=True).log_compressed
    assert KSpaceNormalizationSpec(enabled=True, log_scaling=True).log_compressed


def test_from_data_config_and_a_normalize_round_trip():
    spec = KSpaceNormalizationSpec.from_data_config(
        {"processing": {"enable_kspace_normalization": True, "kspace_percentile": 0.99,
                        "enable_log_scaling": False, "kspace_scale_domain": "kspace",
                        "log_scaling_center_fraction": None}}
    )  # fmt: skip
    assert spec.enabled and spec.scale_domain == "kspace"
    g = torch.Generator().manual_seed(3)
    k = torch.complex(torch.randn(2, 8, 8, generator=g), torch.randn(2, 8, 8, generator=g))
    out, scale = spec.normalize(k, reference="target")
    assert torch.allclose(spec.denormalize(out, scale), k, rtol=1e-5, atol=1e-6)


def test_enabled_kspace_spec_matches_the_explicit_constructor():
    assert enabled_kspace_spec(percentile=0.9) == KSpaceNormalizationSpec(enabled=True, percentile=0.9)
