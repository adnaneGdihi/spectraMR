"""``svd_coil_compression``: the one coil compressor, fitted on the input and shared by every key.

The basis is fitted per slice on the masked ``input`` (or on ``kspace`` for an unmasked
subject) and applied to every coil-carrying image, so the input, the target and the
reference k-space stay in one virtual-coil space. The production tests drive the chain
the builder builds for ``coils.processing_mode: svd``; the rest pin the transform itself.
Non-square slices throughout.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking
from spectramr.data.chain.registry import build_transform, list_transforms
from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput


_C, _H, _W, _S = 4, 12, 40, 2


def _complex(k: torch.Tensor) -> torch.Tensor:
    return k if k.is_complex() else torch.complex(k[:, 0::2], k[:, 1::2])


def _basis(k: torch.Tensor, n: int) -> torch.Tensor:
    """Reference ``(C, K)`` basis of one slice, complex or interleaved."""
    c = _complex(k)[0]
    return torch.linalg.svd(c.reshape(c.shape[0], -1), full_matrices=False)[0][:, :n]


def _project(k: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    out = torch.einsum("ck,bchw->bkhw", basis.conj(), _complex(k))
    return out if k.is_complex() else torch.stack([out.real, out.imag], dim=2).flatten(1, 2)


def _complex_kspace(seed: int, s: int = _S) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(_C, _H, _W, s, generator=gen), torch.randn(_C, _H, _W, s, generator=gen))


def _real_stacked(k: torch.Tensor) -> torch.Tensor:
    """``(C,H,W,S)`` complex -> ``(2C,H,W,S)`` real, ``[Re0, Im0, Re1, Im1, ...]``, as the loader serves it."""
    return torch.view_as_real(k).permute(0, 4, 1, 2, 3).reshape(2 * k.shape[0], *k.shape[1:])


def _kspace(seed: int) -> torch.Tensor:
    """``(2C, H, W, S)`` real-interleaved, as the M4Raw loader serves it."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(2 * _C, _H, _W, _S, generator=gen)


def _subject(target_seed: int = 1) -> tio.Subject:
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=_kspace(0)),
        target=tio.ScalarImage(tensor=_kspace(target_seed)),
        kspace=tio.ScalarImage(tensor=_kspace(target_seed)),
        input_alt=tio.ScalarImage(tensor=_kspace(2)),
    )
    subject["file_id"] = "2022061001_T101"
    return subject


def _masked(target_seed: int = 1) -> tio.Subject:
    return ComplementaryRepMasking(acceleration=4.0, center_fraction=0.1, mode="same")(
        _subject(target_seed)
    )


def _slices(image: tio.ScalarImage) -> torch.Tensor:
    return image.data.permute(3, 0, 1, 2)


def _chain(num_virtual_coils: int):
    """The production train chain for ``coils.processing_mode: svd``, unmasked and unnormalised."""
    config = TransformChainConfig(
        patch_size=(_H, _W, 1),
        coil_processing_mode="svd",
        num_virtual_coils=num_virtual_coils,
        acceleration=1,
        normalize_kspace=False,
    )
    return build_transform_chain(config, "train")


def _complex_of(real_interleaved: torch.Tensor) -> torch.Tensor:
    return torch.complex(real_interleaved[0::2], real_interleaved[1::2])


def _phase_free_gram(virtual: torch.Tensor) -> torch.Tensor:
    """``|G|`` of the virtual coils' Gram matrix per slice: invariant to each column's phase."""
    x = virtual.permute(3, 0, 1, 2).reshape(virtual.shape[3], virtual.shape[0], -1)
    return (x @ x.conj().transpose(1, 2)).abs()


def _assert_same_subspace(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Off-diagonal Gram entries of orthogonal coils are float noise, so scale the tolerance."""
    g_actual, g_expected = _phase_free_gram(actual), _phase_free_gram(expected)
    torch.testing.assert_close(g_actual, g_expected, rtol=1e-4, atol=1e-4 * g_expected.max())


# ---------------------------------------------------------------------------
# The three named regressions. They run the production chain and import only names that
# exist on dev, so on dev they fail on behaviour, not on an import.
# ---------------------------------------------------------------------------


def test_real_stacked_input_is_compressed_not_skipped() -> None:
    subject = tio.Subject(kspace=tio.ScalarImage(tensor=_real_stacked(_complex_kspace(3))))
    out = _chain(num_virtual_coils=2)(subject)
    assert out["kspace"].shape == (4, _H, _W, _S), "real-stacked k-space was skipped, not compressed"




def test_input_and_target_share_basis() -> None:
    """Planted: a target-fitted basis differs from the k-space basis the input is compressed with."""
    kspace = _complex_kspace(5, s=1)
    target = _complex_kspace(7, s=1)
    out = _chain(num_virtual_coils=2)(tio.Subject(kspace=tio.ScalarImage(tensor=kspace.clone()), target=tio.ScalarImage(tensor=target.clone())))
    basis = _dev_basis(kspace, 2)
    expected_target = _dev_apply(target, basis)
    torch.testing.assert_close(_complex_of(out["target"].data).abs(), expected_target.abs(), atol=1e-4, rtol=1e-3)


def test_the_chain_reproduces_the_loader_formula_it_replaces() -> None:
    """The chain-owned compression is the dev loader's formula up to one phase per virtual coil (spectramr_io's SVD)."""
    k = _complex_kspace(13, s=2)
    out = _chain(num_virtual_coils=2)(tio.Subject(kspace=tio.ScalarImage(tensor=k.clone())))
    torch.testing.assert_close(_complex_of(out["kspace"].data).abs(), _dev_loader_compress(k, 2).abs())


def _dev_basis(k: torch.Tensor, num_virtual_coils: int) -> torch.Tensor:
    """The dev loader's per-slice basis for ``(C,H,W,S)`` complex k-space: ``(S, C, K)``."""
    x = k.permute(3, 0, 1, 2).reshape(k.shape[3], k.shape[0], -1)
    return torch.linalg.eigh(torch.bmm(x, x.conj().transpose(1, 2)) / x.shape[-1])[1][
        ..., -num_virtual_coils:
    ]


def _dev_apply(k: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Project ``(C,H,W,S)`` k-space onto per-slice bases; the dev loader's ``apply_basis``."""
    x = k.permute(3, 0, 1, 2).reshape(k.shape[3], k.shape[0], -1)
    s, h, w = k.shape[3], k.shape[1], k.shape[2]
    out = torch.bmm(basis.conj().transpose(1, 2), x).reshape(s, basis.shape[2], h, w)
    return out.permute(1, 2, 3, 0)


def _dev_loader_compress(k: torch.Tensor, num_virtual_coils: int) -> torch.Tensor:
    return _dev_apply(k, _dev_basis(k, num_virtual_coils))


# ---------------------------------------------------------------------------
# The transform's contract
# ---------------------------------------------------------------------------


def test_an_unknown_basis_solver_raises() -> None:
    with pytest.raises(ValueError, match="basis_solver"):
        SVDCoilCompressionOnInput(num_virtual_coils=2, basis_solver="qr")


def test_it_is_registered_and_builds_from_yaml_kwargs() -> None:
    assert "svd_coil_compression" in list_transforms()
    built = build_transform("svd_coil_compression", num_virtual_coils=1, calibration_lines=6)
    assert built.num_virtual_coils == 1 and built.calibration_lines == 6
    with pytest.raises(ValueError, match="num_virtual_coils"):
        build_transform("svd_coil_compression", num_virtual_coils=0)
    with pytest.raises(ValueError, match="calibration_lines"):
        build_transform("svd_coil_compression", num_virtual_coils=1, calibration_lines=0)


def test_every_kspace_key_reaches_k_virtual_coils() -> None:
    out = build_transform("svd_coil_compression", num_virtual_coils=1)(_masked())
    for key in ("input", "measured_kspace", "target", "kspace", "input_alt"):
        assert out[key].data.shape == (2, _H, _W, _S), key
    assert out["mask"].data.shape == (1, _H, _W, _S)
    assert out["coil_compression"] == (
        "svd_on_input;num_virtual_coils=1;calibration_lines=full_fov"
        ";fit_key=input;physical_coils=4;identity=false"
    )


def test_an_unmasked_subject_is_fitted_on_its_kspace() -> None:
    """An unmasked arm has no ``input``: its network input is the full k-space."""
    k = _complex_kspace(6)
    subject = tio.Subject(kspace=tio.ScalarImage(tensor=k.clone()))
    SVDCoilCompressionOnInput(num_virtual_coils=2).apply_transform(subject)
    slices = k.permute(3, 0, 1, 2)
    expected = torch.cat(
        [
            _project(slices[s : s + 1], _basis(slices[s : s + 1], 2))
            for s in range(_S)
        ]
    ).permute(1, 2, 3, 0)
    _assert_same_subspace(subject["kspace"].data, expected)










def test_an_image_with_foreign_channels_raises_rather_than_skipping() -> None:
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=_complex_kspace(11)),
        target=tio.ScalarImage(tensor=torch.randn(3, _H, _W, _S)),
    )
    with pytest.raises(ValueError, match="cannot compress 'target'"):
        SVDCoilCompressionOnInput(num_virtual_coils=2).apply_transform(subject)


def test_no_fit_key_raises() -> None:
    subject = tio.Subject(target=tio.ScalarImage(tensor=_complex_kspace(12)))
    with pytest.raises(ValueError, match="fits its basis on one of"):
        SVDCoilCompressionOnInput(num_virtual_coils=2).apply_transform(subject)


@pytest.mark.parametrize("key", ["sensitivity_complex", "noise_covariance"])
def test_it_refuses_physical_coil_keys(key) -> None:
    subject = _masked()
    if key == "noise_covariance":
        subject[key] = torch.eye(_C, dtype=torch.complex64)
    else:
        maps = torch.ones(_C, _H, _W, _S, dtype=torch.complex64)
        subject.add_image(tio.ScalarImage(tensor=maps), key)
    with pytest.raises(ValueError, match="physical"):
        build_transform("svd_coil_compression", num_virtual_coils=1)(subject)


def test_a_complex_multicoil_target_stays_the_rss_the_loader_collapsed() -> None:
    """Dev's loader collapsed a complex multicoil target to RSS under svd; the chain keeps it."""
    k = _complex_kspace(14, s=1)
    rss_target = torch.sqrt(torch.sum(torch.abs(k) ** 2, dim=0, keepdim=True)).float()
    out = _chain(num_virtual_coils=2)(
        tio.Subject(kspace=tio.ScalarImage(tensor=k.clone()), target=tio.ScalarImage(tensor=rss_target))
    )
    torch.testing.assert_close(out["target"].data, rss_target)
    assert out["target"].data.shape[0] == 1
    torch.testing.assert_close(_complex_of(out["kspace"].data).abs(), _dev_loader_compress(k, 2).abs())


def test_a_foreign_single_channel_image_still_raises() -> None:
    subject = tio.Subject(
        kspace=tio.ScalarImage(tensor=_complex_kspace(15)),
        other=tio.ScalarImage(tensor=torch.randn(1, _H, _W, _S)),
    )
    with pytest.raises(ValueError, match="cannot compress 'other'"):
        SVDCoilCompressionOnInput(num_virtual_coils=2).apply_transform(subject)


def test_the_slice_layout_helpers_invert_each_other() -> None:
    from spectramr.data.plane_spec.pe_layout import slice_major, torchio_layout

    data = torch.arange(3 * 4 * 5 * 2).reshape(3, 4, 5, 2)
    assert slice_major(data).shape == (2, 3, 4, 5)
    assert torch.equal(torchio_layout(slice_major(data)), data)
