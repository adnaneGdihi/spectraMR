"""Tests for :mod:`spectramr.data.plane.project.physics_sync`.

On an image arm ``kspace`` has one definition, ``fft2c(input)`` with Re/Im
interleaved, in the train AND val chains. Before this, the transform searched
``mri -> image -> hr -> input -> target`` for its source, wrote ``|FFT|`` for a
1-channel image, and ran in the train chain only, so train ``kspace`` was a
phase-free magnitude spectrum of (on contrast-aware arms) the TARGET while val
``kspace`` was absent or the image itself.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
tio = pytest.importorskip("spectramr.data.plane")

from spectramr.data.plane.project.physics_sync import PhysicsSynchronization  # noqa: E402
from spectramr.infrastructure.physics.fft_ops import fft2c  # noqa: E402


def _subject(**arrays) -> tio.Subject:
    return tio.Subject(**{k: tio.ScalarImage(tensor=v) for k, v in arrays.items()})


def _interleaved_fft(image: torch.Tensor) -> torch.Tensor:
    """Reference: per-channel fft2c over (W, H), channels [Re0, Im0, Re1, Im1, ...]."""
    k = fft2c(image.to(torch.complex64).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    out = torch.empty(2 * image.shape[0], *image.shape[1:])
    out[0::2], out[1::2] = k.real, k.imag
    return out


def test_fft_norm_defaults_to_ortho() -> None:
    assert PhysicsSynchronization(source_key="input").fft_norm == "ortho"


@pytest.mark.parametrize("bad_norm", ["forward", "backward"])
def test_fft_norm_non_ortho_raises(bad_norm: str) -> None:
    """``fft2c`` is always ortho, so the knob cannot take another value (#15)."""
    with pytest.raises(ValueError, match="ortho"):
        PhysicsSynchronization(source_key="input", fft_norm=bad_norm)


def test_source_key_is_required() -> None:
    """No key search: the caller names the image (A4)."""
    with pytest.raises(TypeError):
        PhysicsSynchronization()  # type: ignore[call-arg]


def test_kspace_is_complex_fft_of_input_interleaved() -> None:
    """A 1-channel real image gives 2 channels, [Re, Im] of fft2c -- not |FFT|."""
    torch.manual_seed(0)
    image = torch.rand(1, 16, 16, 2)
    out = PhysicsSynchronization(source_key="input")(_subject(input=image))
    kspace = out["kspace"].data
    assert kspace.shape == (2, 16, 16, 2)
    torch.testing.assert_close(kspace, _interleaved_fft(image))


def test_multichannel_real_input_is_read_as_zero_phase_images() -> None:
    """C real channels -> 2C channels; no channel is dropped or read as Re/Im."""
    torch.manual_seed(0)
    image = torch.rand(3, 8, 8, 1)
    out = PhysicsSynchronization(source_key="input")(_subject(input=image))
    torch.testing.assert_close(out["kspace"].data, _interleaved_fft(image))


def test_complex_multicoil_input_is_interleaved() -> None:
    """Complex coils used to come out Re-all then Im-all."""
    torch.manual_seed(0)
    coils = torch.randn(4, 8, 8, 1, dtype=torch.complex64)
    out = PhysicsSynchronization(source_key="input")(_subject(input=coils))
    k = fft2c(coils.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    kspace = out["kspace"].data
    torch.testing.assert_close(kspace[0::2], k.real)
    torch.testing.assert_close(kspace[1::2], k.imag)


def test_contrast_aware_subject_syncs_from_input_not_mri() -> None:
    """``ContrastAwarePairedDataset`` sets ``mri = target``; the old search picked it."""
    torch.manual_seed(0)
    input_image, target_image = torch.rand(1, 8, 8, 1), torch.rand(1, 8, 8, 1)
    subject = _subject(input=input_image, target=target_image, mri=target_image)
    out = PhysicsSynchronization(source_key="input")(subject)
    torch.testing.assert_close(out["kspace"].data, _interleaved_fft(input_image))


def test_a_loader_kspace_alias_is_overwritten() -> None:
    """The subject builder serves the image under ``kspace`` too; sync replaces it."""
    image = torch.rand(1, 8, 8, 1)
    out = PhysicsSynchronization(source_key="input")(_subject(input=image, kspace=image))
    torch.testing.assert_close(out["kspace"].data, _interleaved_fft(image))


def test_affine_is_kept() -> None:
    affine = torch.diag(torch.tensor([0.5, 0.7, 3.0, 1.0])).double().numpy()
    subject = tio.Subject(input=tio.ScalarImage(tensor=torch.rand(1, 8, 8, 1), affine=affine))
    out = PhysicsSynchronization(source_key="input")(subject)
    assert (out["kspace"].affine == affine).all()


def test_a_missing_source_raises() -> None:
    """No silent skip: the builder only appends this where ``input`` exists."""
    with pytest.raises(KeyError, match="input"):
        PhysicsSynchronization(source_key="input")(_subject(target=torch.rand(1, 8, 8, 1)))


def test_applied_record_stamps_the_definition() -> None:
    """Read by ``snapshot_provenance`` and ``traced_compose`` through ``getattr``."""
    record = PhysicsSynchronization(source_key="input").applied_record()
    assert record["kspace_definition"] == "fft2c(input)/interleaved"
    assert record["source_key"] == "input"


class TestBothChainsCarryTheSameDefinition:
    """The builder appends the transform to train AND val at the same position."""

    @staticmethod
    def _config(dataset_type: str = "nifti_paired"):
        from spectramr.config.schemas.augmentation import AugmentationConfigSchema
        from spectramr.data.chain.chain_config import TransformChainConfig

        return TransformChainConfig(
            patch_size=(16, 16, 1),
            augmentation_config=AugmentationConfigSchema(
                enabled=True, probability=0.0, enable_flip=True, prob_flip=0.0
            ),
            dataset_type=dataset_type,
        )

    @staticmethod
    def _syncs(chain) -> list[PhysicsSynchronization]:
        return [t for t in chain.transforms if isinstance(t, PhysicsSynchronization)]

    def test_train_and_val_kspace_agree_without_aug(self) -> None:
        from spectramr.data.chain.chain_plan import build_transform_chain

        config = self._config()
        torch.manual_seed(0)
        image, target = torch.rand(1, 16, 16, 1), torch.rand(1, 16, 16, 1)
        outs = {}
        for name in ("train", "val"):
            # Contrast-aware layout: `mri` aliases the target.
            subject = _subject(input=image.clone(), target=target.clone(), mri=target.clone())
            outs[name] = build_transform_chain(config, name)(subject)
        assert "kspace" in outs["val"], "val chain produced no kspace"
        torch.testing.assert_close(outs["train"]["kspace"].data, outs["val"]["kspace"].data)
        for name in ("train", "val"):
            kspace = outs[name]["kspace"].data
            torch.testing.assert_close(kspace, _interleaved_fft(image), msg=f"{name}: not fft(input)")
            assert not torch.allclose(kspace, _interleaved_fft(target)), (
                f"{name}: kspace was derived from the target"
            )

    def test_both_chains_sync_from_input(self) -> None:
        from spectramr.data.chain.chain_plan import build_transform_chain

        config = self._config()
        for role in ("train", "val"):
            found = self._syncs(build_transform_chain(config, role))
            assert len(found) == 1
            assert found[0].source_key == "input"

    def test_kspace_arm_gets_no_sync_in_either_chain(self) -> None:
        """On a k-space arm ``input`` IS the k-space; a sync would FFT it twice (A4)."""
        from spectramr.data.chain.chain_plan import build_transform_chain

        config = self._config("m4raw")
        assert self._syncs(build_transform_chain(config, "train")) == []
        assert self._syncs(build_transform_chain(config, "val")) == []

    def test_an_unaugmented_arm_gets_no_sync_in_either_chain(self) -> None:
        """Same predicate on both sides: neither chain syncs without augmentation."""
        from spectramr.data.chain.chain_config import TransformChainConfig
        from spectramr.data.chain.chain_plan import build_transform_chain

        config = TransformChainConfig(patch_size=(16, 16, 1), dataset_type="nifti_paired")
        assert self._syncs(build_transform_chain(config, "train")) == []
        assert self._syncs(build_transform_chain(config, "val")) == []

    def test_the_shared_predicate_is_the_signal_domain_one(self) -> None:
        from spectramr.data.signal_domain import is_kspace_dataset_type

        assert is_kspace_dataset_type("m4raw")
        assert not is_kspace_dataset_type("nifti_paired")


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", [(1, 6, 5, 1), (3, 6, 5, 1), (3, 6, 5, 4)])
@pytest.mark.parametrize("strided", [False, True])
def test_channel_stack_matches_frozen_physics_sync_expression(dtype, shape, strided):
    from spectramr.data.volume_types import complex_to_channel_stacked

    g = torch.Generator().manual_seed(0)
    x = torch.randn(*shape, 2, generator=g, dtype=torch.float32 if dtype == torch.complex64 else torch.float64)
    x = torch.view_as_complex(x.contiguous())
    if strided:
        x = x.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
        assert not x.is_contiguous() or x.shape[1] == 1
    old = torch.view_as_real(x).permute(0, 4, 1, 2, 3).flatten(0, 1).contiguous()
    new = complex_to_channel_stacked(x, dim=0)
    assert torch.equal(new, old)
    assert new.dtype == old.dtype and new.shape == old.shape
    assert new.data_ptr() != torch.view_as_real(x).data_ptr()
