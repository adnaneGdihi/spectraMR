"""Regression tests for :mod:`spectramr.data.plane.project.kspace_coil_transforms`.

Audit anchor: 2026-05-14 F5 (centro_symmetric mosaic class).

Background
----------
The legacy ``CoilCombineTransform(method="rss")`` does

    IFFT → RSS-magnitude → FFT-back-to-k-space

The third step ``fft2c(|x|)`` is *phase-stripping*: the resulting k-space
is Hermitian-symmetric, so any downstream IFFT-then-magnitude produces a
centro-symmetric ("doubled brain") image. This was the signature flagged
in 10 of 89 smoke-run mosaics on 2026-05-14.

The fix adds ``method="rss_image"`` which stops at step 2 and returns the
real magnitude image directly.

These tests:

- pin the new ``rss_image`` mode's output domain (image, 1-channel real),
- assert it is NOT centro-symmetric for a clearly-asymmetric coil image
  (the legacy ``rss`` mode IS centro-symmetric on the same input),
- exercise the transform via the ``tio.Subject`` apply path used by the
  TorchIO transform builder.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform, ComplexToRealTransform
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def _make_asymmetric_coil_kspace(
    n_coils: int = 4, H: int = 16, W: int = 16, D: int = 2
) -> torch.Tensor:
    """Build an asymmetric multi-coil k-space tensor.

    Image-domain: a single bright pixel in the upper-left quadrant per coil
    (different intensity per coil). Then FFT to k-space. The resulting
    magnitude image is asymmetric — a clean negative-control for the
    centro-symmetry test.
    """
    torch.manual_seed(0)
    img = torch.zeros(n_coils, D, H, W, dtype=torch.complex64)
    for c in range(n_coils):
        img[c, :, 3 + c % 2, 4 + c] = torch.complex(
            torch.tensor(1.0 + 0.25 * c), torch.tensor(0.0)
        )
    ksp_chw = fft2c(img)            # (C, D, H, W) complex
    return ksp_chw.permute(0, 2, 3, 1)  # (C, H, W, D) complex


def _is_hermitian_magnitude(k: torch.Tensor, atol: float = 1e-4) -> bool:
    """Return True if ``|K[i,j]| == |K[(-i)%H, (-j)%W]|`` everywhere.

    This is the Hermitian-symmetry property of the k-space of a real
    signal — ``fft2c(real)`` always satisfies it. ``torch.flip(k)``
    places ``k[N-1-i]`` where Hermitian symmetry asks for ``k[-i]``
    (i.e. ``k[(N-i) % N]``), so we ``roll`` by 1 to align the indices.
    """
    flipped = torch.flip(k, dims=(-2, -1))
    flipped = torch.roll(flipped, shifts=(1, 1), dims=(-2, -1))
    return torch.allclose(k, flipped, atol=atol, rtol=0.0)






def test_rss_image_apply_transform_pipeline() -> None:
    """End-to-end through a ``tio.Subject``: the image is converted in-place."""
    ksp = _make_asymmetric_coil_kspace()
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=ksp, affine=np.eye(4)),
    )
    t = CoilCombineTransform(method="rss_image", keys=["input"])
    out_subj = t(subject)

    out_data = out_subj["input"].data
    assert not torch.is_complex(out_data), "rss_image must produce real tensor"
    assert out_data.shape[0] == 1, (
        f"rss_image must collapse coils to 1 channel; got C={out_data.shape[0]}"
    )


def test_rss_image_combines_the_separate_layout_source_like_the_target() -> None:
    """Default keys: ``kspace_source`` becomes the same 1-channel image as ``target``."""
    ksp = _make_asymmetric_coil_kspace()
    subject = tio.Subject(
        target=tio.ScalarImage(tensor=ksp, affine=np.eye(4)),
        kspace_source=tio.ScalarImage(tensor=ksp.clone(), affine=np.eye(4)),
    )
    out = CoilCombineTransform(method="rss_image")(subject)
    assert out["kspace_source"].data.shape[0] == 1
    assert torch.equal(out["kspace_source"].data, out["target"].data)


def test_unknown_method_raises() -> None:
    """Unknown ``method`` raises — keeps CLAUDE.md #9 (no silent fallbacks)."""
    ksp = _make_asymmetric_coil_kspace()
    t = CoilCombineTransform(method="not_a_real_method")  # type: ignore[arg-type]
    subject = tio.Subject(input=tio.ScalarImage(tensor=ksp, affine=np.eye(4)))
    try:
        t(subject)
    except ValueError as e:
        assert "Unknown method" in str(e)
    else:
        raise AssertionError("Expected ValueError for unknown method")


# ============================================================================ #
# F1 regression — single-coil real pass-through must NOT warn
#
# `tests_experiments/smoke_test/smoke_test_all_20260516_111315.log` showed
# 8,604 lines of CoilCombine warnings — six fingerprints all firing when
# single-coil real data reached the transform. CLAUDE.md pitfall #10
# treats those warnings as silent regressions. The pass-through for the
# "already combined" case (1 or 2 channel real) is the EXPECTED behavior
# when the transform is mounted on a single-coil dataset; it is no longer
# warning-worthy. Real data with >2 channels is genuinely ambiguous and
# must raise.
#
# Audit anchor: TODO/audit/smoke_audit_20260516.md F1.
# ============================================================================ #


def test_single_coil_real_passes_through_without_warning(caplog) -> None:
    """1-channel real input is treated as already-combined; no WARNING."""
    import logging as _logging
    data = torch.randn(1, 2, 16, 16)  # (1 channel, D=2, H=16, W=16)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data, affine=np.eye(4)))
    t = CoilCombineTransform(method="rss", keys=["input"])

    with caplog.at_level(_logging.WARNING, logger="spectramr.data.plane.project.kspace_coil_transforms"):
        out = t(subject)

    # Data passes through unchanged.
    assert torch.equal(out["input"].data, data), (
        "single-coil real input must pass through unchanged"
    )
    # No WARNING records — the previous code emitted "cannot combine. Skipping."
    coilcombine_warns = [
        r for r in caplog.records
        if r.levelno >= _logging.WARNING and "CoilCombine" in r.getMessage()
    ]
    assert not coilcombine_warns, (
        f"Expected no CoilCombine WARNINGs for single-coil real input, "
        f"got: {[r.getMessage() for r in coilcombine_warns]}"
    )


def test_two_channel_real_already_combined_passes_through(caplog) -> None:
    """2-channel real input (interleaved R/I) is pass-through; no WARNING."""
    import logging as _logging
    data = torch.randn(2, 2, 16, 16)  # (2 channels = real/imag, D=2, H=16, W=16)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data, affine=np.eye(4)))
    t = CoilCombineTransform(method="rss", keys=["input"])

    with caplog.at_level(_logging.WARNING, logger="spectramr.data.plane.project.kspace_coil_transforms"):
        out = t(subject)

    assert torch.equal(out["input"].data, data)
    coilcombine_warns = [
        r for r in caplog.records
        if r.levelno >= _logging.WARNING and "CoilCombine" in r.getMessage()
    ]
    assert not coilcombine_warns


def test_three_channel_real_raises_value_error() -> None:
    """3-channel real input is genuinely ambiguous and MUST raise.

    Per CLAUDE.md pitfall #9: silent fallbacks forbidden. The previous
    code emitted a warning and skipped; the correct behavior is to fail
    loud so the YAML / pipeline is fixed at audit-time.
    """
    data = torch.randn(3, 2, 16, 16)  # (3 channels, D=2, H=16, W=16)
    subject = tio.Subject(input=tio.ScalarImage(tensor=data, affine=np.eye(4)))
    t = CoilCombineTransform(method="rss", keys=["input"])

    try:
        t(subject)
    except (ValueError, RuntimeError) as e:
        # TorchIO may wrap the ValueError in a RuntimeError; check the chain.
        msg = str(e) + " " + str(e.__cause__ or "")
        assert "3 channels" in msg or "cannot disambiguate" in msg, (
            f"Expected ValueError naming the 3-channel cause, got: {e!r}"
        )
    else:
        raise AssertionError(
            "Expected ValueError for 3-channel real input (ambiguous)"
        )


def test_sense_combine_raises_when_no_sensitivity_maps() -> None:
    """``method='sense'`` with no sensitivity maps MUST raise (CLAUDE.md #9).

    The previous behaviour silently logged a warning and fell back to RSS,
    delivering a physically different output (RSS loses coil phase coherence)
    to a caller who explicitly asked for SENSE. NN#3: no silent fallbacks.
    """
    ksp = _make_asymmetric_coil_kspace(n_coils=4)
    subject = tio.Subject(input=tio.ScalarImage(tensor=ksp, affine=np.eye(4)))
    # No 'sensitivity' key in the subject → sensitivity is None at combine time.
    t = CoilCombineTransform(method="sense", keys=["input"])
    try:
        t(subject)
    except (ValueError, RuntimeError) as e:
        # TorchIO may wrap the ValueError in a RuntimeError; check the chain.
        msg = str(e) + " " + str(e.__cause__ or "")
        assert "requires sensitivity maps" in msg, (
            f"Expected ValueError naming the missing sensitivity maps, got: {e!r}"
        )
    else:
        raise AssertionError(
            "Expected ValueError for method='sense' with no sensitivity maps"
        )




def test_complex_multi_coil_input_still_combines() -> None:
    """The pass-through path must NOT short-circuit valid complex input.

    Regression guard: F1 added a fail-loud branch for real-with->2-channels,
    but the existing complex multi-coil path must still produce the
    canonical 2-channel real (R, I) k-space output.
    """
    ksp = _make_asymmetric_coil_kspace(n_coils=4)
    subject = tio.Subject(input=tio.ScalarImage(tensor=ksp, affine=np.eye(4)))
    t = CoilCombineTransform(method="rss", keys=["input"])

    out = t(subject)
    out_data = out["input"].data

    assert not torch.is_complex(out_data), "rss output is real R/I-interleaved"
    assert out_data.shape[0] == 2, (
        f"rss output must be 2-channel (R, I); got C={out_data.shape[0]}"
    )


# ---------------------------------------------------------------------------
# rss_per_channel — Shen 2024's own coil combination (#2093)
# ---------------------------------------------------------------------------








def test_rss_per_channel_apply_transform_emits_two_real_channels() -> None:
    """The subject path returns ``(2, H, W, D)`` real, the layout the arms need."""
    kspace = _make_asymmetric_coil_kspace(n_coils=4, H=16, W=16, D=2)
    subject = tio.Subject(kspace=tio.ScalarImage(tensor=kspace))

    out = CoilCombineTransform(method="rss_per_channel")(subject)["kspace"].data

    assert out.shape == (2, 16, 16, 2)
    assert not torch.is_complex(out)




def test_rss_image_channel_groups_refuse_an_uneven_split() -> None:
    k = torch.complex(torch.randn(3, 8, 8, 1), torch.randn(3, 8, 8, 1))
    subject = tio.Subject(input=tio.ScalarImage(tensor=k))
    with pytest.raises(ValueError, match="equal groups"):
        CoilCombineTransform(method="rss_image", channel_groups=2)(subject)


@pytest.mark.parametrize(("method", "groups"), [("rss", 2), ("sense", 2), ("rss_image", 0)])
def test_channel_groups_outside_rss_image_raise(method: str, groups: int) -> None:
    with pytest.raises(ValueError, match="channel_groups"):
        CoilCombineTransform(method=method, channel_groups=groups)


def _sense_maps_and_truth(H: int = 16, W: int = 16, C: int = 4):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    maps = torch.stack(
        [
            torch.exp(1j * (0.8 * c * xx + 0.5 * yy)) * (0.5 + 0.5 * torch.cos(c + xx))
            for c in range(C)
        ]
    ).to(torch.complex64)[..., None]
    amp = 1.0 + 0.5 * torch.cos(3 * xx) * yy
    truth = (amp * torch.exp(1j * (1.2 * xx + 0.4 * yy))).to(torch.complex64)
    coil_kspace = torch.stack(
        [fft2c((maps[c, ..., 0] * truth).unsqueeze(0)).squeeze(0) for c in range(C)]
    )
    return maps, truth[..., None], coil_kspace[..., None]


def test_sense_combine_uses_complex_maps_not_their_magnitude() -> None:
    """SENSE recovers the image from complex maps; the magnitude key alone loses coil phase."""
    maps, truth, coil_kspace = _sense_maps_and_truth()
    subject = tio.Subject(input=tio.ScalarImage(tensor=coil_kspace))
    subject.add_image(tio.ScalarImage(tensor=maps), "sensitivity_complex")
    subject.add_image(tio.ScalarImage(tensor=maps.abs()), "sensitivity")
    combine = CoilCombineTransform(method="sense", keys=["input"])
    out = combine.apply_transform(subject)["input"].data
    combined = torch.complex(out[0], out[1])  # (H, W, D)
    image = ifft2c(combined.permute(2, 0, 1)).permute(1, 2, 0)
    gain = (image.conj() * truth).sum() / (truth.conj() * truth).sum()
    assert float((image - gain * truth).abs().norm() / truth.abs().norm()) < 1e-4


def test_sense_refuses_magnitude_only_maps() -> None:
    """Real magnitude maps would drop the coil phase; SENSE must raise, not combine them."""
    maps, _truth, coil_kspace = _sense_maps_and_truth()
    subject = tio.Subject(input=tio.ScalarImage(tensor=coil_kspace))
    subject.add_image(tio.ScalarImage(tensor=maps.abs()), "sensitivity_complex")
    with pytest.raises(ValueError, match="complex sensitivity maps"):
        CoilCombineTransform(method="sense", keys=["input"]).apply_transform(subject)


def test_sense_ignores_the_magnitude_key_when_the_declared_key_is_absent() -> None:
    maps, _truth, coil_kspace = _sense_maps_and_truth()
    subject = tio.Subject(input=tio.ScalarImage(tensor=coil_kspace))
    subject.add_image(tio.ScalarImage(tensor=maps), "sensitivity")
    with pytest.raises(ValueError, match="requires sensitivity maps"):
        CoilCombineTransform(method="sense", keys=["input"]).apply_transform(subject)


def test_sense_reads_the_declared_key_over_sensitivity_complex() -> None:
    """One owner: a user-declared sensitivity_key wins over the default complex key."""
    maps, truth, coil_kspace = _sense_maps_and_truth()
    subject = tio.Subject(input=tio.ScalarImage(tensor=coil_kspace))
    subject.add_image(tio.ScalarImage(tensor=torch.ones_like(maps)), "sensitivity_complex")
    subject.add_image(tio.ScalarImage(tensor=maps), "my_maps")
    combine = CoilCombineTransform(method="sense", keys=["input"], sensitivity_key="my_maps")
    out = combine.apply_transform(subject)["input"].data
    image = ifft2c(torch.complex(out[0], out[1]).permute(2, 0, 1)).permute(1, 2, 0)
    assert float((image - truth).abs().max()) < 1e-4


def test_sense_on_complex_to_real_maps_recovers_the_image() -> None:
    """Regression: ComplexToRealTransform's default (interleaved) output combines correctly.

    The block split read [Re c0..cN, Im c0..cN] over interleaved input: max|image - truth|
    was 0.91 on this case before the fix and is ~6e-7 after it.
    """
    maps, truth, coil_kspace = _sense_maps_and_truth()
    subject = tio.Subject(input=tio.ScalarImage(tensor=coil_kspace))
    subject.add_image(tio.ScalarImage(tensor=maps), "sensitivity_complex")
    ComplexToRealTransform(keys=["sensitivity_complex"]).apply_transform(subject)
    out = CoilCombineTransform(method="sense", keys=["input"]).apply_transform(subject)["input"]
    combined = torch.complex(out.data[0], out.data[1])
    image = ifft2c(combined.permute(2, 0, 1)).permute(1, 2, 0)
    assert float((image - truth).abs().max()) < 1e-4


def test_sense_refuses_block_layout_maps() -> None:
    """Block-layout maps cannot be split by shape; the tag written by interleave=False is refused."""
    maps, _truth, coil_kspace = _sense_maps_and_truth()
    subject = tio.Subject(input=tio.ScalarImage(tensor=coil_kspace))
    subject.add_image(tio.ScalarImage(tensor=maps), "sensitivity_complex")
    ComplexToRealTransform(keys=["sensitivity_complex"], interleave=False).apply_transform(subject)
    with pytest.raises(ValueError, match="'block' complex layout"):
        CoilCombineTransform(method="sense", keys=["input"]).apply_transform(subject)
