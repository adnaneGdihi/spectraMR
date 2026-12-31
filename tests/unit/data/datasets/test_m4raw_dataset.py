"""Tests for :class:`spectramr.data.plane.datasets.m4raw.M4RawRepetitionDataset`.

Regression coverage for DC-1: ``coil_processing_mode`` must be validated at
``__init__`` time. An unrecognised mode string (e.g. a YAML typo) used to
silently fall through to RSS-combine — a NN#3 / pitfall #9 silent fallback.
The fix raises ``ValueError`` for any mode not in ``_VALID_COIL_MODES`` and
makes the RSS guard fire only for the explicit ``"rss"`` mode.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
from typing import ClassVar

import numpy as np
import pytest
import torch

import spectramr.data.m4raw.constants as m4raw_constants
import spectramr.data.m4raw.options as m4raw_options
import spectramr.data.m4raw.reads as m4raw_reads
import spectramr.data.plane.datasets.m4raw as m4raw_mod
from spectramr.config.schemas.data import repetition_rules
from spectramr.config.schemas.data.root_fields_target import VALID_TARGET_MODES
from spectramr.data.index import m4raw_identity
from spectramr.data.m4raw.constants import (
    _MIN_REPS_FOR_LOO,
    _VALID_COIL_MODES,
    REPETITION_STACK_KEY,
    TARGET_ALT_KEY,
    TARGET_ALT_PRESENT_KEY,
)
from spectramr.data.nex_averaging import reduce_reps as _average_reps
from spectramr.data.m4raw.reads import _load_reps_or_skip, _read_kspace_shape
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane_spec import m4raw_modes
from tests.utils import h5_fixture as h5fx
from tests.utils.h5py_oracle import h5py
from tests.utils.nex_oracle import phase_align

# ── NEX repetition averaging: complex_mean (legacy) vs phase_aligned_mean (fix) ──
# M4Raw reps are separate acquisitions with global phase drift, so plain complex
# k-space averaging CANCELS signal (SNR falls below a single rep). Aligning each
# rep's global phase to rep0 before averaging recovers the coherent sqrt(N) gain.


def _in_input_frame(reps, k, j, shifts):
    """Repetition ``j`` registered and phase-aligned onto ``reps[k]``."""
    pair = None if shifts is None else [shifts[k], shifts[j]]
    return _average_reps([reps[k], reps[j]], "rep_pair", 0, pair, 0)


def test_valid_target_modes_is_the_advertised_set() -> None:
    assert (
        frozenset(
            {"complex_mean", "phase_aligned_mean", "rep_pair", "r2r", "nullspace_r2r", "same_repetition"}
        )
        == VALID_TARGET_MODES
    )


def test_the_dataset_reads_the_schema_option_tables_rather_than_its_own_copies() -> None:
    assert m4raw_options.VALID_TARGET_MODES is VALID_TARGET_MODES
    assert not hasattr(m4raw_options, "N2N_PAIRINGS")
    assert m4raw_modes.AVERAGING_TARGET_MODES is repetition_rules.AVERAGING_TARGET_MODES
    # One owner: the constants module reads the identity module's set, never a copy.
    assert m4raw_constants.M4RAW_CONTRASTS is m4raw_identity.M4RAW_CONTRASTS
    assert not hasattr(m4raw_constants, "M4RAW_REPETITIONS_BY_CONTRAST")


def test_average_reps_complex_mean_is_plain_mean() -> None:
    torch.manual_seed(0)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(3)]
    assert torch.allclose(_average_reps(reps, "complex_mean"), torch.stack(reps).mean(0))


def test_average_reps_phase_aligned_recovers_signal_under_global_drift() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 2, 8, 8, dtype=torch.complex64)
    reps = [x, x * torch.exp(torch.tensor(2.0j)), x * torch.exp(torch.tensor(-1.3j))]
    aligned = _average_reps(reps, "phase_aligned_mean")
    assert torch.allclose(aligned.abs(), x.abs(), atol=1e-4)  # coherent, no cancellation
    cancelled = _average_reps(reps, "complex_mean")
    assert cancelled.abs().sum() < aligned.abs().sum()  # plain mean cancels signal


def test_average_reps_phase_aligned_matches_the_physics_reduction() -> None:
    """The loader's NEX target is the reduction the pseudo-GT reference uses."""
    from tests.utils.nex_oracle import phase_aligned_mean

    torch.manual_seed(1)
    reps = [torch.randn(3, 2, 8, 8, dtype=torch.complex64) for _ in range(3)]
    expected = torch.stack([phase_align(r, reps[0]) for r in reps]).mean(0)
    torch.testing.assert_close(
        _average_reps(reps, "phase_aligned_mean"), expected, atol=1e-6, rtol=1e-5
    )
    loo = _average_reps(reps, "phase_aligned_mean", exclude_index=1)
    torch.testing.assert_close(
        loo, phase_aligned_mean([reps[0], reps[2]], reps[1]), atol=1e-6, rtol=1e-5
    )


def test_average_reps_single_rep_passthrough() -> None:
    r = torch.randn(1, 2, 4, 4, dtype=torch.complex64)
    assert torch.allclose(_average_reps([r], "phase_aligned_mean"), r)


def test_average_reps_unknown_mode_raises() -> None:
    r = torch.randn(1, 2, 4, 4, dtype=torch.complex64)
    with pytest.raises(ValueError, match="target_mode"):
        _average_reps([r, r], "bogus")


def test_average_reps_exclude_index_drops_the_input_rep() -> None:
    """Leave-one-out target averages only the retained reps."""
    torch.manual_seed(0)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(3)]
    loo = _average_reps(reps, "complex_mean", exclude_index=0)
    expected = torch.stack(reps[1:]).mean(0)  # reps 1,2 only
    assert torch.allclose(loo, expected)


def test_average_reps_exclude_index_none_is_all_reps() -> None:
    """exclude_index=None (default) is byte-identical to the legacy average."""
    torch.manual_seed(1)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(3)]
    assert torch.allclose(
        _average_reps(reps, "complex_mean", exclude_index=None),
        _average_reps(reps, "complex_mean"),
    )


def test_average_reps_exclude_leaving_one_rep_passes_through() -> None:
    """Two reps, exclude one → the single retained rep (no empty mean).

    ``complex_mean`` returns it untouched; ``phase_aligned_mean`` returns it in
    the excluded (input) repetition's frame, as every leave-one-out mean is.
    """
    torch.manual_seed(2)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(2)]
    assert torch.allclose(_average_reps(reps, "complex_mean", exclude_index=0), reps[1])
    torch.testing.assert_close(
        _average_reps(reps, "phase_aligned_mean", exclude_index=0),
        phase_align(reps[1], reps[0]),
    )


def test_average_reps_leave_one_out_is_anchored_to_the_input_frame() -> None:
    """#1863: the leave-one-out mean sits in the excluded (input) repetition's frame.

    Asserted on the COMPLEX value. The test this replaces compared ``.abs()``,
    which both anchor conventions pass identically -- only their phase differs.
    """
    torch.manual_seed(3)
    x = torch.randn(1, 2, 8, 8, dtype=torch.complex64)
    reps = [x * torch.exp(torch.tensor(2.7j)), x, x * torch.exp(torch.tensor(-0.9j))]
    loo = _average_reps(reps, "phase_aligned_mean", exclude_index=0)
    torch.testing.assert_close(loo, reps[0], atol=1e-5, rtol=1e-5)


def _first_retained_anchor(reps: list[torch.Tensor], exclude_index: int) -> torch.Tensor:
    """The retired convention, reproduced so the test can show it goes red."""
    kept = [r for i, r in enumerate(reps) if i != exclude_index]
    ref = kept[0]
    aligned = [
        r * torch.exp(-1j * torch.angle((r * ref.conj()).sum(dim=(-2, -1), keepdim=True)))
        for r in kept
    ]
    return torch.stack(aligned).mean(0)


def _global_phase_deg(target: torch.Tensor, reference: torch.Tensor) -> float:
    """``angle(sum target * conj(reference))`` in degrees."""
    return float(torch.rad2deg(torch.angle((target * reference.conj()).sum())))


def test_average_reps_first_retained_anchor_misses_the_input_frame() -> None:
    """Planted violation: the old anchoring leaves the target at rep 1's phase."""
    torch.manual_seed(4)
    x = torch.randn(1, 2, 8, 8, dtype=torch.complex64)
    reps = [x * torch.exp(torch.tensor(1j * p)) for p in (0.0, 2.0, -1.2)]
    old = _first_retained_anchor(reps, exclude_index=0)
    new = _average_reps(reps, "phase_aligned_mean", exclude_index=0)
    assert abs(_global_phase_deg(old, reps[0])) == pytest.approx(np.degrees(2.0), abs=0.5)
    assert abs(_global_phase_deg(new, reps[0])) < 0.5


def test_leave_one_out_target_on_getitem_is_in_the_inputs_frame(tmp_path) -> None:
    """The production path: ``__getitem__`` with reps at distinct global phases.

    Repetitions of one noisy scan, each rotated by its own receiver phase; the
    leave-one-out target must land at theta ~ 0 against the input, where the
    retired anchoring (reproduced on the same repetitions) lands near rep 1's
    phase, 110 deg away.
    """
    phases = (0.3, 2.2, -1.5)
    rng = np.random.default_rng(7)
    shape = (1, 2, 16, 16)
    base = np.zeros(shape, dtype=np.complex64)
    base[..., 4:12, 4:12] = 1.0
    files, reps = [], []
    for i, phase in enumerate(phases, start=1):
        noisy = base + 0.05 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        img = (noisy * np.exp(1j * phase)).astype(np.complex64)
        k = np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
        ).astype(np.complex64)
        path = tmp_path / f"2022_T1{i:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k)
        files.append(path)
        reps.append(torch.from_numpy(k))
    ds = M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        use_repetitions=True,
        target_mode="phase_aligned_mean",
        nex_target_exclude_input=True,
    )
    subject = ds[0]
    target = _stacked_to_complex(subject["target"].data)
    inp = _stacked_to_complex(subject["input"].data)
    assert abs(_global_phase_deg(target, inp)) < 2.0
    old = _first_retained_anchor(reps, exclude_index=0)
    assert abs(_global_phase_deg(old, reps[0])) > 90.0


def test_valid_coil_modes_is_the_advertised_set() -> None:
    """The module-level frozenset pins the four accepted coil modes."""
    assert frozenset({"none", "rss", "svd", "flatten"}) == _VALID_COIL_MODES


def test_unknown_coil_processing_mode_raises() -> None:
    """A mis-typed / unsupported mode must raise, never silently RSS-combine."""
    with pytest.raises(ValueError, match="coil_processing_mode"):
        M4RawRepetitionDataset(h5_files=[], coil_processing_mode="bad_mode")


def test_a_split_target_mode_refuses_the_acquired_support_field() -> None:
    """r2r serves a split derivative, not the acquisition the field names."""
    with pytest.raises(ValueError, match="split derivative"):
        M4RawRepetitionDataset(
            h5_files=[],
            single_contrast=True,
            coil_processing_mode="rss",
            target_mode="r2r",
            n2n_pairing="ordered",
            phase_encode_axis=-1,
        )
    M4RawRepetitionDataset(
        h5_files=[], single_contrast=True, coil_processing_mode="rss",
        target_mode="r2r", n2n_pairing="ordered",
    )


@pytest.mark.parametrize("bad_mode", ["rss_kspace", "magnitude", "RSS", "auto"])
def test_unknown_coil_processing_mode_variants_raise(bad_mode: str) -> None:
    """Common typos/aliases that used to fall through to RSS now raise."""
    with pytest.raises(ValueError):
        M4RawRepetitionDataset(h5_files=[], coil_processing_mode=bad_mode)


@pytest.mark.parametrize("mode", ["none", "rss", "flatten"])
def test_valid_coil_processing_mode_does_not_raise(mode: str) -> None:
    """Every IMPLEMENTED mode constructs cleanly (empty file list = empty dataset).

    ``svd`` is deliberately excluded here -- it is recognized but inert on this
    path, so it must raise (see ``test_svd_coil_processing_mode_raises``).
    """
    ds = M4RawRepetitionDataset(h5_files=[], coil_processing_mode=mode)
    assert ds.coil_processing_mode == mode


def test_svd_coil_processing_mode_raises() -> None:
    """svd is validated but INERT on the M4Raw repetition path (only ``rss`` is
    acted on), so accepting it silently trains on uncompressed multi-coil k-space
    -- CLAUDE.md pitfall #16 (facade) / #15b. It must fail loud; the wired svd
    path is UniversalMRIDataset (``dataset_type: kspace``)."""
    with pytest.raises(NotImplementedError, match="svd"):
        M4RawRepetitionDataset(h5_files=[], coil_processing_mode="svd")


# ──────────────────────────────────────────────────────────────────────────
# F1 (smoke 2026-06-16): header-only shape index → queue-build OOM avoidance
#
# ``queue_guards.filter_patch_compatible_subjects`` has a FAST PATH that
# reads ``dataset.index`` (a list of dict records each carrying a ``shape``) so
# the spatial-extent check needs no voxel load. M4Raw exposed no ``index`` and
# its groups had no ``shape``, so the filter fell through to the slow
# ``for subj in dataset`` probe that materialises the WHOLE corpus
# (1024 vols x 38 MB ~= 39 GB) → host OOM at queue-build time, before step 1.
# See [[project_queue_build_oom_patch_filter]].
# ──────────────────────────────────────────────────────────────────────────


def _write_kspace_h5(path, shape, *, complex_dtype: bool) -> None:
    """Write a minimal M4Raw-style H5 with a ``kspace`` dataset of *shape*."""
    with h5fx.File(str(path), "w") as f:
        if complex_dtype:
            f.create_dataset("kspace", data=np.zeros(shape, dtype=np.complex64))
        else:
            # real storage with trailing real/imag axis of size 2
            f.create_dataset("kspace", data=np.zeros((*shape, 2), dtype=np.float32))


def test_read_kspace_shape_complex_returns_full_shape(tmp_path) -> None:
    """A complex-dtype kspace returns its shape verbatim (H/W trailing)."""
    p = tmp_path / "scan.h5"
    _write_kspace_h5(p, (3, 4, 32, 24), complex_dtype=True)
    assert _read_kspace_shape(p) == (3, 4, 32, 24)


def test_read_kspace_shape_real_trailing_2_drops_the_2(tmp_path) -> None:
    """Real storage ``(..., 2)`` is the complex layout; the trailing 2 drops."""
    p = tmp_path / "scan_real.h5"
    _write_kspace_h5(p, (3, 4, 32, 24), complex_dtype=False)  # stored (3,4,32,24,2)
    # the effective complex k-space shape has H/W trailing, no real/imag axis
    assert _read_kspace_shape(p) == (3, 4, 32, 24)


def test_read_kspace_shape_missing_file_returns_none(tmp_path) -> None:
    assert _read_kspace_shape(tmp_path / "nope.h5") is None


def test_read_kspace_shape_no_kspace_key_returns_none(tmp_path) -> None:
    p = tmp_path / "empty.h5"
    with h5fx.File(str(p), "w") as f:
        f.create_dataset("other", data=np.zeros((2, 2)))
    assert _read_kspace_shape(p) is None


def _build_single_contrast_ds(tmp_path, *, hw=(32, 24)):
    """Two-rep single-contrast M4Raw dataset over real on-disk H5 files."""
    h, w = hw
    files = []
    for rep in ("01", "02"):
        p = tmp_path / f"2022_T1{rep}.h5"
        _write_kspace_h5(p, (2, 4, h, w), complex_dtype=True)
        files.append(p)
    return M4RawRepetitionDataset(h5_files=files, single_contrast=True, coil_processing_mode="none")


def test_index_property_aliases_groups_and_carries_shape(tmp_path) -> None:
    """``ds.index`` exposes the group records and each has an H/W-trailing shape."""
    ds = _build_single_contrast_ds(tmp_path, hw=(32, 24))
    idx = ds.index
    assert isinstance(idx, list) and len(idx) == len(ds) == 1
    rec = idx[0]
    assert isinstance(rec, dict) and len(rec["shape"]) >= 2
    assert rec["shape"][-2] == 32 and rec["shape"][-1] == 24


# ── provenance_counts: the units a user actually checks ───────────────────
# The user's question was "the training folder has 1024 files but provenance
# says 768 -- is 25 % of my data missing?". It was not: 1024 files collapse to
# 384 (patient, contrast) groups, x4 samples_per_volume = 1536 patches, /2
# batch_size (drop_last) = 768 batches. Four different units, one number on the
# record. This hook puts the other three there too.


def test_provenance_counts_separates_files_from_groups(tmp_path) -> None:
    """Files on disk and groups in the index are different counts.

    The fixture is two repetitions of ONE contrast, so two files collapse to a
    single group -- the exact ratio that makes a batch-derived number look like
    data loss when compared against a file listing.
    """
    ds = _build_single_contrast_ds(tmp_path)
    counts = ds.provenance_counts()
    assert counts["files"] == 2
    assert counts["groups"] == len(ds) == 1
    assert counts["patients"] == 1
    assert counts["per_contrast"] == {"T1": 1}


# ── files_per_contrast: the 3/3/2 repetition asymmetry (#1392) ─────────────
# ``per_contrast`` counts groups, so M4Raw's uneven repetition budget is
# invisible on the record: 30 subjects per contrast reads {T1:30, T2:30,
# FLAIR:30} whether FLAIR ships 2 repetitions or 3. The NEX target is an average
# over those repetitions, so the difference is not bookkeeping -- it changes what
# the target IS, per contrast.


@pytest.mark.differential
def test_provenance_counts_opens_no_voxel_data(tmp_path, monkeypatch) -> None:
    """Counting is metadata-only -- it must never touch an HDF5 file.

    ``describe_dataloader`` calls this during startup provenance, and a count
    that opened 1024 volumes to answer "how many files?" would be the same
    full-corpus materialisation the queue-filter fast path exists to avoid
    (non-negotiable 9).
    """
    ds = _build_single_contrast_ds(tmp_path)

    def _boom(*a, **k):
        raise AssertionError("provenance_counts must not open voxel data")

    monkeypatch.setattr(h5py, "File", _boom)
    assert ds.provenance_counts()["files"] == 2


# ── Double k-space normalization: dataset AND transform both fired ────────────
# ``data.normalize_kspace`` is read by TWO independent normalizers that both run
# on the same tensor: ``M4RawRepetitionDataset.__getitem__`` (percentile divide +
# log1p) and ``KSpaceNormalizationTransform``, which the dataset then applies
# itself via ``self.transform(subject)``. The result is a double percentile
# divide + double log1p, and the transform OVERWRITES ``subject['kspace_scale']``
# so the dataset's scale is lost and the normalization is not invertible.
#
# Per CLAUDE.md the canonical home for a morphing op is ``data/transforms/`` —
# the dataset matches and serves, the transform morphs.


def _write_structured_kspace_h5(path, *, slices=1, coils=2, hw=(16, 16), header: bytes | None = None) -> None:
    """M4Raw-style H5 whose k-space has a realistic DC-vs-periphery range."""
    h, w = hw
    rng = np.random.default_rng(0)
    img = np.zeros((slices, coils, h, w), dtype=np.complex64)
    img[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    img += 0.01 * rng.standard_normal(img.shape).astype(np.float32)
    ksp = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    ).astype(np.complex64)
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=ksp)
        if header is not None:
            f["ismrmrd_header"] = header


def _stacked_to_complex(t: torch.Tensor) -> torch.Tensor:
    """``(2C, H, W, S)`` real-interleaved → ``(S, C, H, W)`` complex."""
    real, imag = t[0::2], t[1::2]  # (C, H, W, S)
    return torch.complex(real, imag).permute(3, 0, 1, 2)


def _build_normalizing_ds(tmp_path, *, transform=None):
    """Single-contrast M4Raw dataset with k-space normalization enabled."""
    files = []
    for rep in ("01", "02"):
        p = tmp_path / f"2022_T1{rep}.h5"
        _write_structured_kspace_h5(p)
        files.append(p)
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        normalize_kspace=True,
        kspace_percentile=0.95,
        log_scaling=True,
        use_repetitions=True,
        transform=transform,
    )






def test_normalize_kspace_without_a_transform_raises(tmp_path) -> None:
    """No silent skip: the dataset cannot honour normalize_kspace on its own.

    Since the transform owns normalization, asking for it with nothing attached
    to apply it would quietly serve raw k-space (pitfall #9).
    """
    with pytest.raises(ValueError, match="normalize_kspace=True but no transform"):
        _build_normalizing_ds(tmp_path, transform=None)


def _load_raw_target(tmp_path) -> torch.Tensor:
    """The unnormalized target the dataset should be serving: mean over reps."""
    reps = []
    for rep in ("01", "02"):
        with h5fx.File(str(tmp_path / f"2022_T1{rep}.h5"), "r") as f:
            reps.append(torch.from_numpy(f["kspace"][()]).to(torch.complex64))
    return _average_reps(reps, "complex_mean")


# ── the leave-one-out NEX gate must not decline silently (issue #695) ────────
#
# `nex_target_exclude_input` drops the input rep from the averaged target so
# target and input noise are uncorrelated. It needs >=3 reps: with 2, LOO would
# leave a single noisy rep and defeat the purpose, so it falls back to the
# all-reps average. The fallback is correct; being silent about it is not.
#
# M4Raw ships FLAIR at 2 reps and T1/T2 at 3, and `single_contrast=True` puts
# all of them in one run as independent samples. So a run that asked for an
# unbiased target gets one for some samples and not others, and the reported
# PSNR/SSIM is an average over two different references. Nothing said so.


def _build_loo_ds(
    tmp_path,
    *,
    n_reps: int,
    exclude_input: bool = True,
    nex_fallback: str = "all_reps",
    target_mode: str = "phase_aligned_mean",
):
    """Single-contrast dataset with exactly ``n_reps`` repetitions.

    ``nex_fallback`` defaults to the DECLARED acceptance of the all-reps
    reference: since the cohort review (T0.1) the schema default ``error``
    refuses a <3-rep group at construction, so the decline-warning path these
    tests pin is reachable only once the arm has declared ``all_reps``.
    """
    files = []
    for i in range(1, n_reps + 1):
        p = tmp_path / f"2022_T1{i:02d}.h5"
        _write_structured_kspace_h5(p)
        files.append(p)
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        use_repetitions=True,
        target_mode=target_mode,
        nex_target_exclude_input=exclude_input,
        nex_fallback=nex_fallback,
    )


def test_loo_declining_on_two_reps_is_reported(tmp_path, caplog) -> None:
    """The whole point: the silent fallback now leaves evidence."""
    ds = _build_loo_ds(tmp_path, n_reps=2)
    with caplog.at_level(logging.WARNING, logger=m4raw_mod.logger.name):
        ds[0]
    assert any(
        "nex_target_exclude_input=True" in r.getMessage()
        and "leave-one-out needs >=3" in r.getMessage()
        for r in caplog.records
    ), f"no decline warning; saw {[r.getMessage() for r in caplog.records]}"


def test_loo_firing_on_three_reps_is_silent(tmp_path, caplog) -> None:
    """Anti-vacuity: the warning must be about the DECLINE, not about the flag.

    Without this, a warning emitted unconditionally would satisfy the test
    above while telling the reader nothing.
    """
    ds = _build_loo_ds(tmp_path, n_reps=3)
    with caplog.at_level(logging.WARNING, logger=m4raw_mod.logger.name):
        ds[0]
    assert not [r for r in caplog.records if "nex_target_exclude_input" in r.getMessage()]


def test_no_warning_when_loo_was_never_requested(tmp_path, caplog) -> None:
    """A 2-rep arm that never asked for LOO is not doing anything surprising."""
    ds = _build_loo_ds(tmp_path, n_reps=2, exclude_input=False)
    with caplog.at_level(logging.WARNING, logger=m4raw_mod.logger.name):
        ds[0]
    assert not [r for r in caplog.records if "nex_target_exclude_input" in r.getMessage()]


def test_the_decline_is_reported_once_per_rep_count(tmp_path, caplog) -> None:
    """Per-sample logging would spam a real run; the evidence must still land.

    Pins the de-duplication key as the rep COUNT, so a run holding both a 2-rep
    and a (hypothetical) 1-rep group reports both rather than only the first.
    """
    ds = _build_loo_ds(tmp_path, n_reps=2)
    with caplog.at_level(logging.WARNING, logger=m4raw_mod.logger.name):
        for _ in range(4):
            ds[0]
    hits = [r for r in caplog.records if "nex_target_exclude_input" in r.getMessage()]
    assert len(hits) == 1, f"expected one report, got {len(hits)}"
    assert ds._loo_declined_reported == {2}


class TestSingleSurvivingRepIsRefused:
    """B8's expensive half: with one rep, `target = kspace_reps[0]` — the
    INPUT — so the arm trains the identity while the config says denoising."""

    def test_a_group_with_one_repetition_is_refused(self, tmp_path) -> None:
        """One repetition makes the NEX target the input itself."""
        from tests.fixtures import m4raw_slice_volumes as vols

        files = vols.write_group(tmp_path, "2022061001", seed=1)
        ds = M4RawRepetitionDataset(
            files[:1],
            single_contrast=True,
            coil_processing_mode="none",
            target_mode="phase_aligned_mean",
        )
        with pytest.raises(RuntimeError, match="only 1 of 1 repetitions"):
            ds[0]

class TestRepetitionCountsDecideWhetherLOOIsEvenPossible:
    """Issue #1172: M4Raw ships 3 reps for T1/T2 and 2 for FLAIR.

    The module docstring claimed 6/6/4, contradicting the ``#695`` comment in
    ``__init__`` (which was right). The counts are not trivia — they decide
    whether ``nex_target_exclude_input`` can engage at all, so a reader who
    trusted the wrong figures would conclude that FLAIR's input/target noise
    correlation is a configuration choice. It is not.

    Encoded as behaviour rather than prose so the correction cannot rot back.
    """

    #: Ground truth, confirmed 2026-08-17.
    M4RAW_REPS: ClassVar[dict[str, int]] = {"T1": 3, "T2": 3, "FLAIR": 2}

    def test_loo_is_available_for_t1_and_t2_but_not_flair(self) -> None:
        """The partition the threshold actually draws."""
        eligible = {contrast: n >= _MIN_REPS_FOR_LOO for contrast, n in self.M4RAW_REPS.items()}
        assert eligible == {"T1": True, "T2": True, "FLAIR": False}

    def test_the_stale_6_6_4_figures_would_have_hidden_the_flair_case(self) -> None:
        """Why the wrong docstring mattered, not just that it was wrong.

        Under 6/6/4 every contrast clears the threshold, so the FLAIR
        impossibility is invisible — the reader is told to "flip it cohort-wide"
        for a knob that cannot engage.
        """
        stale = {"T1": 6, "T2": 6, "FLAIR": 4}
        assert all(n >= _MIN_REPS_FOR_LOO for n in stale.values())
        assert not all(n >= _MIN_REPS_FOR_LOO for n in self.M4RAW_REPS.values())

    def test_loo_at_the_flair_count_would_leave_a_single_rep(self) -> None:
        """The reason the threshold is 3 and not 2.

        At 2 reps, excluding the input leaves rep1 alone: not an average, no
        sqrt(N) gain, and a *noisier* reference than the all-reps mean. The gate
        declining is therefore correct behaviour, not a limitation.
        """
        reps = [torch.randn(2, 4, 4, dtype=torch.complex64) for _ in range(2)]
        loo = _average_reps(reps, "complex_mean", exclude_index=0)
        assert torch.allclose(loo, reps[1]), (
            "at 2 reps a leave-one-out 'average' is just the other rep"
        )
        all_reps = _average_reps(reps, "complex_mean")
        assert not torch.allclose(loo, all_reps)

    def test_nex_snr_gain_follows_the_real_counts(self) -> None:
        """sqrt(3) / sqrt(2), not the sqrt(4) = 2 the architecture doc claimed."""
        import math

        assert math.sqrt(self.M4RAW_REPS["T1"]) == pytest.approx(1.732, abs=1e-3)
        assert math.sqrt(self.M4RAW_REPS["FLAIR"]) == pytest.approx(1.414, abs=1e-3)
        assert math.sqrt(4) == 2.0  # the figure that was wrong, for contrast


def test_getitem_publishes_the_contrast_name_beside_the_index(tmp_path) -> None:
    """The subject carries ``contrast`` ("T1"), not only ``contrast_idx`` (0).

    The per-case CSV writer is a generic reporting component in
    ``infrastructure/reporting/``; giving it only the integer would force it to
    carry a copy of M4Raw's 0=T1/1=T2/2=FLAIR vocabulary, coupling a generic
    component to one dataset. The name is read off the index record rather than
    re-parsed from the filename — ``stem.split("_")`` is already spelled in
    ``_build_index`` and ``_build_federated_pairs`` and a third copy would
    drift (non-negotiable 17).
    """
    ds = _build_single_contrast_ds(tmp_path)
    subject = ds[0]
    assert subject["contrast"] == "T1"
    assert int(subject["contrast_idx"]) == 0


def test_published_contrast_is_a_plain_string_so_collation_keeps_it_per_sample(
    tmp_path,
) -> None:
    """A tensor would be stacked; a string survives as a per-sample list.

    ``ImageCollateStrategy`` routes non-tensor values through its
    ``collated[key] = items`` branch, which is what lets a batch report the
    contrast of each sample it holds instead of one stacked number.
    """
    from spectramr.data.collation.strategies import ImageCollateStrategy

    ds = _build_single_contrast_ds(tmp_path)
    subject = ds[0]
    assert isinstance(subject["contrast"], str)

    batch = ImageCollateStrategy().collate(
        [
            {"input": torch.zeros(1, 2, 2), "contrast": "T1", "file_id": "a"},
            {"input": torch.zeros(1, 2, 2), "contrast": "FLAIR", "file_id": "b"},
        ]
    )
    assert batch["contrast"] == ["T1", "FLAIR"]


class TestM4RawRepetitionsByContrast:
    """``M4RAW_REPETITIONS_BY_CONTRAST`` is the producer-owned SSOT for the
    3/3/2 fact (#1172).

    Before it existed the counts lived only in prose -- this module's docstring
    and the ``_MIN_REPS_FOR_LOO`` comment -- so no checker could consume them
    and ``model_kwargs.num_repetitions`` was validated against nothing. Four
    arms shipped an unsatisfiable ``4`` as a result (#1173).
    """

    def test_counts_match_the_documented_corpus(self) -> None:
        from spectramr.data.index.m4raw_identity import M4RAW_REPETITIONS_BY_CONTRAST

        assert M4RAW_REPETITIONS_BY_CONTRAST == {"T1": 3, "T2": 3, "FLAIR": 2}

    def test_pd_is_absent_rather_than_guessed(self) -> None:
        """The module docstring records PD as "variable", so no literal is
        correct for it. Absent is a state to report; a consumer must skip, not
        read a missing key as zero (non-negotiable 3)."""
        from spectramr.data.index.m4raw_identity import M4RAW_REPETITIONS_BY_CONTRAST

        assert "PD" not in M4RAW_REPETITIONS_BY_CONTRAST

    def test_it_is_not_contrast_map(self) -> None:
        """PLANT: the coincidence that would have made a wrong fixture look
        confirmed.

        ``CONTRAST_MAP`` is a keyword -> integer CLASS INDEX map. Its
        ``"FLAIR": 2`` entry agrees with FLAIR's true repetition count by pure
        collision, so a checker that reached for ``CONTRAST_MAP`` would look
        right on the one contrast a reviewer is most likely to spot-check --
        and would then report T1 as having 0 repetitions and T2 as having 1.

        If someone ever collapses these two maps into one, this test is what
        catches it.
        """
        from spectramr.data.index.m4raw_identity import M4RAW_REPETITIONS_BY_CONTRAST
        from spectramr.data.m4raw.constants import CONTRAST_MAP

        assert CONTRAST_MAP != M4RAW_REPETITIONS_BY_CONTRAST
        # The collision that makes the confusion plausible:
        assert CONTRAST_MAP["FLAIR"] == M4RAW_REPETITIONS_BY_CONTRAST["FLAIR"] == 2
        # ...and the readings that expose it as a collision:
        assert CONTRAST_MAP["T1"] == 0 and M4RAW_REPETITIONS_BY_CONTRAST["T1"] == 3
        assert CONTRAST_MAP["T2"] == 1 and M4RAW_REPETITIONS_BY_CONTRAST["T2"] == 3

    def test_the_loo_gate_agrees_with_the_map(self) -> None:
        """``_MIN_REPS_FOR_LOO`` and this map are two statements of one fact and
        must not drift: LOO is available exactly for the contrasts whose count
        reaches the threshold (T1/T2), and structurally impossible for FLAIR."""
        from spectramr.data.index.m4raw_identity import M4RAW_REPETITIONS_BY_CONTRAST
        from spectramr.data.m4raw.constants import _MIN_REPS_FOR_LOO

        eligible = {c for c, n in M4RAW_REPETITIONS_BY_CONTRAST.items() if n >= _MIN_REPS_FOR_LOO}
        assert eligible == {"T1", "T2"}


# ──────────────────────────────────────────────────────────────────────────
# Leave-one-out NEX reference: the <3-rep contract (cohort review T0.1, #695)
# ──────────────────────────────────────────────────────────────────────────


def _build_reps_ds(tmp_path, *, n_reps: int, hw=(32, 24), **kw):
    """Single-contrast M4Raw dataset with ``n_reps`` on-disk repetitions."""
    h, w = hw
    files = []
    for rep in range(1, n_reps + 1):
        p = tmp_path / f"2022_T1{rep:02d}.h5"
        _write_kspace_h5(p, (2, 4, h, w), complex_dtype=True)
        files.append(p)
    return M4RawRepetitionDataset(
        h5_files=files, single_contrast=True, coil_processing_mode="none", **kw
    )


def test_valid_nex_fallbacks_is_the_advertised_set() -> None:
    from spectramr.data.m4raw.constants import _VALID_NEX_FALLBACKS

    assert frozenset({"error", "all_reps"}) == _VALID_NEX_FALLBACKS


def test_unknown_nex_fallback_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unknown nex_fallback"):
        _build_reps_ds(tmp_path, n_reps=3, nex_target_exclude_input=True, nex_fallback="warn")


def test_leave_one_out_refuses_a_two_rep_group_at_construction(tmp_path) -> None:
    """The #695 shape: a 2-rep contrast under leave-one-out used to fall back to
    the correlated all-reps average with only a warning. The default now
    refuses BEFORE any sample is served, naming the contrast and the fix."""
    with pytest.raises(ValueError, match=r"fewer than 3 repetitions.*T1.*nex_fallback: all_reps"):
        _build_reps_ds(tmp_path, n_reps=2, nex_target_exclude_input=True)


def test_the_loo_minimum_is_not_bypassed_for_averaging_modes(tmp_path) -> None:
    """Anti-vacuity for the test above: every averaging mode still refuses.

    An early return placed one line too high would silently disable the whole
    #695 contract, and the r2r test alone could not tell.
    """
    with pytest.raises(ValueError, match="fewer than 3 repetitions"):
        _build_reps_ds(
            tmp_path,
            n_reps=2,
            target_mode="phase_aligned_mean",
            nex_target_exclude_input=True,
        )


def test_no_leave_one_out_never_consults_the_fallback(tmp_path) -> None:
    """With the all-reps reference the fallback is irrelevant: a 2-rep group
    constructs and serves exactly as before."""
    ds = _build_reps_ds(tmp_path, n_reps=2, nex_target_exclude_input=False)
    assert ds[0] is not None
    assert ds._loo_declined_reported == set()


def test_use_repetitions_false_serves_rep0_for_both_and_skips_the_loo_check(tmp_path) -> None:
    """``use_repetitions=False`` is the declared identity/debug mode; the
    leave-one-out contract has nothing to refuse there."""
    ds = _build_reps_ds(tmp_path, n_reps=2, use_repetitions=False, nex_target_exclude_input=True)
    assert ds[0] is not None


class TestRepPairTarget:
    """``target_mode: rep_pair`` -- the Noise2Noise repetition pair (cohort review 2026-09-02)."""

    @staticmethod
    def _reps(n: int = 3, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        return [
            torch.complex(torch.randn(1, 8, 8, generator=g), torch.randn(1, 8, 8, generator=g))
            for _ in range(n)
        ]

    def test_the_pair_is_another_repetition_aligned_to_the_input(self) -> None:
        """The fires-test: the target is never the input rep, its magnitude is another
        rep's, and its global phase is aligned to the input (real-positive dot)."""
        reps = self._reps()
        target = _average_reps(reps, "rep_pair", exclude_index=0)
        assert not torch.allclose(target, reps[0])
        assert torch.allclose(target.abs(), reps[1].abs(), atol=1e-6)
        dot = (target * reps[0].conj()).sum()
        assert dot.imag.abs().item() < 1e-4 * dot.abs().item() and dot.real.item() > 0

    def test_the_pair_is_not_an_average(self) -> None:
        reps = self._reps()
        target = _average_reps(reps, "rep_pair", exclude_index=0)
        mean = _average_reps(reps, "phase_aligned_mean", exclude_index=0)
        assert not torch.allclose(target.abs(), mean.abs())

    def test_the_input_index_is_mandatory(self) -> None:
        """Planted violation: a pair that may contain the input is the identity task."""
        with pytest.raises(ValueError, match="exclude_index"):
            _average_reps(self._reps(), "rep_pair")

    def test_a_single_repetition_has_no_pair(self) -> None:
        with pytest.raises(ValueError, match="at least one repetition besides the input"):
            _average_reps(self._reps(1), "rep_pair", exclude_index=0)

    def test_two_repetitions_suffice_on_the_dataset(self, tmp_path) -> None:
        """A 2-rep group (FLAIR on M4Raw) is a valid pair, where leave-one-out averaging needs 3."""
        ds = _build_loo_ds(tmp_path, n_reps=2, target_mode="rep_pair", nex_fallback="error")
        # The synthetic writer seeds every file identically; give the second
        # repetition its own noise so a pair is distinguishable from the input.
        rng = np.random.default_rng(7)
        with h5fx.File(str(tmp_path / "2022_T102.h5"), "r+") as f:
            k = f["kspace"][()]
            f["kspace"][...] = k + (0.05 * rng.standard_normal(k.shape)).astype(np.complex64)
        subject = ds[0]
        inp = subject["input"].data if hasattr(subject["input"], "data") else subject["input"]
        tgt = subject["target"].data if hasattr(subject["target"], "data") else subject["target"]
        assert inp.shape == tgt.shape
        assert not torch.allclose(inp, tgt)

    def test_a_one_repetition_group_is_refused_whatever_the_fallback(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="fewer than 2"):
            _build_loo_ds(tmp_path, n_reps=1, target_mode="rep_pair", nex_fallback="all_reps")


class TestSameRepetitionTarget:
    """``target_mode: same_repetition`` -- the input repetition, fully sampled, is the target."""

    @staticmethod
    def _ds_with_distinct_reps(tmp_path, n_reps: int):
        ds = _build_loo_ds(tmp_path, n_reps=n_reps, target_mode="same_repetition", nex_fallback="error")
        # The synthetic writer seeds every file identically; give each later
        # repetition its own noise so the input is distinguishable from the others.
        rng = np.random.default_rng(11)
        for i in range(2, n_reps + 1):
            with h5fx.File(str(tmp_path / f"2022_T1{i:02d}.h5"), "r+") as f:
                k = f["kspace"][()]
                f["kspace"][...] = k + (0.05 * rng.standard_normal(k.shape)).astype(np.complex64)
        return ds

    @staticmethod
    def _data(subject, key: str) -> torch.Tensor:
        value = subject[key]
        return value.data if hasattr(value, "data") else value

    @pytest.mark.parametrize("n_reps", [2, 3])
    def test_the_target_is_the_input_repetition(self, tmp_path, n_reps: int) -> None:
        """The fires-test: input and target are the same excitation, on 2-rep (FLAIR) and 3-rep groups."""
        subject = self._ds_with_distinct_reps(tmp_path, n_reps)[0]
        assert torch.equal(self._data(subject, "input"), self._data(subject, "target"))

    def test_average_reps_refuses_it(self) -> None:
        """The target is built at the construction site; the reduction refuses a mode that is not an average."""
        reps = TestRepPairTarget._reps()
        with pytest.raises(ValueError, match="is not an average"):
            _average_reps(reps, "same_repetition", exclude_index=0)

    def test_leave_one_out_is_not_refused_on_two_repetition_groups(self, tmp_path) -> None:
        """The exclude flag serves the validation split; the training target needs no second rep."""
        assert len(_build_loo_ds(tmp_path, n_reps=2, target_mode="same_repetition")) > 0

    def test_the_schema_accepts_it_for_training_only(self) -> None:
        from pydantic import ValidationError

        from spectramr.config.schemas.data import DataConfigSchema

        DataConfigSchema(target_mode="same_repetition")
        with pytest.raises(ValidationError):
            DataConfigSchema(val_target_mode="same_repetition")

# ── Slice-level records (#1757) ───────────────────────────────────────────────
# ``slice_level_records`` expands each (patient, contrast) group into one record
# per slice and reads ``f["kspace"][slice]`` for every repetition of that record.
# The per-group route is the reference: a slice record must equal the matching
# slice of the volume path, and the default path must not move at all.


def _write_varied_kspace_h5(path, *, slices, coils=2, hw=(16, 16), seed=0, leader=0) -> None:
    """Structured k-space whose slices and repetitions all differ (``seed``).

    ``leader`` boosts one coil on every slice so the RSS phase-reference coil
    (the highest-energy coil) is the same whichever slices are loaded; ``None``
    boosts a different coil per slice so the leader varies.
    """
    h, w = hw
    rng = np.random.default_rng(seed)
    img = np.zeros((slices, coils, h, w), dtype=np.complex64)
    img[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    img += 0.05 * rng.standard_normal(img.shape).astype(np.float32)
    for s in range(slices):
        img[s, leader if leader is not None else s % coils] *= 3.0
    ksp = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    ).astype(np.complex64)
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=ksp)


def _slice_route_pair(tmp_path, *, slices=(3, 2), mode="none", leader=0):
    """(volume dataset, slice dataset) over the same files.

    Two single-contrast groups (``p1``, ``p2``) of two repetitions each, with
    ``slices`` slices per group, so the record count is a sum, not a product.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = []
    for g, (patient, n) in enumerate(zip(("p1", "p2"), slices, strict=True)):
        for rep in (1, 2):
            p = tmp_path / f"{patient}_T1{rep:02d}.h5"
            _write_varied_kspace_h5(p, slices=n, seed=10 * g + rep, leader=leader)
            files.append(p)
    kw = {
        "single_contrast": True,
        "coil_processing_mode": mode,
        "target_mode": "phase_aligned_mean",
    }
    return (
        M4RawRepetitionDataset(files, **kw),
        M4RawRepetitionDataset(files, slice_level_records=True, **kw),
    )


def test_slice_route_len_is_the_sum_of_slice_counts(tmp_path) -> None:
    vol, sl = _slice_route_pair(tmp_path, slices=(3, 2))
    assert len(vol) == 2
    assert len(sl) == 3 + 2
    assert [r["slice_index"] for r in sl.index] == [0, 1, 2, 0, 1]
    assert [r["group_index"] for r in sl.index] == [0, 0, 0, 1, 1]
    assert [r["shape"] for r in sl.index] == [(1, 2, 16, 16)] * 5


def test_slice_record_equals_the_slice_of_the_volume_path(tmp_path) -> None:
    """The fires-test: every tensor a slice record serves is the matching slice
    of what the per-group route serves, and the record is a depth-1 subject."""
    vol, sl = _slice_route_pair(tmp_path, slices=(3, 2))
    volumes = [vol[0], vol[1]]
    for k, rec in enumerate(sl.index):
        g, s = rec["group_index"], rec["slice_index"]
        subject = sl[k]
        for key in ("input", "target", "kspace"):
            assert subject[key].data.shape[-1] == 1
            assert torch.equal(subject[key].data, volumes[g][key].data[..., s : s + 1]), (k, key)
        assert int(subject["contrast_idx"]) == int(volumes[g]["contrast_idx"])
        assert subject["contrast"] == volumes[g]["contrast"]
        assert subject["file_id"] == volumes[g]["file_id"]
        assert int(subject["slice_index"]) == s
    # The per-group route publishes no slice key: nothing about it moved.
    assert "slice_index" not in volumes[0]


def test_the_target_is_the_per_slice_nex_average(tmp_path) -> None:
    """A NEX target is per slice already; the slice route averages the same
    two repetitions of one slice that the volume path averages for all."""
    vol, sl = _slice_route_pair(tmp_path, slices=(2, 2))
    full = vol[0]["target"].data
    assert not torch.equal(vol[0]["input"].data, full)  # repetitions differ
    assert torch.equal(sl[1]["target"].data, full[..., 1:2])


@pytest.mark.parametrize("leader", [0, None])
def test_rss_slice_record_equals_the_slice_of_the_volume_path(tmp_path, leader) -> None:
    """The phase-reference coil is chosen per slice from the input repetition, so a slice
    record equals the matching slice of the volume path, including when the leading
    coil varies from slice to slice."""
    vol, sl = _slice_route_pair(tmp_path, slices=(3, 2), mode="rss", leader=leader)
    for k, rec in enumerate(sl.index):
        g, s = rec["group_index"], rec["slice_index"]
        for key in ("input", "target"):
            assert torch.equal(sl[k][key].data, vol[g][key].data[..., s : s + 1]), (k, key)


def test_the_slice_level_records_knob_states_the_reference_rule() -> None:
    """The knob's description is what a user reads; it must match the test above."""
    from spectramr.config.schemas.data import DataConfigSchema

    description = DataConfigSchema.model_fields["slice_level_records"].description
    assert "per slice on both routes" in description


@pytest.mark.slow
def test_a_shuffled_two_worker_epoch_is_bit_identical_to_the_previous_path(tmp_path) -> None:
    """Forkserver workers, seeded shuffle: the old reader + old collate hash the same per batch."""
    from torch.utils.data import DataLoader

    from tests.unit.data.datasets import _m4raw_epoch_oracle as oracle

    ds = oracle.build_dataset(tmp_path)

    def epoch(collate_fn) -> list[str]:
        loader = DataLoader(
            ds,
            batch_size=2,
            shuffle=True,
            num_workers=2,
            multiprocessing_context="forkserver",
            generator=torch.Generator().manual_seed(7),
            collate_fn=collate_fn,
        )
        return [oracle.batch_digest(b) for b in loader]

    before = epoch(oracle.previous_collate)
    after = epoch(oracle.current_collate)
    assert len(before) == len(ds) // 2 and before == after


def test_provenance_counts_on_the_slice_route(tmp_path) -> None:
    """``groups`` keeps counting groups; the record count is its own key."""
    vol, sl = _slice_route_pair(tmp_path, slices=(3, 2))
    assert sl.provenance_counts() == {
        "groups": 2,
        "patients": 2,
        "files": 4,
        "per_contrast": {"T1": 2},
        "files_per_contrast": {"T1": 4},
        "slice_records": 5,
    }
    per_group = vol.provenance_counts()
    assert "slice_records" not in per_group
    assert per_group["groups"] == 2 and per_group["per_contrast"] == {"T1": 2}


def _federated_files(tmp_path, *, t1_slices=2, t2_slices=2):
    files = []
    for contrast, n in (("T1", t1_slices), ("T2", t2_slices)):
        for rep in (1, 2):
            p = tmp_path / f"p1_{contrast}{rep:02d}.h5"
            _write_varied_kspace_h5(p, slices=n, seed=rep + (0 if contrast == "T1" else 5))
            files.append(p)
    return files


def test_federated_slice_route_pairs_source_and_target_per_slice(tmp_path) -> None:
    files = _federated_files(tmp_path)
    kw = {"single_contrast": False, "coil_processing_mode": "none"}
    vol = M4RawRepetitionDataset(files, **kw)
    sl = M4RawRepetitionDataset(files, slice_level_records=True, **kw)
    assert len(vol) == 1 and len(sl) == 2
    whole = vol[0]
    for s in range(2):
        subject = sl[s]
        for key in ("input", "target"):
            assert subject[key].data.shape[-1] == 1
            assert torch.equal(subject[key].data, whole[key].data[..., s : s + 1])
        assert int(subject["slice_index"]) == s
        assert int(subject["federated_target_channel_start"]) == int(
            whole["federated_target_channel_start"]
        )


def test_federated_slice_route_refuses_sides_with_different_slice_counts(tmp_path) -> None:
    files = _federated_files(tmp_path, t1_slices=2, t2_slices=3)
    with pytest.raises(ValueError, match="different slice counts per side"):
        M4RawRepetitionDataset(
            files, single_contrast=False, coil_processing_mode="none", slice_level_records=True
        )


def test_an_unreadable_header_refuses_the_slice_route_at_construction(tmp_path) -> None:
    """The per-group route tolerates a group without a stamped shape (it falls
    to the slow filter); the slice route cannot build its index without the
    slice count and says which file, rather than guessing."""
    files = []
    for rep in ("01", "02"):
        p = tmp_path / f"p1_T1{rep}.h5"
        with h5fx.File(str(p), "w") as f:
            f.create_dataset("not_kspace", data=np.zeros((2, 2)))
        files.append(p)
    M4RawRepetitionDataset(files, single_contrast=True, coil_processing_mode="none")  # loads
    with pytest.raises(ValueError, match=r"p1_T101\.h5.*could not be read"):
        M4RawRepetitionDataset(
            files, single_contrast=True, coil_processing_mode="none", slice_level_records=True
        )


def test_dry_iter_has_one_shell_per_slice_record(tmp_path) -> None:
    """``tio.Queue.iterations_per_epoch`` walks ``dry_iter``; with
    ``samples_per_volume: 1`` that makes an epoch exactly one pass over the
    slices, which is the whole no-double-sampling argument."""
    _vol, sl = _slice_route_pair(tmp_path, slices=(3, 2))
    assert len(sl.dry_iter()) == 5


# ── target_mode='r2r': Recorrupted-to-Recorrupted from ONE excitation ───────
# The arithmetic lives in infrastructure/physics/m4raw_noise.py and is tested
# there. What these pin is the DATASET's half of the contract: that it branches
# before the repetition logic, that it does not skip single-excitation groups,
# and that it injects on the sampled support of RAW k-space.


def _write_noisy_kspace_h5(path, shape, *, unsampled_cols: int = 0) -> None:
    """M4Raw-style H5 with non-zero k-space and optional zero-filled PE columns.

    The shipped ``_write_kspace_h5`` writes zeros, which r2r refuses (a wholly
    zero k-space has no sampled support to inject into).
    """
    rng = np.random.default_rng(0)
    data = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    if unsampled_cols:
        data[..., -unsampled_cols:] = 0
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=data)


def _build_r2r_ds(tmp_path, *, reps=("01", "02"), **kw):
    files = []
    for rep in reps:
        p = tmp_path / f"2022_T1{rep}.h5"
        _write_noisy_kspace_h5(p, (2, 4, 32, 24))
        files.append(p)
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        use_repetitions=True,
        target_mode="r2r",
        n2n_pairing="ordered",
        **kw,
    )


class TestR2RTargetMode:
    def test_a_single_excitation_group_is_served_not_skipped(self, tmp_path) -> None:
        """r2r needs ONE repetition; a 1-rep group is exactly the data the arm trains on."""
        ds = _build_r2r_ds(tmp_path, reps=("01",))
        assert len(ds) == 1
        assert ds[0]["input"].data.shape[0] == 8  # 4 coils x (Re, Im)

    @pytest.mark.parametrize("reps", [("01",), ("01", "02")])
    def test_leave_one_out_does_not_gate_r2r(self, tmp_path, reps) -> None:
        """``nex_target_exclude_input`` is one knob shared with the VAL split, which averages."""
        ds = _build_r2r_ds(tmp_path, reps=reps, nex_target_exclude_input=True)
        assert len(ds) == 1
        subject = ds[0]
        assert REPETITION_STACK_KEY in subject and "target" not in subject

    def test_average_reps_refuses_r2r(self) -> None:
        """R2R sets BOTH halves, so it is not expressible as an averaging mode."""
        reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64)]
        with pytest.raises(ValueError, match="is not an average"):
            _average_reps(reps, "r2r")

    def test_cross_contrast_route_refuses_r2r(self, tmp_path) -> None:
        """R2R recorrupts ONE contrast against itself; cross-contrast pairs two."""
        files = []
        for name in ("2022_T101.h5", "2022_T201.h5"):
            p = tmp_path / name
            _write_noisy_kspace_h5(p, (2, 4, 32, 24))
            files.append(p)
        with pytest.raises(ValueError, match="cross-contrast route"):
            M4RawRepetitionDataset(
                h5_files=files,
                single_contrast=False,
                coil_processing_mode="none",
                target_mode="r2r",
                n2n_pairing="ordered",
            )


# ── the header convention this cohort relies on, executed rather than asserted ──
# The r2r support mask is derived from the array because M4Raw's `encodingLimits`
# do not follow the ISMRMRD convention. That claim is load-bearing (it decides
# where noise may be injected), so it is measured against the real corpus rather
# than left as a comment. Skips where the corpus is absent -- a visible skip.

_M4RAW_CORPUS = pathlib.Path(
    os.environ.get("M4RAW_DIR", pathlib.Path(__file__).parents[4] / "tests_experiments")
)


def _encoding_limit(xml: str, tag: str) -> tuple[int, int, int]:
    """``(minimum, maximum, center)`` for one ``encodingLimits`` axis."""
    block = re.search(rf"<ns0:{tag}>(.*?)</ns0:{tag}>", xml, re.S)
    assert block is not None, f"no <{tag}> in ismrmrd_header"
    body = block.group(1)

    def field(name: str) -> int:
        m = re.search(rf"<ns0:{name}>(-?\d+)</ns0:{name}>", body)
        assert m is not None, f"no <{name}> in <{tag}>"
        return int(m.group(1))

    return field("minimum"), field("maximum"), field("center")


@pytest.mark.skipif(
    not sorted(_M4RAW_CORPUS.glob("*.h5")),
    reason=f"no real M4Raw .h5 files at {_M4RAW_CORPUS} (set M4RAW_DIR to point at them)",
)
def test_m4raw_encoding_limits_report_counts_not_inclusive_maxima() -> None:
    """``maximum`` equals the COUNT, so a spec-conforming ``max + 1`` over-reads.

    ISMRMRD defines ``encodingLimits/*/maximum`` as an INCLUSIVE index, so an
    18-slice volume should report 17. M4Raw reports 18. Measured over the whole
    local corpus, on both axes this cohort touches:

    * ``slice/maximum``               == number of slices in ``kspace``
    * ``kspace_encoding_step_1/max``  == number of sampled phase-encode columns

    This is why ``_pe_support`` derives its support mask from the array. If a
    future M4Raw release fixes the writer, this test goes red and the support
    derivation can be revisited -- which is the point of pinning it.
    """
    files = sorted(_M4RAW_CORPUS.glob("*.h5"))
    checked = 0
    for path in files:
        with h5fx.File(str(path), "r") as f:
            if "ismrmrd_header" not in f or "kspace" not in f:
                continue
            raw = f["ismrmrd_header"][()]
            xml = raw.decode() if isinstance(raw, bytes) else str(raw)
            kspace = f["kspace"][()]

        n_slices = kspace.shape[0]
        # A column the scanner never sampled is EXACTLY zero across slice+coil+row.
        n_sampled_cols = int((np.abs(kspace).sum(axis=(0, 1, 2)) > 0).sum())

        _, slice_max, _ = _encoding_limit(xml, "slice")
        _, pe_max, _ = _encoding_limit(xml, "kspace_encoding_step_1")

        assert slice_max == n_slices, (
            f"{path.name}: slice/maximum={slice_max} but the array has {n_slices} "
            f"slices. The count convention no longer holds -- re-check whether "
            f"_pe_support should still ignore the header."
        )
        assert pe_max == n_sampled_cols, (
            f"{path.name}: kspace_encoding_step_1/maximum={pe_max} but "
            f"{n_sampled_cols} columns carry signal."
        )
        checked += 1

    assert checked > 0, (
        f"{len(files)} .h5 files under {_M4RAW_CORPUS} but none carried both "
        "'ismrmrd_header' and 'kspace' -- the assertion never ran."
    )


class TestSelfCalibratedR2RCovariance:
    r"""Where the R2R draw's ``Sigma_n`` comes from, and why it can matter.

    R2R's decorrelation ``Cov(y + a*z, y - z/a) = Sigma_n - Sigma_z`` is exactly
    zero only where the drawn covariance matches the scan's own. ``m4raw_noise``
    ships one measured on 7 subjects from a single study series and says so:
    "Receiver gain may differ elsewhere in the corpus." Every ``committed`` arm
    inherits that scope, and a gain mismatch does not raise anywhere -- it just
    leaves a residual correlation the network then learns.

    ``self_calibrated`` fits one per scan from the scan's own coil null space,
    where a physical image is rank one and the residual is pure noise. It needs
    no second repetition, which is what lets a single-excitation arm use it.
    """

    def test_an_unknown_source_raises(self) -> None:
        """Pitfall #9: never degrade to the committed matrix."""
        from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset

        with pytest.raises(ValueError, match="Unknown r2r_covariance_source"):
            M4RawRepetitionDataset.__init__(
                M4RawRepetitionDataset.__new__(M4RawRepetitionDataset),
                [],
                target_mode="r2r",
                n2n_pairing="ordered",
                r2r_covariance_source="measured_somewhere_else",
            )

class TestTheKnobIsWiredEndToEnd:
    """Declared, read, passed to the dataset, and stamped (non-negotiable 8)."""

    def test_the_schema_defaults_to_committed(self) -> None:
        """Every existing r2r arm keeps byte-identical behaviour."""
        from spectramr.config.schemas.data import DataConfigSchema

        assert DataConfigSchema.model_fields["r2r_covariance_source"].default == "committed"

    def test_the_schema_refuses_it_outside_r2r(self) -> None:
        """An unread declaration states a calibration choice nothing acts on."""
        from spectramr.config.schemas.data import DataConfigSchema

        with pytest.raises(ValueError, match="r2r_covariance_source is read only"):
            DataConfigSchema(target_mode="rep_pair", r2r_covariance_source="self_calibrated")

    def test_the_instantiator_passes_it_to_the_dataset(self) -> None:
        """Otherwise the arm draws from the committed matrix while its YAML lies."""
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.data.plane_spec.coil_plan import plan_without_chain
        from spectramr.data.plane_spec.m4raw_dataset_options import m4raw_split

        data = DataConfigSchema(
            dataset_type="m4raw",
            pairing={"single_contrast": True},
            n2n_pairing="ordered",
            target_mode="r2r",
            coils={"processing_mode": "none"},
            val_target_mode="phase_aligned_mean",
            r2r_covariance_source="self_calibrated",
        )
        roots = dict.fromkeys(("coil_maps_root", "nex_shift_root", "noise_covariance_root"))
        for validation in (False, True):
            kw = m4raw_split(
                data,
                validation=validation,
                run_seed=None,
                coil_plan=plan_without_chain(data),
                roots=roots,
            )
            assert kw["r2r_covariance_source"] == "self_calibrated", (
                f"the knob must reach the {'val' if validation else 'train'} dataset"
            )

    def test_it_is_stamped_into_provenance(self) -> None:
        from spectramr.infrastructure.training.snapshot_provenance import _CONSTRUCTION_FIELDS

        assert "r2r_covariance_source" in _CONSTRUCTION_FIELDS

    def test_paired_arms_can_see_it(self) -> None:
        """Otherwise an A-vs-E ablation reports no difference at all."""
        from spectramr.infrastructure.validation.paired_arms_diff_paths import DEFAULT_DIFF_PATHS

        assert "data.r2r_covariance_source" in DEFAULT_DIFF_PATHS


# ── precomputed coil maps (data.coil_maps_root, #2339) ───────────────────────


def _write_coil_scan(path, *, seed: int, phase: float, slices: int = 2, size: int = 32) -> None:
    """Smooth 4-coil anatomy at its own global phase, 6 PE columns zero-filled."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size), indexing="ij")
    centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
    sens = np.stack([np.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres])
    anatomy = ((xx**2 + yy**2) < 0.5) * 20.0
    shape = (slices, 4, size, size)
    image = sens[None] * anatomy * np.exp(1j * phase)
    image = image + rng.normal(size=shape) + 1j * rng.normal(size=shape)
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1))), axes=(-2, -1))
    k = (k / size).astype(np.complex64)
    k[..., -6:] = 0
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=k)


def _coil_scan_files(tmp_path, n_reps: int = 3) -> list[pathlib.Path]:
    files = []
    for i, phase in enumerate((0.0, 1.9, -2.4)[:n_reps], start=1):
        path = tmp_path / f"2022061001_T1{i:02d}.h5"
        _write_coil_scan(path, seed=i, phase=phase)
        files.append(path)
    return files


def _precompute(tmp_path, files, **calibration_override) -> tuple[pathlib.Path, torch.Tensor]:
    """What scripts/precompute_m4raw_coil_maps.py writes for this group."""
    from spectramr.data.m4raw.coil_maps import (
        estimate_group_maps,
        load_group_kspace,
        save_coil_maps,
    )
    from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION

    root = tmp_path / "maps"
    maps, meta = estimate_group_maps(
        load_group_kspace(files), {**DEFAULT_CALIBRATION, **calibration_override}
    )
    save_coil_maps(root / "2022061001_T1.pt", maps, meta)
    return root, maps


def _maps_ds(files, **kw) -> M4RawRepetitionDataset:
    kw.setdefault("target_mode", "nullspace_r2r")
    kw.setdefault("coil_processing_mode", "none")
    if kw["target_mode"] in ("r2r", "nullspace_r2r"):
        kw.setdefault("n2n_pairing", "ordered")
    return M4RawRepetitionDataset(
        h5_files=files, single_contrast=True, use_repetitions=True, **kw
    )


class TestPrecomputedCoilMaps:
    """``coil_maps_root``: read once, published on both splits, never recomputed silently."""

    def test_the_served_maps_are_the_files_and_run_no_espirit(self, tmp_path, monkeypatch) -> None:
        import spectramr.infrastructure.physics.scan_coil_calibration as calibration

        files = _coil_scan_files(tmp_path)
        root, maps = _precompute(tmp_path, files)
        monkeypatch.setattr(
            calibration, "estimate_csm_espirit", lambda *a, **k: pytest.fail("ESPIRiT ran")
        )
        subject = _maps_ds(files, coil_maps_root=root)[0]
        assert subject["coil_maps_source"] == f"file:{root / '2022061001_T1.pt'}"
        torch.testing.assert_close(subject["sensitivity_complex"].data, maps.permute(1, 2, 3, 0))
        torch.testing.assert_close(
            subject["sensitivity"].data, maps.permute(1, 2, 3, 0).abs()
        )

    def test_the_validation_split_publishes_them_too(self, tmp_path) -> None:
        files = _coil_scan_files(tmp_path)
        root, maps = _precompute(tmp_path, files)
        subject = _maps_ds(
            files,
            coil_maps_root=root,
            target_mode="phase_aligned_mean",
            nex_target_exclude_input=True,
            emit_alternate_input=True,
        )[0]
        torch.testing.assert_close(subject["sensitivity_complex"].data, maps.permute(1, 2, 3, 0))
        assert subject["coil_maps_calibration"] == "acs_size=24;kernel_size=6;eigen_threshold=0.95"

    def test_without_a_root_nothing_changes(self, tmp_path) -> None:
        subject = _maps_ds(
            _coil_scan_files(tmp_path), target_mode="phase_aligned_mean", nex_target_exclude_input=True
        )[0]
        assert "sensitivity_complex" not in subject and "coil_maps_source" not in subject

    def test_an_absent_map_file_fails_the_construction_not_the_first_sample(self, tmp_path) -> None:
        """Planted: a declared root without its maps must stop the arm before any sample."""
        files = _coil_scan_files(tmp_path)
        with pytest.raises(FileNotFoundError, match=r"1 coil-map file\(s\) missing") as exc:
            _maps_ds(files, coil_maps_root=tmp_path / "empty")
        assert "2022061001_T1.pt" in str(exc.value)

    def test_a_complete_root_constructs(self, tmp_path) -> None:
        files = _coil_scan_files(tmp_path)
        root, _ = _precompute(tmp_path, files)
        assert len(_maps_ds(files, coil_maps_root=root)) > 0

    def test_the_slice_route_reads_its_own_slice(self, tmp_path) -> None:
        files = _coil_scan_files(tmp_path)
        root, maps = _precompute(tmp_path, files)
        ds = _maps_ds(files, coil_maps_root=root, slice_level_records=True)
        subject = ds[1]
        torch.testing.assert_close(
            subject["sensitivity_complex"].data, maps[1:2].permute(1, 2, 3, 0)
        )

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"coil_processing_mode": "rss", "target_mode": "phase_aligned_mean"}, "PHYSICAL"),
            ({"coil_maps_missing": "recompute"}, "coil_maps_missing"),
            ({"coil_maps_recipe": "all_reps_median"}, "unknown coil-map recipe"),
            ({"coil_maps_acs_size": 0}, "coil_maps_acs_size"),
        ],
        ids=["combined_coils", "unknown_policy", "unknown_recipe", "zero_acs"],
    )
    def test_unusable_declarations_raise_at_construction(self, tmp_path, kwargs, message) -> None:
        with pytest.raises(ValueError, match=message):
            _maps_ds(_coil_scan_files(tmp_path, 2), coil_maps_root=tmp_path, **kwargs)

    def test_the_cross_contrast_route_refuses_it(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="single-contrast"):
            M4RawRepetitionDataset(
                h5_files=_coil_scan_files(tmp_path, 2),
                single_contrast=False,
                coil_processing_mode="none",
                coil_maps_root=tmp_path,
            )

class TestNoiseFitSupportPolicy:
    """``noise_fit_support_policy`` reaches the per-scan fit and is validated."""

    def test_an_unknown_policy_raises(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="noise_fit_support_policy"):
            _maps_ds(_coil_scan_files(tmp_path, 1), noise_fit_support_policy="whole")

class TestTheValidationSplitPublishesTheScansSigma:
    """A self-calibrated arm's averaging split carries the scan's own Sigma_n."""

    def test_absent_where_nothing_reads_it(self, tmp_path) -> None:
        subject = _maps_ds(
            _coil_scan_files(tmp_path), target_mode="phase_aligned_mean", nex_target_exclude_input=True
        )[0]
        assert "noise_covariance" not in subject

def _write_phased_reps(tmp_path, stem, phases, *, seed, shape=(1, 2, 16, 16)):
    """One repetition file per phase: the same noisy scan at its own receiver phase."""
    rng = np.random.default_rng(seed)
    base = np.zeros(shape, dtype=np.complex64)
    base[..., 4:12, 4:12] = 1.0
    files, reps = [], []
    for i, phase in enumerate(phases, start=1):
        noisy = base + 0.05 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        k = (noisy * np.exp(1j * phase)).astype(np.complex64)
        path = tmp_path / f"{stem}{i:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k)
        files.append(path)
        reps.append(torch.from_numpy(k))
    return files, reps


def _cross_contrast_halves(subject) -> tuple[torch.Tensor, torch.Tensor]:
    """``(source, target)`` complex k-space of a cross-contrast subject's target tensor."""
    full = _stacked_to_complex(subject["target"].data)
    half = full.shape[1] // 2
    return full[:, :half], full[:, half:]


class TestCrossContrastTargetHonoursTargetMode:
    """#2450: the cross-contrast route averaged with a plain complex mean whatever
    ``target_mode`` declared, so every ``phase_aligned_mean`` arm on it trained on
    the signal-cancelling ``complex_mean`` target."""

    def _dataset(self, tmp_path, **kwargs):
        t1, t1_reps = _write_phased_reps(tmp_path, "p1_T1", (0.3, 2.2, -1.5), seed=1)
        t2, t2_reps = _write_phased_reps(tmp_path, "p1_T2", (-0.4, 1.9, 2.8), seed=2)
        ds = M4RawRepetitionDataset(
            h5_files=t1 + t2,
            single_contrast=False,
            coil_processing_mode="none",
            use_repetitions=True,
            **kwargs,
        )
        return ds, t1_reps, t2_reps

    def test_phase_aligned_mean_reaches_both_sides(self, tmp_path) -> None:
        ds, t1_reps, t2_reps = self._dataset(tmp_path, target_mode="phase_aligned_mean")
        source, target = _cross_contrast_halves(ds[0])
        expected_t1 = _average_reps(t1_reps, "phase_aligned_mean")
        expected_t2 = _average_reps(t2_reps, "phase_aligned_mean")
        torch.testing.assert_close(source, expected_t1)
        torch.testing.assert_close(target, expected_t2)
        # Planted violation: the plain mean the route used to serve is a different,
        # weaker target -- the drifting phases cancel most of the signal.
        plain = _average_reps(t2_reps, "complex_mean")
        assert plain.abs().sum() < 0.6 * target.abs().sum()

    def test_leave_one_out_drops_the_input_repetition(self, tmp_path) -> None:
        ds, _, t2_reps = self._dataset(
            tmp_path, target_mode="phase_aligned_mean", nex_target_exclude_input=True
        )
        subject = ds[0]
        _, target = _cross_contrast_halves(subject)
        torch.testing.assert_close(
            target, _average_reps(t2_reps, "phase_aligned_mean", exclude_index=0)
        )
        # The input's target half is repetition 0, the one left out.
        inp = _stacked_to_complex(subject["input"].data)
        torch.testing.assert_close(inp[:, inp.shape[1] // 2 :], t2_reps[0])

    def test_undersized_leave_one_out_group_is_refused_on_either_side(self, tmp_path) -> None:
        t1, _ = _write_phased_reps(tmp_path, "p1_T1", (0.3, 2.2, -1.5), seed=1)
        flair, _ = _write_phased_reps(tmp_path, "p1_FLAIR", (0.1, 1.0), seed=3)
        with pytest.raises(ValueError, match="FLAIR: 1 group"):
            M4RawRepetitionDataset(
                h5_files=t1 + flair,
                single_contrast=False,
                coil_processing_mode="none",
                use_repetitions=True,
                target_mode="phase_aligned_mean",
                nex_target_exclude_input=True,
            )


class TestSeparateSourceLayout:
    """``source_layout: separate`` keeps the source contrast out of the target tensors (#2452)."""

    def test_source_is_served_beside_a_target_only_stack(self, tmp_path) -> None:
        files = _federated_files(tmp_path)
        kw = {"single_contrast": False, "coil_processing_mode": "none"}
        stacked = M4RawRepetitionDataset(files, **kw)[0]
        separate = M4RawRepetitionDataset(files, source_layout="separate", **kw)[0]

        half = int(stacked["federated_target_channel_start"])
        for key in ("input", "target", "kspace"):
            assert torch.equal(separate[key].data, stacked[key].data[half:]), key
        # The source is the acquired repetition, i.e. the stacked INPUT's leading half.
        assert torch.equal(separate["kspace_source"].data, stacked["input"].data[:half])
        assert "federated_target_channel_start" not in separate
        assert "kspace_source" not in stacked

    def test_target_only_is_the_separate_layout_without_the_source(self, tmp_path) -> None:
        files = _federated_files(tmp_path)
        kw = {"single_contrast": False, "coil_processing_mode": "none"}
        separate = M4RawRepetitionDataset(files, source_layout="separate", **kw)[0]
        control = M4RawRepetitionDataset(files, source_layout="target_only", **kw)[0]
        for key in ("input", "target", "kspace"):
            assert torch.equal(control[key].data, separate[key].data), key
        assert "kspace_source" not in control
        assert "federated_target_channel_start" not in control

    def test_unknown_layout_raises(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="source_layout"):
            M4RawRepetitionDataset(
                _federated_files(tmp_path),
                single_contrast=False,
                coil_processing_mode="none",
                source_layout="interleaved",
            )

    def test_single_contrast_refuses_a_source_layout(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="no source"):
            M4RawRepetitionDataset(
                _federated_files(tmp_path),
                single_contrast=True,
                coil_processing_mode="none",
                source_layout="separate",
            )


class TestStackedCombinePerContrast:
    """``stacked_combine: per_contrast``: the transform combines each contrast to one channel."""

    def test_target_contrast_starts_at_channel_one(self, tmp_path) -> None:
        kw = {"single_contrast": False, "coil_processing_mode": "none"}
        files = _federated_files(tmp_path)
        joint = M4RawRepetitionDataset(files, **kw)[0]
        grouped = M4RawRepetitionDataset(files, stacked_combine="per_contrast", **kw)[0]
        assert int(grouped["federated_target_channel_start"]) == 1
        assert int(joint["federated_target_channel_start"]) == joint["target"].data.shape[0] // 2
        # The dataset serves the same coils; only the combine downstream differs.
        assert torch.equal(grouped["target"].data, joint["target"].data)


    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"stacked_combine": "mean"}, "Unknown stacked_combine"),
            ({"stacked_combine": "per_contrast", "source_layout": "separate"}, "per_contrast"),
            ({"stacked_combine": "per_contrast", "single_contrast": True}, "per_contrast"),
        ],
    )
    def test_off_route_or_unknown_raises(self, tmp_path, kwargs, match) -> None:
        kwargs = {"single_contrast": False, **kwargs}
        with pytest.raises(ValueError, match=match):
            M4RawRepetitionDataset(
                _federated_files(tmp_path), coil_processing_mode="none", **kwargs
            )


class TestFederatedContrastChoice:
    """The cross-contrast source and targets are declared, not fixed to T1 -> all."""

    @staticmethod
    def _three_contrasts(tmp_path):
        files = []
        for seed, contrast in enumerate(("T1", "T2", "FLAIR")):
            for rep in (1, 2):
                p = tmp_path / f"p1_{contrast}{rep:02d}.h5"
                _write_varied_kspace_h5(p, slices=2, seed=10 * seed + rep)
                files.append(p)
        return files

    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"source_contrast": "PD"}, "Unknown contrast"),
            ({"target_contrasts": ["T1"]}, "exclude the source"),
            ({"target_contrasts": []}, "non-empty"),
        ],
    )
    def test_illegal_pairings_raise(self, tmp_path, kw, match) -> None:
        with pytest.raises(ValueError, match=match):
            M4RawRepetitionDataset(
                self._three_contrasts(tmp_path),
                single_contrast=False,
                coil_processing_mode="none",
                **kw,
            )

    def test_single_contrast_refuses_a_pairing(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="pairs nothing"):
            M4RawRepetitionDataset(
                self._three_contrasts(tmp_path),
                single_contrast=True,
                coil_processing_mode="none",
                source_contrast="T2",
            )

class TestMeasuredKspaceIsTheInput:
    """#2761: the batch context resolves ``measured_kspace`` before ``kspace``.

    ``kspace`` is the reference on this route, so without an explicit
    ``measured_kspace`` the model was handed the target as its measurement ``y``.
    """

    @staticmethod
    def _repetition_files(tmp_path) -> list[pathlib.Path]:
        rng = np.random.default_rng(7)
        files = []
        for rep in ("01", "02"):
            shape = (2, 4, 16, 12)
            k = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
            path = tmp_path / f"2022000001_T1{rep}.h5"
            # Same seed, same bytes: a second subject must not truncate a file the reader holds open.
            if not path.exists():
                with h5fx.File(str(path), "w") as f:
                    f.create_dataset("kspace", data=k)
            files.append(path)
        return files

    def _subject(self, tmp_path, transform=None):
        ds = M4RawRepetitionDataset(
            h5_files=self._repetition_files(tmp_path),
            single_contrast=True,
            coil_processing_mode="none",
            use_repetitions=True,
            target_mode="phase_aligned_mean",
            transform=transform,
        )
        return ds[0]

    @staticmethod
    def _resolved_measurement(subject) -> torch.Tensor:
        """What the strategy's batch context reads, through the real key order."""
        from spectramr.infrastructure.training.strategies.mixins.reconstruction import (
            AUX_KEY_MAPPING,
        )
        from spectramr.infrastructure.training.strategies.mixins.utils import pick_present

        keys = AUX_KEY_MAPPING["measured_kspace"]
        return pick_present(*(subject[k].data if k in subject else None for k in keys))

    def test_the_resolved_measurement_is_the_input_not_the_target(self, tmp_path) -> None:
        """PLANTED: on the old route this resolved to ``kspace``, the target."""
        subject = self._subject(tmp_path)
        assert not torch.equal(subject["input"].data, subject["target"].data)
        measured = self._resolved_measurement(subject)
        torch.testing.assert_close(measured, subject["input"].data)
        assert not torch.equal(measured, subject["target"].data)

    def test_kspace_stays_the_reference(self, tmp_path) -> None:
        """The coil-map estimator, renderers and the target-first scale read it."""
        subject = self._subject(tmp_path)
        torch.testing.assert_close(subject["kspace"].data, subject["target"].data)



    def test_the_cross_contrast_route_publishes_its_input_too(self, tmp_path) -> None:
        """PLANTED: that route also serves the target under ``kspace``."""
        rng = np.random.default_rng(3)
        files = []
        for name in ("2022_T101.h5", "2022_T102.h5", "2022_T201.h5", "2022_T202.h5"):
            k = rng.standard_normal((2, 4, 16, 12)) + 1j * rng.standard_normal((2, 4, 16, 12))
            path = tmp_path / name
            with h5fx.File(str(path), "w") as f:
                f.create_dataset("kspace", data=k.astype(np.complex64))
            files.append(path)
        ds = M4RawRepetitionDataset(
            h5_files=files, single_contrast=False, coil_processing_mode="none"
        )
        subject = ds[0]
        assert not torch.equal(subject["input"].data, subject["target"].data)
        torch.testing.assert_close(self._resolved_measurement(subject), subject["input"].data)


class TestNoiseToNoiseRepetitionStack:
    """``n2n_pairing``: the training split serves a repetition stack and no target."""

    @staticmethod
    def _ds(tmp_path, **kw):
        from tests.unit.data.datasets.test_m4raw_split_modes import _dataset

        return _dataset(tmp_path, **kw)

    def test_real_repetitions_are_stacked_in_the_inputs_phase_frame(self, tmp_path) -> None:
        from tests.unit.data.datasets.test_m4raw_split_modes import _complex

        subject = self._ds(
            tmp_path,
            reps=("01", "02", "03"),
            target_mode="rep_pair",
            nex_target_exclude_input=True,
            n2n_pairing="random_pair",
        )[0]
        stack = subject["kspace_reps"].data
        channels = subject["input"].data.shape[0]
        assert stack.shape[0] == 3 * channels
        assert torch.equal(stack[:channels], subject["input"].data)
        anchor = _complex(stack[:channels])
        for s in (1, 2):
            other = _complex(stack[s * channels : (s + 1) * channels])
            # Phase-aligned to the anchor: the coil-plane inner product is real and positive.
            inner = (other * anchor.conj()).sum(dim=(-2, -1))
            assert torch.allclose(inner.imag, torch.zeros_like(inner.imag), atol=1e-2 * inner.abs().max())
            assert torch.all(inner.real > 0)
        assert "target" not in subject

    def test_unset_keeps_the_served_target(self, tmp_path) -> None:
        subject = self._ds(
            tmp_path, reps=("01", "02"), target_mode="rep_pair", nex_target_exclude_input=True
        )[0]
        assert "target" in subject and "kspace_reps" not in subject

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"target_mode": "r2r", "n2n_pairing": "random_pair"}, "reads the halves under"),
            ({"target_mode": "phase_aligned_mean", "n2n_pairing": "ordered"}, "draws from"),
        ],
    )
    def test_an_unusable_pairing_is_refused_by_the_schema_rule(self, kwargs, match) -> None:
        from types import SimpleNamespace

        data = SimpleNamespace(
            dataset_type="m4raw",
            use_repetitions=True,
            pairing=SimpleNamespace(single_contrast=True),
            nex_target_exclude_input=True,
            **kwargs,
        )
        with pytest.raises(ValueError, match=match):
            repetition_rules.n2n_pairing_matches_its_target(data)


def test_the_unwired_file_split_builder_is_gone() -> None:
    """It split by file (repetitions of one group on both sides) and fell back to validating on training."""
    from spectramr.data.plane.datasets import m4raw as m4raw_dataset

    assert not hasattr(m4raw_dataset, "build_m4raw_datasets")


def test_contrast_index_for_filename_returns_none_without_a_keyword() -> None:
    from spectramr.data.m4raw.constants import contrast_index_for_filename

    assert contrast_index_for_filename("m4raw_FLAIR_rep1.h5") == 2
    assert contrast_index_for_filename("volume_0001.h5") is None


def test_a_filename_without_a_contrast_keyword_raises_instead_of_reading_as_t1() -> None:
    from spectramr.data.m4raw.constants import _extract_contrast_idx

    assert _extract_contrast_idx("2022_T201.h5") == 1
    with pytest.raises(ValueError, match="No contrast keyword"):
        _extract_contrast_idx("volume_0001.h5")


# ── #2193: the LCAH acquisition vector reaches the batch from the file's header ──


def _write_header_h5(path, *, tr: float, te: float, ti: float, fa: float) -> None:
    xml = (
        '<?xml version="1.0"?><ns0:ismrmrdHeader xmlns:ns0="http://www.ismrm.org/ISMRMRD">'
        "<ns0:acquisitionSystemInformation><ns0:systemFieldStrength_T>0.3"
        "</ns0:systemFieldStrength_T></ns0:acquisitionSystemInformation>"
        f"<ns0:sequenceParameters><ns0:TR>{tr}</ns0:TR><ns0:TE>{te}</ns0:TE>"
        f"<ns0:TI>{ti}</ns0:TI><ns0:flipAngle_deg>{fa}</ns0:flipAngle_deg>"
        "</ns0:sequenceParameters></ns0:ismrmrdHeader>"
    )
    _write_structured_kspace_h5(path, header=xml.encode())




def test_a_traced_getitem_records_the_dataset_stages_before_the_transforms(tmp_path) -> None:
    """On a snapshot step the loaded repetitions and the built input/target are recorded."""
    from spectramr.core import snapshot_trace as st

    shape = (1, 2, 16, 16)
    files = []
    for i in range(1, 3):
        path = tmp_path / f"2022_T1{i:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=np.full(shape, i, dtype=np.complex64))
        files.append(path)
    ds = M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        use_repetitions=True,
        target_mode="complex_mean",
    )
    ds[0]  # untraced: records nothing and raises nothing
    trace = st.SnapshotTrace(phase="train", step=0, batched=False)
    with st.active(trace):
        ds[0]
    stages = {s.name: s for s in trace.stages}
    reps = stages["m4raw_repetitions"]
    assert {"rep0", "rep1"} <= set(reps.tensors) and reps.params["input_repetition"] == 0
    built = stages["m4raw_input_and_target"]
    assert set(built.tensors) == {"input", "target"}
    assert built.params["target_mode"] == "complex_mean"




class TestHeldoutRepetitions:
    """``emit_heldout_repetitions``: the reps the model never reads, in the input's frame."""

    @staticmethod
    def _ds(files, **kw) -> M4RawRepetitionDataset:
        kw.setdefault("target_mode", "rep_pair")
        kw.setdefault("nex_target_exclude_input", True)
        return _maps_ds(files, emit_heldout_repetitions=True, **kw)

    @staticmethod
    def _complex(t: torch.Tensor) -> torch.Tensor:
        """``(2C, H, W, S)`` interleaved -> ``(S, C, H, W)`` complex."""
        return torch.complex(t[0::2], t[1::2]).permute(3, 0, 1, 2)

    def test_three_repetitions_publish_rep_2_and_rep_1_aligned_to_the_input(self, tmp_path) -> None:
        ds = self._ds(_coil_scan_files(tmp_path))
        subject = ds[0]
        reps = _load_reps_or_skip(
            [pathlib.Path(p) for p in ds.index[0]["paths"]], "heldout reference", None
        )
        assert bool(subject["heldout_b_present"]) is True
        for key, j in (("heldout_a", 2), ("heldout_b", 1)):
            expected = phase_align(reps[j], reps[0])
            torch.testing.assert_close(
                self._complex(subject[key].data), expected, atol=1e-4, rtol=1e-4
            )
        # Under rep_pair heldout_b is the target itself; heldout_a is neither input nor target.
        torch.testing.assert_close(subject["heldout_b"].data, subject["target"].data)
        assert not torch.allclose(subject["heldout_a"].data, subject["target"].data)

    def test_two_repetitions_zero_fill_heldout_b_and_say_so(self, tmp_path) -> None:
        """FLAIR-like: heldout_b collates as zeros and the flag excludes the sample.

        Its heldout_a is rep 1, the rep_pair validation target the selector reads, which is
        why no judge kind -- the slope included -- may pool it.
        """
        subject = self._ds(_coil_scan_files(tmp_path, n_reps=2))[0]
        assert bool(subject["heldout_b_present"]) is False
        assert subject["heldout_b"].data.shape == subject["heldout_a"].data.shape
        assert not subject["heldout_b"].data.any()
        torch.testing.assert_close(subject["heldout_a"].data, subject["target"].data)

    def test_off_by_default(self, tmp_path) -> None:
        subject = _maps_ds(
            _coil_scan_files(tmp_path), target_mode="rep_pair", nex_target_exclude_input=True
        )[0]
        assert not {"heldout_a", "heldout_b", "heldout_b_present"} & set(subject)

    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"target_mode": "r2r"}, "splits the input repetition"),
            ({"coil_processing_mode": "rss"}, "RSS"),
        ],
    )
    def test_refused_where_the_reference_would_not_be_independent(
        self, tmp_path, kw, match
    ) -> None:
        with pytest.raises(ValueError, match=match):
            self._ds(_coil_scan_files(tmp_path), **kw)

    def test_refused_on_a_one_repetition_group(self, tmp_path) -> None:
        with pytest.raises(ValueError, match=">= 2 repetitions"):
            self._ds(
                _coil_scan_files(tmp_path, n_reps=1),
                target_mode="phase_aligned_mean",
                nex_target_exclude_input=False,
            )

    def test_the_rep_stack_is_unchanged_by_the_shared_frame_helper(self, tmp_path) -> None:
        """``_in_input_frame`` replaced the inline loop; same registration, same alignment."""
        reps = [torch.randn(2, 4, 8, 8, dtype=torch.complex64) for _ in range(3)]
        for j in (1, 2):
            torch.testing.assert_close(
                _in_input_frame(reps, 0, j, None),
                phase_align(reps[j], reps[0]),
            )


# --- P16: ordered repetition pairs, all_other_reps, and no substitution on val ---------


def _write_noise_group(root, stem: str, n: int, *, seed: int, hw=(16, 16), phases=None):
    """``n`` repetitions of one clean disc plus independent noise, each with its own phase."""
    rng = np.random.default_rng(seed)
    shape = (1, 2, *hw)
    clean = np.zeros(shape, dtype=np.complex64)
    clean[..., 4:12, 4:12] = 1.0
    files, reps = [], []
    for i in range(n):
        noise = 0.3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        phase = 0.0 if phases is None else phases[i]
        k = ((clean + noise) * np.exp(1j * phase)).astype(np.complex64)
        path = root / f"{stem}{i + 1:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k)
        files.append(path)
        reps.append(torch.from_numpy(k))
    return files, reps, torch.from_numpy(clean)


def _as_complex(image) -> torch.Tensor:
    t = image.data.permute(3, 0, 1, 2)
    return torch.complex(t[:, 0::2], t[:, 1::2])


def _served_pair(subject, reps) -> tuple[int, int]:
    """(input, target) repetition: input exactly, target up to its global phase."""
    inp, tgt = _as_complex(subject["input"]), _as_complex(subject["target"])
    (k,) = [i for i, r in enumerate(reps) if torch.equal(inp, r)]
    (j,) = [i for i, r in enumerate(reps) if torch.allclose(tgt.abs(), r.abs(), atol=1e-5)]
    return k, j


def _pair_ds(files, **kw):
    kw.setdefault("input_repetition", "random")
    kw.setdefault("pair_seed", 11)
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        target_mode="rep_pair",
        nex_target_exclude_input=True,
        **kw,
    )


@pytest.fixture
def three_groups(tmp_path):
    files, reps = [], []
    for g in range(3):
        f, r, _ = _write_noise_group(tmp_path, f"p{g}_T1", 3, seed=g)
        files += f
        reps.append(r)
    return files, reps


def test_rep_pair_random_needs_the_run_seed(three_groups) -> None:
    files, _ = three_groups
    with pytest.raises(ValueError, match="pair_seed"):
        _pair_ds(files, pair_seed=None)


def test_rep_pair_first_still_serves_repetition_one(tmp_path) -> None:
    """The 8 rep_pair + first arms keep their target bit for bit: rep 1 phase-aligned to rep 0."""
    files, reps, _ = _write_noise_group(tmp_path, "p_T2", 3, seed=3, phases=(0.1, 1.9, -2.0))
    ds = _pair_ds(files, input_repetition="first", pair_seed=None)
    subject = ds[0]
    expected = phase_align(reps[1], reps[0])
    torch.testing.assert_close(_as_complex(subject["target"]), expected, atol=1e-6, rtol=1e-5)
    assert TARGET_ALT_KEY not in subject


def test_all_other_reps_publishes_every_other_repetition(tmp_path) -> None:
    files, reps, _ = _write_noise_group(tmp_path, "p_T1", 3, seed=5, phases=(0.4, 2.0, -1.0))
    ds = _pair_ds(
        files,
        input_repetition="first",
        pair_seed=None,
        emit_target_alt=True,
        emit_heldout_repetitions=True,
    )
    s = ds[0]
    assert torch.equal(_as_complex(s["input"]), reps[0])
    assert torch.equal(s["target"].data, s["heldout_b"].data)
    assert torch.equal(s[TARGET_ALT_KEY].data, s["heldout_a"].data)
    assert bool(s[TARGET_ALT_PRESENT_KEY])


def test_all_other_reps_on_flair_has_no_second_target(tmp_path) -> None:
    files, reps, _ = _write_noise_group(tmp_path, "p_FLAIR", 2, seed=6)
    s = _pair_ds(files, input_repetition="first", pair_seed=None, emit_target_alt=True)[0]
    assert not bool(s[TARGET_ALT_PRESENT_KEY])
    assert not s[TARGET_ALT_KEY].data.any()
    assert _served_pair(s, reps) == (0, 1)


def test_emit_target_alt_outside_rep_pair_first_raises(tmp_path) -> None:
    files, _, _ = _write_noise_group(tmp_path, "p_T1", 3, seed=7)
    with pytest.raises(ValueError, match="emit_target_alt"):
        _pair_ds(files, emit_target_alt=True)


def _corrupt(path) -> None:
    path.write_bytes(b"not an h5 file")


def test_a_validation_split_raises_instead_of_substituting(tmp_path) -> None:
    a, _, _ = _write_noise_group(tmp_path, "a_T1", 3, seed=1)
    b, _, _ = _write_noise_group(tmp_path, "b_T1", 3, seed=2)
    for f in a:
        _corrupt(f)
    ds = _pair_ds(a + b, input_repetition="first", pair_seed=None)
    bad = next(i for i in range(len(ds)) if "a_T1" in ds._groups[i]["paths"][0])
    with pytest.raises(RuntimeError, match="does not substitute"):
        ds[bad]


def test_a_missing_repetition_zero_is_never_served_as_one(tmp_path) -> None:
    a, _, _ = _write_noise_group(tmp_path, "a_T1", 3, seed=1)
    b, _, _ = _write_noise_group(tmp_path, "b_T1", 3, seed=2)
    _corrupt(a[0])
    val = _pair_ds(a + b, input_repetition="first", pair_seed=None)
    bad = next(i for i in range(len(val)) if "a_T1" in val._groups[i]["paths"][0])
    with pytest.raises(RuntimeError, match="repetition 0 did not load"):
        val[bad]
    # The training split substitutes the next group rather than serving rep 1 as input.
    train = _pair_ds(
        a + b, input_repetition="first", pair_seed=None, substitute_unreadable_groups=True
    )
    assert "b_T1" in train[bad]["file_id"]


@pytest.mark.parametrize("lost", [1, 2])
def test_all_other_reps_refuses_a_group_that_lost_a_reference(tmp_path, lost) -> None:
    """Rep 1 lost would make target rep 2; rep 2 lost would score a T1 group like FLAIR."""
    files, _, _ = _write_noise_group(tmp_path, "p_T1", 3, seed=8)
    _corrupt(files[lost])
    ds = _pair_ds(files, input_repetition="first", pair_seed=None, emit_target_alt=True)
    with pytest.raises(RuntimeError, match="all_other_reps scores against every one"):
        ds[0]


@pytest.mark.differential
@pytest.mark.parametrize("layout", ["absent", "group"])
def test_load_kspace_without_a_kspace_dataset_names_the_keys(tmp_path, layout) -> None:
    p = tmp_path / f"{layout}.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("other", data=[1])
        if layout == "group":
            f.create_group("kspace")
    with pytest.raises(KeyError, match=r"(No .kspace. dataset|has no dataset .*kspace)") as err:
        m4raw_reads._load_kspace(p)
    assert "other" in str(err.value)

class TestRefuseUnbuilt:
    """A one-sided build refuses the split it does not serve without reading a header."""

    def test_raises_a_constructor_refusal(self) -> None:
        with pytest.raises(ValueError, match="phase_encode_axis must be"):
            M4RawRepetitionDataset.refuse_unbuilt(
                [pathlib.Path("/missing/2022061001_T101.h5")], phase_encode_axis=0
            )

# ── RSS phase reference: one coil per sample ──────────────────────────────────
# The RSS combine carries the phase of a reference coil. Choosing it separately
# for the input and the target let them land in different phase frames.


def _write_two_phase_coils(path, amps, *, slices=1, hw=(16, 16)) -> None:
    """Coil 0 at phase 0 and coil 1 at phase pi/2 over one block, scaled by ``amps``."""
    from spectramr.infrastructure.physics.fft_ops import fft2c

    h, w = hw
    img = torch.zeros(slices, 2, h, w, dtype=torch.complex64)
    img[..., h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    img[:, 0] *= amps[0]
    img[:, 1] *= amps[1] * 1j
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=fft2c(img).numpy())


def _served_image(subject, key):
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    data = subject[key].data  # (2, H, W, S) real/imag
    return ifft2c(torch.complex(data[0], data[1]).permute(2, 0, 1))


@pytest.mark.parametrize("target_mode", ["phase_aligned_mean", "rep_pair"])
def test_rss_input_and_target_share_one_phase_frame(tmp_path, target_mode) -> None:
    """Repetition 0 barely leads on coil 0, the others lead on coil 1, so a
    per-tensor argmax picks coil 0 for the input and coil 1 for the target."""
    files = []
    for rep, amps in enumerate([(1.01, 1.0), (1.0, 2.0), (1.0, 2.0)], start=1):
        p = tmp_path / f"p_T1{rep:02d}.h5"
        _write_two_phase_coils(p, amps)
        files.append(p)
    ds = M4RawRepetitionDataset(
        files,
        single_contrast=True,
        coil_processing_mode="rss",
        target_mode=target_mode,
        nex_target_exclude_input=target_mode == "rep_pair",
    )
    subject = ds[0]
    x, y = _served_image(subject, "input"), _served_image(subject, "target")
    inside = y.abs() > 0.5 * y.abs().max()
    phase_gap = torch.angle(x * y.conj())[inside].abs().max()
    assert phase_gap < 1e-3, f"input and target phase frames differ by {phase_gap:.3f} rad"


def test_a_target_only_repetition_cannot_move_the_input_or_its_reference(tmp_path) -> None:
    """Rep 1 (the input) leads on coil 0; the other reps lead on coil 1."""
    def serve(other_amps):
        files = []
        for rep, amps in enumerate([(2.0, 1.0), other_amps, other_amps], start=1):
            p = tmp_path / f"{other_amps[1]}" / f"p_T1{rep:02d}.h5"
            p.parent.mkdir(exist_ok=True)
            _write_two_phase_coils(p, amps)
            files.append(p)
        ds = M4RawRepetitionDataset(
            files,
            single_contrast=True,
            coil_processing_mode="rss",
            target_mode="rep_pair",
            nex_target_exclude_input=True,
        )
        return ds[0]

    a, b = serve((1.0, 3.0)), serve((1.0, 5.0))
    assert torch.equal(a["input"].data, b["input"].data)
    y = _served_image(a, "target")
    inside = y.abs() > 0.5 * y.abs().max()
    # Coil 0 (phase 0) is the reference: the combined phase is that of coil 0, not coil 1.
    assert torch.angle(y)[inside].abs().max() < 1e-3
