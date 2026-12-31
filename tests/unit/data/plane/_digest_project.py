"""Digest cases of the project stages (``spectramr.data.plane.project``): each op over six scopes
on a multicoil k-space subject (the output, the input after the call, or the error text), chains
of them, and the image-domain stages on a real image subject."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

import spectramr.data.plane as T
import spectramr.data.plane.project as P


def _cases() -> dict:
    return {
        "stamp": lambda: P.StampAcquiredExtent(),
        "refuse": lambda: P.RefuseSpatialAugmentationOfPaddedSlice(),
        "noop_sync": lambda: T.Compose([P._NoOpTransform(), P._SyncSubjectAttributes()]),
        "kspace_to_input": lambda: P._KSpaceToInputTransform(),
        "consistency": lambda: P.EnsureSpatialConsistency(np.diag([2.0, 1.0, 0.5, 1.0])),
        "subset_full": lambda: P.CoilSubset(keep=[0, 2]),
        "subset_subset": lambda: P.CoilSubset(keep=[3], reference="subset"),
        "dropout": lambda: P.CoilDropout(probability=0.7, min_coils=1),
        "whiten_scan": lambda: P.CoilWhitening(source="scan"),
        "subset_whiten": lambda: T.Compose(
            [P.CoilSubset(keep=[0, 3], reference="subset"), P.CoilWhitening(source="scan")]
        ),
        "svd": lambda: P.SVDCoilCompressionOnInput(num_virtual_coils=2),
        "combine_rss": lambda: P.CoilCombineTransform(),
        "combine_rss_image": lambda: P.CoilCombineTransform(method="rss_image", channel_groups=2),
        "combine_per_channel": lambda: P.CoilCombineTransform(method="rss_per_channel"),
        "combine_sense": lambda: P.CoilCombineTransform(method="sense"),
        "kspace_norm": lambda: P.KSpaceNormalizationTransform(),
        "kspace_norm_log_patch": lambda: P.KSpaceNormalizationTransform(
            log_scaling=True, center_fraction=0.25
        ),
        "kspace_norm_image": lambda: P.KSpaceNormalizationTransform(scale_domain="image"),
        "kspace_norm_acs": lambda: P.KSpaceNormalizationTransform(
            scale_domain="acs", center_fraction=0.2, phase_encode_axis=-1, scale_reference="input"
        ),
        "physics_mask": lambda: P.PhysicsInformedMasking(mask_direction="y"),
        "physics_mask_vd_x": lambda: P.PhysicsInformedMasking(
            mask_direction="x", sampling_pattern="variable_density_1d"
        ),
        "physics_mask_sle": lambda: P.PhysicsInformedMasking(
            acceleration=2, mask_direction="y", sampling_pattern="sle_kappa"
        ),
        "acquired": lambda: P.AcquiredMeasurement(-1),
        "truncation_kspace": lambda: P.KSpaceTruncation((6, 4), True),
        "sync": lambda: P.PhysicsSynchronization(source_key="input", kspace_key="kspace_sync"),
        "kept": lambda: P.KeptMeasurementCheck(),
        "scout": lambda: P.ScoutAcquisitionTransform((4, 4)),
        "scout_image": lambda: P.ScoutAcquisitionTransform(
            (4, 2), domain="image", keys=("input", "target")
        ),
        "chain": lambda: T.Compose([
            P.EnsureSpatialConsistency(), P.StampAcquiredExtent(),
            P.RefuseSpatialAugmentationOfPaddedSlice(), P.CoilDropout(probability=0.5),
            P._SyncSubjectAttributes(),
        ]),
        "traced_chain": lambda: P.TracedCompose([
            P.StampAcquiredExtent(), P.CoilSubset(keep=[0, 2]), P._SyncSubjectAttributes(),
        ]),
    }  # fmt: skip


def _norm(strategy, **kw):
    from spectramr.data.normalization.image_spec import ImageNormalizationSpec
    from spectramr.data.normalization.strategy import NormalizationConfig, NormalizationStrategy

    config = NormalizationConfig(strategy=NormalizationStrategy(strategy), **kw)
    return P.ImageNormalizationTransform(ImageNormalizationSpec(config=config, source="digest"))


def _image_cases() -> dict:
    return {
        "norm_percentile": lambda: _norm("percentile"),
        "norm_percentile_range": lambda: _norm("percentile", out_range=(-1.0, 1.0)),
        "norm_zscore": lambda: _norm("zscore"),
        "norm_minmax": lambda: _norm("minmax"),
        "undersample": lambda: P.RetrospectiveImageUndersampling(acceleration=4.0),
        "noise_gate": lambda: P.NoiseGateTransform(
            keys=("input", "target"), threshold_percentile=20.0
        ),
        "undersample_radial": lambda: P.RetrospectiveImageUndersampling(4.0, mask_type="radial"),
        "undersample_gaussian": lambda: P.RetrospectiveImageUndersampling(
            4.0, mask_type="gaussian"
        ),
        "truncation_image": lambda: P.KSpaceTruncation((12, 8), False),
        "phase_residual": lambda: P.PhaseResidualTransform(keys=("target", "input")),
        "slice_profile": lambda: P.SliceProfileTransform(),
        "homomorphic_decomposition": lambda: P.HomomorphicBiasFieldDecomposition(
            smoothness=1.5, kernel_size=5, image_key="input"
        ),
        "homomorphic_correction": lambda: P.HomomorphicBiasFieldCorrection(
            smoothness=1.5, kernel_size=5, foreground_fraction=0.2
        ),
        "slice_profile_slr_x": lambda: P.SliceProfileTransform(
            "shinnar_le_roux", 2.5, decimate=False, z_axis=1, keys=("input",)
        ),
        "undersample_norm": lambda: T.Compose(
            [P.RetrospectiveImageUndersampling(acceleration=3.0), _norm("percentile")]
        ),
    }


def _id_cases() -> dict:
    from spectramr.config.schemas.data import CoordinateEmissionConfigSchema as Coords

    rep = P.ComplementaryRepMasking
    return {
        "rep_lines": lambda: rep(2.0, 0.125, mode="complementary"),
        "rep_lines_independent": lambda: rep(3.0, 0.125, mode="independent", seed=4),
        "rep_spiral": lambda: rep(2.0, 0.1, mode="same", pattern="spiral"),
        "foreground": lambda: P.ForegroundMaskExtractor(),
        "slab_to_channel": lambda: P.SlabToChannel(include=("input",)),
        "middle_slice": lambda: P.SelectMiddleSlice(include=("input", "target")),
        "min_size": lambda: P._EnsureMinimumSpatialSize((20, 14)),
        "coords": lambda: P.CoordinateGridTransform(Coords(enabled=True)),
        "phase_shift": lambda: P.PhaseShiftTransform(max_shift=1),
        "temporal_flip": lambda: P.TemporalFlipTransform(),
        "frame_dropout": lambda: P.FrameDropoutTransform(dropout_rate=0.5, only_input=False),
        "brightness": lambda: P.RandomBrightness((0.5, 1.5)),
        "contrast": lambda: P.RandomContrast((0.8, 1.2)),
        "rician": lambda: P.RandomRicianNoise(0.05),
        "marker": lambda: P.SyntheticMarkerTransform(num_markers=2, run_seed=1),
    }


def _id_entries(seed: int) -> dict:
    return _image_entries(seed) | {"file_id": f"scan_{seed}"}


def _image_entries(seed: int) -> dict:
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.rand(2, 16, 12, 2, generator=g)
    return {"input": ("scalar", x), "target": ("scalar", x * 2), "kspace": ("scalar", x[:1])}


def _square_entries(seed: int) -> dict:
    """Square images: float32, complex64 and a label map (``SmartGeometricStandardization``)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 12, 12, 2, generator=g)
    return {
        "input": ("scalar", x),
        "target": ("scalar", torch.complex(x, x.flip(1))),
        "mri": ("label", (x[:1] > 0.3).float()),
    }


def _volume_entries(seed: int) -> dict:
    """A small volume with a ``file_id`` (motion blur, resolution, B0 distortion)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 8, 7, 6, generator=g)
    return {"input": ("scalar", x), "target": ("scalar", x * 2), "file_id": f"scan_{seed}"}


def _ref_entries(seed: int) -> dict:
    """Images of three shapes on one affine, each over at least half of the reference: the reference,
    a scalar and a label resampled to it."""
    import torch

    g = torch.Generator().manual_seed(seed)
    return {
        "input": ("scalar", torch.rand(1, 10, 8, 3, generator=g)),
        "scalar": ("scalar", torch.rand(2, 7, 9, 3, generator=g)),
        "label": ("label", (torch.rand(1, 13, 5, 4, generator=g) > 0.5).float()),
    }


def _espirit_entries(seed: int) -> dict:
    """Four smooth coils over one smooth object plus weak noise, 48x48: a calibration matrix
    with a distinct signal space, unlike white noise, whose eigenvectors are arbitrary."""
    import torch

    from spectramr.infrastructure.physics.fft_ops import fft2c

    g = torch.Generator().manual_seed(seed)
    axis = torch.linspace(-1, 1, 48, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    image = torch.exp(-3 * (x**2 + y**2)) * (1 + 0.3 * torch.cos((3 + seed) * x))
    coils = torch.stack(
        [
            torch.exp(-((x - a) ** 2 + (y - b) ** 2)) * torch.exp(1j * (a * x + b * y))
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ]
    )
    k = fft2c(image * coils).to(torch.complex64)
    k = (k + 1e-3 * torch.randn(k.shape, generator=g, dtype=torch.complex64))[..., None]
    return {"kspace": ("scalar", k.contiguous()), "file_id": f"scan_{seed}"}


def _fixed_key(t):
    t.instance_key = "digest"
    return t


def project() -> dict[str, str]:
    from tests.unit.data.plane._digest import digest
    from tests.unit.data.plane.project._parity import build, kspace_entries

    out = {}
    cases: list[tuple[str, Callable, Callable]] = [
        (n, m, kspace_entries) for n, m in _cases().items()
    ]
    cases += [(n, m, _image_entries) for n, m in _image_cases().items()]
    cases += [(n, m, _id_entries) for n, m in _id_cases().items()]
    espirit = P.ESPIRiTSensitivityTransform
    cases += [("espirit", lambda: espirit(acs_size=24), _espirit_entries)]
    cases += [("complex_to_real", P.ComplexToRealTransform, kspace_entries)]
    cases += [
        ("complex_to_block", lambda: P.ComplexToRealTransform(interleave=False), kspace_entries)
    ]
    cases += [("resample_to_reference", P._ResampleToReferenceTransform, _ref_entries)]
    smart = P.SmartGeometricStandardization
    cases += [("smart_geometric_crop_pad", lambda: smart((10, 14)), _image_entries)]
    cases += [("smart_geometric_resize", lambda: smart((20, 9)), _square_entries)]
    cases += [("smart_geometric_resize_large", lambda: smart((90, 70)), _square_entries)]
    # A fixed instance key: the construction-order key would make this pin depend on test order.
    cases += [("motion_blur", lambda: _fixed_key(P.RandomMotionBlur(0.8, 3)), _volume_entries)]
    res = P.ResolutionDegradation
    cases += [("resolution", lambda: res((0.5, 0.75), (3.0,), run_seed=0), _volume_entries)]
    cases += [("b0", lambda: P.RandomB0Distortion(0.02, p=1.0), _volume_entries)]
    for name, make, entries in cases:
        outs = []
        for k in range(6):
            s = build(T, entries(seed=k))
            try:
                with T.draw_scope(f"p{k}", pass_index=k % 2, seed=13):
                    outs += [make()(s), s]
            except Exception as e:  # the error is part of the contract
                outs.append(f"{type(e).__name__}: {e}")
        out[f"project[{name}]"] = digest(outs)
    return out
