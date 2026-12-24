"""``rss_image`` with loader-side Cartesian masking: the mask comes first, then the coil combine."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data.groups import DataGroupsConfigSchema
from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema
import spectramr.data.plane as tio
from spectramr.data.chain import physics_stage
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement
from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform
from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking
from spectramr.infrastructure.physics.fft_ops import ifft2c


COILS, H, W = 4, 32, 48


def _config(**kw) -> TransformChainConfig:
    base = {
        "patch_size": (H, W, 1),
        "coil_processing_mode": "rss_image",
        "trajectory_type": "cartesian",
        "acceleration": 4,
        "center_fraction": 0.08,
        "mask_direction": "y",
    }
    base.update(kw)
    return TransformChainConfig(**base)


def _index(chain: tio.Compose, cls: type) -> int | None:
    names = [type(t) for t in chain.transforms]
    return names.index(cls) if cls in names else None


@pytest.mark.parametrize("build", ["train", "val"])
def test_the_mask_runs_before_the_coil_combine(build) -> None:
    chain = build_transform_chain(_config(), build)
    mask, combine = _index(chain, PhysicsInformedMasking), _index(chain, CoilCombineTransform)
    assert mask is not None and combine is not None
    assert mask < combine


@pytest.mark.parametrize("build", ["train", "val"])
def test_an_unmasked_rss_image_arm_keeps_the_combine_first(build) -> None:
    chain = build_transform_chain(_config(acceleration=1), build)
    assert _index(chain, PhysicsInformedMasking) is None
    assert _index(chain, CoilCombineTransform) is not None


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"acceleration": 1},
        {"trajectory_type": None},
        {"trajectory_type": "radial"},
        {"coil_processing_mode": "rss"},
        {"acceleration": 1, "keep_measurement": "acquired", "phase_encode_axis": -1},
    ],
)
def test_the_predicate_matches_the_physics_transform_it_mirrors(kw) -> None:
    config = _config(**kw)
    builds_the_mask = isinstance(
        physics_stage._build_physics_transform(config),
        (PhysicsInformedMasking, AcquiredMeasurement),
    )
    deferred = config.coil_plan.combine_after_mask
    assert deferred == (builds_the_mask and config.coil_processing_mode == "rss_image")


def test_an_acquired_measurement_takes_the_mask_slot_before_the_combine() -> None:
    config = _config(acceleration=1, keep_measurement="acquired", phase_encode_axis=-1)
    chain = build_transform_chain(config, "val")
    acquired, combine = _index(chain, AcquiredMeasurement), _index(chain, CoilCombineTransform)
    assert _index(chain, PhysicsInformedMasking) is None
    assert acquired is not None and combine is not None and acquired < combine


def test_the_masked_arm_yields_a_zero_filled_image_input_and_a_full_image_target() -> None:
    torch.manual_seed(0)
    kspace = torch.randn(COILS, H, W, 1, dtype=torch.complex64)
    stacked = torch.stack([kspace.real, kspace.imag], dim=1).flatten(0, 1)  # [Re0, Im0, Re1, ...]
    subject = tio.Subject(kspace=tio.ScalarImage(tensor=stacked))
    out = build_transform_chain(_config(), "val")(subject)

    assert out["input"].shape[0] == out["target"].shape[0] == 1
    assert out["measured_kspace"].shape[0] == 2 * COILS  # the measurement stays multi-coil
    assert not torch.allclose(out["input"].data, out["target"].data)  # the mask removed content

    full = torch.sqrt((ifft2c(kspace.permute(0, 3, 1, 2)).abs() ** 2).sum(0, keepdim=True))
    torch.testing.assert_close(
        out["target"].data[..., 0],
        full.permute(0, 2, 3, 1)[..., 0].squeeze(-1),
        atol=1e-4,
        rtol=1e-4,
    )


# ── the fastMRI route: the loader serves coils to a chain that masks, then combines ──


def _fastmri_cfg(mode: str = "rss_image"):
    from types import SimpleNamespace

    return SimpleNamespace(
        staging=SimpleNamespace(mode="off"),
        coils=SimpleNamespace(
            processing_mode=mode, svd_calibration_lines=None, keep_measurement="off"
        ),
        multi_contrast=SimpleNamespace(enabled=False, contrast_map=None),
        processing=SimpleNamespace(
            enable_kspace_normalization=False,
            kspace_percentile=0.99,
            enable_log_scaling=False,
            image_domain_crop_or_pad=None,
        ),
        expose=SimpleNamespace(field_strength=False),
        domain=SimpleNamespace(file_mix="refuse"),
        # The route tags splits by group and reads the site pattern since eb06f24e97 (D12).
        split=DataSplitConfigSchema(),
        groups=DataGroupsConfigSchema(),
    )


def _fastmri_route(monkeypatch, chain_config, index=None, block=None):
    import dataclasses

    from spectramr.data.builders import dataset_instantiator as di

    plan = dataclasses.replace(chain_config, coil_block=block).coil_plan
    cfg = _fastmri_cfg()
    monkeypatch.setattr(di.DatasetInstantiator, "_coil_plan", (cfg, plan))
    index = index if index is not None else []
    return di.DatasetInstantiator._create_fastmri_universal(
        cfg,
        list(index),
        list(index),
        build_transform_chain(chain_config, "train"),
        build_transform_chain(chain_config, "val"),
        False,
    )


def _write_fastmri_h5(path) -> dict:
    from tests.utils import h5_fixture as h5fx

    torch.manual_seed(0)
    k = torch.randn(1, COILS, H, W, dtype=torch.complex64).numpy()
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=k)
    return {"primary_path": str(path), "file_id": "synthetic", "slice_index": 0}


def test_the_fastmri_loader_serves_coils_to_a_chain_that_masks_then_combines(monkeypatch) -> None:
    from spectramr.config.schemas.physics import CoilProcessingConfig

    block = CoilProcessingConfig(
        combine={"method": "rss"}, output={"domain": "image", "channels": "magnitude"}
    )
    train_ds, val_ds = _fastmri_route(monkeypatch, _config(), block=block)
    for ds in (train_ds, val_ds):
        assert ds.coil_processing_mode == "flatten"  # interleaved Re/Im coils


def test_the_fastmri_loader_keeps_its_own_combine_when_the_chain_does_not_mask(monkeypatch) -> None:
    train_ds, val_ds = _fastmri_route(monkeypatch, _config(acceleration=1))
    modes = {ds.coil_processing_mode for ds in (train_ds, val_ds)}
    assert modes == {"rss_image"}


def test_a_masked_fastmri_rss_image_sample_runs_the_whole_chain(monkeypatch, tmp_path) -> None:
    """The crash this fixes: the loader collapsed coils, and the mask then refused one channel."""
    record = _write_fastmri_h5(tmp_path / "file.h5")
    train_ds, val_ds = _fastmri_route(monkeypatch, _config(), index=[record])
    for ds in (train_ds, val_ds):
        out = ds[0]
        assert out["input"].shape[0] == out["target"].shape[0] == 1
        assert out["measured_kspace"].shape[0] == 2 * COILS


def test_a_separate_target_image_is_refused_when_the_chain_combines_the_coils(monkeypatch) -> None:
    record = {"primary_path": "/x/a.h5", "target_path": "/x/a_target.nii.gz"}
    with pytest.raises(ValueError, match="target_path"):
        _fastmri_route(monkeypatch, _config(), index=[record])
