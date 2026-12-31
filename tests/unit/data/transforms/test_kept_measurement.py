"""Batch contract of ``data.coils.keep_measurement`` on synthetic multi-coil k-space (CPU).

The validation batch must carry ``y``, the mask and the stored maps such that
``y == mask * fft2c(maps * x)`` on the acquisition grid, through the real validation
chain, collation, the batch adapter and the loop's square pad. Off, nothing is added.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.batch_types import BatchAdapter
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.collation.strategies import CollateStrategyFactory
from spectramr.data.index.m4raw_identity import _maps_origin, check_store_file_id
from spectramr.data.m4raw.coil_map_source import CoilMapSource
from spectramr.data.m4raw.coil_maps import (
    MAP_FORMAT_VERSION,
    calibration_tag,
    map_path,
    save_coil_maps,
)
from spectramr.data.plane.project.kept_measurement import KeptMeasurementCheck
from spectramr.data.plane_spec.pe_layout import torchio_layout
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import (
    coil_maps,
    measurement_operands,
)
from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

COILS, DEPTH = 4, 2
FILE_ID = "2022061003_T101"


def _calibration(acs: int) -> dict:
    return {"acs_size": acs, "kernel_size": 6, "eigen_threshold": 0.95}


def _scan(height: int, width: int, seed: int = 0, depth: int = DEPTH):
    """``(maps, x, full k-space)`` in store order ``(D, C, H, W)``, maps unit coil-RSS."""
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(depth, COILS, height, width, generator=g, dtype=torch.complex64)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    x = torch.randn(depth, 1, height, width, generator=g, dtype=torch.complex64)
    return maps, x, fft2c(maps * x)


def _store(tmp_path, maps, acs: int, recipe: str = "all_reps_mean", **meta) -> CoilMapSource:
    meta = {"format_version": MAP_FORMAT_VERSION, "recipe": recipe, **_calibration(acs), **meta}
    save_coil_maps(map_path(tmp_path, FILE_ID), maps, meta)
    return CoilMapSource(tmp_path, "raise", _calibration(acs), recipe)


def _subject(kspace: torch.Tensor, coils: int = COILS) -> tio.Subject:
    """What the subject builder serves on the flatten route: interleaved ``(2C, H, W, D)``."""
    volume = kspace.permute(1, 2, 3, 0)[:coils]
    ri = torch.view_as_real(volume).permute(0, 4, 1, 2, 3).reshape(2 * coils, *volume.shape[1:])
    image = tio.ScalarImage(tensor=ri.clone())
    subject = tio.Subject(kspace=image, input=image, target=tio.ScalarImage(tensor=ri.clone()))
    subject["file_id"] = FILE_ID
    return subject


def _attach(subject: tio.Subject, source: CoilMapSource, record: dict) -> None:
    """Stamp the stored maps and their provenance on ``subject``, as the plane dataset does."""
    kspace = subject["kspace"].data
    _, height, width, depth = kspace.shape
    file_id = check_store_file_id(str(subject["file_id"]))
    probe = torch.empty((depth, COILS, height, width), device="meta")
    maps, origin = source.maps_for(file_id, [probe], slice_index=record.get("slice_index"))
    affine = subject["kspace"].affine
    subject.add_image(
        tio.ScalarImage(tensor=torchio_layout(maps), affine=affine), "sensitivity_complex"
    )
    subject["coil_maps_source"] = origin
    subject["coil_maps_estimated_from"], subject["coil_maps_include_record"] = _maps_origin(
        source, file_id
    )
    subject["coil_maps_calibration"] = calibration_tag(source.calibration)
    subject["measurement_grid"] = torch.tensor([height, width], dtype=torch.int64)


def _chain(keep: str = "validation", acceleration: float = 4.0, patch=(32, 32, 1)) -> tio.Compose:
    config = TransformChainConfig(
        patch_size=patch,
        trajectory_type="cartesian",
        acceleration=acceleration,
        center_fraction=0.25,
        mask_direction="y",
        dataset_type="kspace",
        coil_processing_mode="rss_image",
        keep_measurement=keep,
    )
    return build_transform_chain(config, "val")


def _validation_batch(subjects, patch):
    batch = BatchAdapter.from_dict(CollateStrategyFactory.create("image").collate(subjects))
    config = SimpleNamespace(
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=list(patch))),
        model=SimpleNamespace(spatial_dims=2, model_type="unet"),
    )
    _flatten_validation_fields(batch, config, None)
    return batch


@pytest.mark.parametrize(
    "grid,loop_crop",
    [((32, 32), (32, 32)), ((32, 24), (32, 32))],
    ids=["unpadded", "loop_square_pad"],
)
def test_kept_operands_satisfy_the_forward_model(tmp_path, monkeypatch, grid, loop_crop):
    """``y == mask * fft2c(maps * crop(x_pad))``; the loop pads the image, never y."""
    resolved = []
    monkeypatch.setattr(
        "spectramr.pipelines.training.validation.staging.resolve_model_spatial_dims",
        lambda model: resolved.append(model) or 2,
    )
    height, width = grid
    maps, x, kspace = _scan(height, width)
    source = _store(tmp_path, maps, acs=4)
    subject = _subject(kspace)
    _attach(subject, source, {"primary_path": "synthetic.h5"})
    served = _chain(patch=(height, width, 1))(subject)
    batch = _validation_batch([served], loop_crop)
    assert resolved, "the patched resolver was never called: the patch target is stale"
    kept = measurement_operands(batch, batch.target)

    assert kept is not None
    assert batch.target.shape[-2:] == loop_crop
    assert kept.window == (0, (loop_crop[1] - width) // 2, height, width)
    assert kept.y_kspace.shape == (DEPTH, COILS, height, width)
    assert kept.y_kspace.dtype == torch.complex64 and kept.coil_maps.dtype == torch.complex64
    assert 0 < float(kept.mask.mean()) < 1
    expected = kept.mask * fft2c(kept.coil_maps * x)
    torch.testing.assert_close(kept.y_kspace, expected, rtol=1e-4, atol=1e-5)
    # The padded image, cropped by the window, is |x| (unit-RSS maps, no image normalisation),
    # and outside the window it is the loop's zero padding, not measured signal.
    torch.testing.assert_close(kept.crop(batch.target), x.abs(), rtol=1e-4, atol=1e-5)
    # Every map reader goes through the kept operands: the maps pad with the image.
    maps_like, _ = coil_maps(batch, batch.target)
    assert maps_like.shape[-2:] == loop_crop
    torch.testing.assert_close(kept.crop(maps_like), kept.coil_maps)
    outside = batch.target.clone()
    outside[..., kept.window[1] : kept.window[1] + width] = 0
    assert float(outside.abs().max()) == 0.0


def test_a_loader_resize_of_the_kspace_is_refused(tmp_path):
    """A slice under patch_size is zero-padded in k-space before masking: not the acquisition."""
    maps, _, kspace = _scan(32, 24)
    subject = _subject(kspace)
    _attach(subject, _store(tmp_path, maps, acs=4), {"primary_path": "synthetic.h5"})
    with pytest.raises(ValueError, match="off the acquisition grid"):
        _chain(patch=(32, 32, 1))(subject)


def test_off_adds_no_check_and_no_keys():
    _, _, kspace = _scan(32, 32)
    chain = _chain(keep="off")
    assert not any(isinstance(t, KeptMeasurementCheck) for t in chain.transforms)
    served = chain(_subject(kspace))
    assert "sensitivity_complex" not in served and "measurement_grid" not in served
    assert measurement_operands({"input": torch.zeros(1)}, torch.zeros(1, 1, 4, 4)) is None


def test_a_chain_without_the_loader_mask_refuses_the_subject(tmp_path):
    """The settings refuse this arm at load; a chain built around them still raises per subject."""
    maps, _, kspace = _scan(32, 32)
    subject = _subject(kspace)
    _attach(subject, _store(tmp_path, maps, acs=4), {"primary_path": "synthetic.h5"})
    with pytest.raises(ValueError, match="lacks"):
        _chain(acceleration=1.0)(subject)


def test_single_coil_measurement_raises_in_the_check():
    subject = tio.Subject(
        measured_kspace=tio.ScalarImage(tensor=torch.zeros(2, 8, 8, 1)),
        mask=tio.LabelMap(tensor=torch.ones(1, 8, 8, 1)),
        sensitivity_complex=tio.ScalarImage(tensor=torch.ones(1, 8, 8, 1, dtype=torch.complex64)),
    )
    subject["measurement_grid"] = torch.tensor([8, 8])
    subject["coil_maps_calibration"] = "acs_size=4;kernel_size=6;eigen_threshold=0.95"
    with pytest.raises(ValueError, match="single-coil source"):
        KeptMeasurementCheck()(subject)


def test_calibration_wider_than_the_acquired_band_raises(tmp_path):
    maps, _, kspace = _scan(32, 32)
    source = _store(tmp_path, maps, acs=24)
    subject = _subject(kspace)
    _attach(subject, source, {"primary_path": "synthetic.h5"})
    with pytest.raises(ValueError, match="calibrated on a centre 24x24 window"):
        _chain()(subject)


def test_unequal_depths_are_unpadded_with_the_image(tmp_path):
    """Collation zero-pads depth; validation's per-sample split must cut y and maps back too."""
    from spectramr.data.collation.unpad import split_padded_batches

    served = []
    for depth in (2, 3):
        root = tmp_path / str(depth)
        root.mkdir()
        maps, _, kspace = _scan(32, 32, seed=depth, depth=depth)
        subject = _subject(kspace)
        _attach(subject, _store(root, maps, acs=4), {"primary_path": "synthetic.h5"})
        served.append(_chain()(subject))
    batch = CollateStrategyFactory.create("image").collate(served)
    depths = []
    for piece in split_padded_batches([batch]):
        adapted = BatchAdapter.from_dict(piece)
        depth = adapted.input.shape[-1]
        assert adapted.metadata["measured_kspace"].shape[-1] == depth
        assert adapted.metadata["sensitivity_complex"].shape[-1] == depth
        depths.append(depth)
    assert depths == [2, 3]


def test_log_scaled_kspace_is_refused(tmp_path):
    """log1p makes y non-linear in x; the relation y = M F(S x) no longer holds."""
    maps, _, kspace = _scan(32, 32)
    subject = _subject(kspace)
    _attach(subject, _store(tmp_path, maps, acs=4), {"primary_path": "synthetic.h5"})
    served = _chain(keep="off")(subject)
    served["measurement_grid"] = torch.tensor([32, 32])
    served["coil_maps_calibration"] = "acs_size=4;kernel_size=6;eigen_threshold=0.95"
    served["kspace_log_scaled"] = True
    with pytest.raises(ValueError, match="log1p"):
        KeptMeasurementCheck()(served)


@pytest.mark.parametrize(
    "recipe,served,expected",
    [
        ("input_repetition", "2022061003_T101", ("2022061003_T101", "yes")),
        ("input_repetition", "2022061003_T102", ("2022061003_T101", "no")),
        ("all_reps_mean", "2022061003_T102", ("2022061003_T101,2022061003_T102", "yes")),
    ],
)
def test_the_record_states_which_repetition_its_maps_came_from(tmp_path, recipe, served, expected):
    maps, _, kspace = _scan(32, 32)
    files = ["2022061003_T101.h5", "2022061003_T102.h5"]
    source = _store(tmp_path, maps, acs=4, recipe=recipe, source_files=files)
    subject = _subject(kspace)
    subject["file_id"] = served
    _attach(subject, source, {"primary_path": f"{served}.h5"})
    assert (subject["coil_maps_estimated_from"], subject["coil_maps_include_record"]) == expected


def test_a_store_file_without_source_files_says_unrecorded(tmp_path):
    maps, _, kspace = _scan(32, 32)
    subject = _subject(kspace)
    _attach(subject, _store(tmp_path, maps, acs=4), {"primary_path": "synthetic.h5"})
    assert subject["coil_maps_include_record"] == "unrecorded"
