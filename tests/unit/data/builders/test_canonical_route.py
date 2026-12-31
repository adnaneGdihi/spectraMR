"""``canonical_orientation`` from a config to the batch: one scan is one array, whatever its file."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.unit.data.builders._orientations import KINDS, corpus
from tests.unit.data.builders.test_dicom_route import _config, _sides

TURN = "processing: {normalization_type: minmax, transforms: [{name: canonical_orientation}]}"
PLAIN = "processing: {normalization_type: minmax}"
SLICES = ("sampling: {enable_slice_2d: true}",)


def _batches(tmp_path, kind, *blocks, device="cpu", patch=(10, 8, 4)) -> dict[str, dict]:
    config = _config(tmp_path, corpus(tmp_path, kind), *blocks, patch=patch)
    out = {}
    for loader in _sides(config, device):
        for n, batch in enumerate(loader):
            out[f"{batch['subject_id'][0]}/{n}"] = batch
    return out


def _by_content(batches) -> list[tuple]:
    """Each batch's arrays; the training side is shuffled, so in an order of their own."""
    rows = [(b["input"].cpu().numpy(), b["target"].cpu().numpy()) for b in batches.values()]
    return sorted(rows, key=lambda r: r[0].tobytes())


def _same(a, b) -> bool:
    pairs = zip(_by_content(a), _by_content(b), strict=True)
    return all(np.array_equal(x, y) for one, two in pairs for x, y in zip(one, two, strict=True))


@pytest.mark.parametrize(("blocks", "patch"), [((), (10, 8, 4)), (SLICES, (10, 8, 1))])
def test_dicom_and_both_kinds_of_nifti_reach_the_model_as_one_array(tmp_path, blocks, patch):
    turned = [_batches(tmp_path, k, TURN, *blocks, patch=patch) for k in KINDS]
    assert _same(turned[0], turned[1]) and _same(turned[0], turned[2])
    plain = [_batches(tmp_path, k, PLAIN, *blocks, patch=patch) for k in KINDS]
    assert not _same(plain[0], plain[1]) and not _same(plain[1], plain[2])
    assert _same(plain[2], turned[2])  # what is RAS+ already is left as it is


@pytest.mark.gpu
def test_the_gpu_serves_what_the_cpu_serves(tmp_path):
    here = _batches(tmp_path, "dicom", TURN)
    there = _batches(tmp_path, "dcm2niix", TURN, device="cuda")
    for (x, y), (u, v) in zip(_by_content(here), _by_content(there), strict=True):
        np.testing.assert_allclose(u, x, atol=1e-6), np.testing.assert_allclose(v, y, atol=1e-6)


def test_the_affine_and_the_slices_of_a_turned_volume_are_the_canonical_ones(tmp_path):
    config = _config(tmp_path, corpus(tmp_path, "dicom"), TURN, *SLICES, patch=(10, 8, 1))
    _, val = _sides(config)
    item = val.dataset[0]
    assert np.all(np.diag(np.asarray(item["input"].affine))[:3] > 0)
    assert torch.is_tensor(item["input"].data) and item["input"].data.shape[-1] == 1


@pytest.mark.parametrize(
    ("dataset_type", "reason"),
    [("kspace", "complex_kspace_input"), ("m4raw", "complex_kspace_input")],
)  # fmt: skip
def test_a_dataset_that_has_no_affine_of_the_file_is_refused(dataset_type, reason):
    from tests.unit.data.chain.test_declared_volume import _chain, _settings

    with pytest.raises(ValueError, match=reason):
        _chain(_settings([{"name": "canonical_orientation"}], data__dataset_type=dataset_type))


def test_a_dicom_record_with_a_target_in_a_plain_manifest_is_refused(tmp_path):
    source = corpus(tmp_path, "dicom").replace("paired_manifest_path", "index_path")
    with pytest.raises(ValueError, match="paired_manifest_path"):
        _sides(_config(tmp_path, source))
