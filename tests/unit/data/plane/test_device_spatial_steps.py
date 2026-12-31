"""Registration and brain extraction in the chain of a loader that feeds a CUDA device."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core.seeding import SeedPlan
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.plane.project import (
    BrainExtraction,
    EnsureSpatialConsistency,
    RegisterToReference,
)
from spectramr.pipelines.training.loop.device_feed import open_feed
from tests.unit.data.plane.project._head import affine, head
from tests.unit.data.plane.test_device_chain import _Items, mounted, needs_chain, use_plan


class _Heads(_Items):
    _plane_transform_last = True

    def __getitem__(self, i):
        images = {
            "input": plane.ScalarImage(tensor=head((3.0 * i, -3.0, 0.0), 0.5)[0], affine=affine()),
            "target": plane.ScalarImage(tensor=head()[0], affine=affine()),
        }
        subject = plane.Subject(**images, file_id=f"f{i}", slice_index=i, has_target=True)
        return subject if self.transform is None else self.transform(subject)


@needs_chain
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_fed_batches_are_aligned_and_masked_on_the_device():
    chain = _compose_copying_once([
        RegisterToReference(kind="translation"),
        BrainExtraction(image="target", apply_to=["input"]),
        EnsureSpatialConsistency(),
    ])  # fmt: skip
    with use_plan(SeedPlan(master=3)):
        loader, placed = mounted(chain, _Heads(chain, n=4))
        assert placed.on_device, placed.chain_device
        [batch] = list(open_feed(loader, "cuda", 2, owner=loader))
    assert loader.device_chain.stamp["host_batches"] == 0
    assert batch["input"].device.type == batch["brain_mask"].device.type == "cuda"
    mask, want = batch["brain_mask"].cpu() > 0, head(contrast=0.5)[0]
    for x, inside in zip(batch["input"].cpu(), mask, strict=True):
        assert float(x[~inside].abs().max()) == 0
        assert float((x - want)[inside].abs().mean() / want[inside].abs().mean()) < 0.06
