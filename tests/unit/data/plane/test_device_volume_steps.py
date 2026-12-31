"""The volume and series steps in the chain of a loader that feeds a CUDA device."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core.seeding import SeedPlan
from spectramr.core.snapshot_trace import SnapshotTrace, active
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.chain.registry import get_transform
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.project import EnsureSpatialConsistency
from spectramr.infrastructure.training.snapshot.loader_trace import trace_sample
from spectramr.pipelines.training.loop.device_feed import open_feed
from tests.unit.data.plane.project import _series_route as route
from tests.unit.data.plane.project._volume_steps import STEPS, sample
from tests.unit.data.plane.test_device_chain import _Items, mounted, needs_chain, use_plan
from tests.utils import nifti_fixture as nii


class _Samples(_Items):
    _plane_transform_last = True

    def __init__(self, chain, name):
        super().__init__(chain, n=2)
        self.name = name

    def __getitem__(self, i):
        images, entries = sample(self.name, i)
        held = {k: plane.ScalarImage(tensor=v, affine=route.affine()) for k, v in images.items()}
        subject = plane.Subject(**held, **entries, slice_index=i, has_target=True)
        return subject if self.transform is None else self.transform(subject)


@needs_chain
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name", sorted(STEPS))
def test_the_fed_batch_is_the_host_result_and_never_left_the_device(name, tmp_path):
    kwargs = dict(STEPS[name])
    if "template" in kwargs:
        kwargs["template"] = str(tmp_path / "t.nii")
        nii.save(nii.Nifti1Image(route.small_head(), route.affine()), kwargs["template"])
    step = get_transform(name).cls(**kwargs)
    chain = _compose_copying_once([step, EnsureSpatialConsistency()])
    with use_plan(SeedPlan(master=3)):
        data = _Samples(chain, name)
        host = torch.stack([data[i]["input"].data for i in range(2)])
        loader, placed = mounted(chain, data)
        assert placed.on_device, placed.chain_device
        [batch] = list(open_feed(loader, "cuda", 2, owner=loader))
    assert loader.device_chain.stamp["host_batches"] == 0
    got = batch["input"]
    assert got.device.type == "cuda"
    # An iterative fit rounds otherwise on the two devices, so the bound is on the mean.
    assert float((got.cpu() - host).abs().mean()) < 0.02 * float(host.abs().mean())


@needs_chain
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_defaced_batch_and_its_trace_hold_no_face_under_any_name_on_the_device():
    class Linked(_Samples):
        _plane_transform_last = True

        def __getitem__(self, i):
            x = sample("deface", i)[0]["input"]
            held = {
                k: plane.ScalarImage(tensor=x, affine=route.affine())
                for k in ("image", "kspace", "input")
            }
            target = plane.ScalarImage(tensor=x + 1, affine=route.affine())
            subject = plane.Subject(
                **held, target=target, file_id=f"f{i}", slice_index=i, has_target=True
            )
            return subject if self.transform is None else call_fresh(self.transform, subject)

    Linked.__module__ = "spectramr.data.plane.datasets.fake"  # its trace opens a draw scope
    steps = [("register_to_reference", {"kind": "translation"}), ("deface", {})]
    members = [get_transform(n).cls(**k) for n, k in steps]
    chain = _compose_copying_once([*members, EnsureSpatialConsistency()])
    with use_plan(SeedPlan(master=3)):
        loader, placed = mounted(chain, Linked(chain, "deface"))
        assert placed.on_device, placed.chain_device
        [batch] = list(open_feed(loader, "cuda", 2, owner=loader))
        trace = SnapshotTrace(phase="train", step=0)
        with active(trace):
            trace_sample(trace, loader.dataset, 0, 0, device_chain=loader.device_chain)
        trace.settle()
    gone = batch["target"] == 0
    assert float(gone.float().mean()) > 0.05
    for name in ("image", "kspace", "input"):
        assert float(batch[name][gone].abs().max()) == 0, name
    assert [s.name for s in trace.stages][:2] == ["withheld", "dataset_output"]
    first = trace.stages[1].tensors
    for name in ("image", "kspace", "input"):
        assert float(first[name][first["target"] == 0].abs().max()) == 0, name
