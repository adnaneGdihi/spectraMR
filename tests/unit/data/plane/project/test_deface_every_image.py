"""After ``deface`` no image of a sample holds a voxel of the face, under any name, or it raises."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core.snapshot_trace import SnapshotTrace, active, record
from spectramr.data.chain.registry import build_transform
from spectramr.data.plane.collation import create
from spectramr.data.plane.device_batch import DeviceCollate
from spectramr.data.plane.image_names import MetadataHead
from spectramr.data.plane.project.traced_compose import TracedCompose
from spectramr.data.precision import active_precision
from spectramr.infrastructure.training.snapshot.loader_trace import trace_sample
from spectramr.infrastructure.training.snapshot.writer import TENSORS, TraceWriter
from tests.unit.data.plane.project import _series_route as route

HEAD = torch.as_tensor(route.small_head())[None]
DEFACE = ("deface", {})
REGISTER = ("register_to_reference", {"kind": "translation"})
BRAIN = ("brain_extraction", {"apply_to": ["input"]})
#: Both read the target, since a fit takes no NaN.
OF_TARGET = [(name, {**kwargs, "image": "target"}) for name, kwargs in (BRAIN, DEFACE)]


def linked(**more) -> plane.Subject:
    """A NIfTI pair as its loader builds it: ``image``, ``kspace`` and ``input`` are one image."""
    x, at = 0.5 * HEAD + 0.05, route.affine()
    names = {k: plane.ScalarImage(tensor=x, affine=at) for k in ("image", "kspace", "input")}
    target = plane.ScalarImage(tensor=HEAD + 0.05, affine=at)
    return plane.Subject(**names, target=target, **more)


def with_nan() -> plane.Subject:
    out = linked()
    out["input"].data[0, 16, 18, 15] = float("nan")  # inside the brain, under all three names
    return out


def host(steps, subject) -> dict:
    out = TracedCompose([build_transform(n, **k) for n, k in steps])._plane_call_fresh(subject)
    return {k: v.data[None] for k, v in out.items() if hasattr(v, "affine")}


def device(steps, *subjects, head=()) -> dict:
    """The torch steps of a device chain, over the host batch its workers collate."""
    items = [MetadataHead(list(head))._plane_call_fresh(s) for s in subjects]
    [source] = DeviceCollate(create("image").options, active_precision())(items)
    batch = source
    for name, kwargs in steps:
        batch = build_transform(name, **kwargs).apply_device_batch(batch, source)
    return {k: v["data"] for k, v in batch.items() if isinstance(v, dict) and "affine" in v}


def cleared() -> torch.Tensor:
    """The voxels that ``deface`` clears in the plain pair."""
    return (host([DEFACE], linked())["target"][0, 0] == 0) & (HEAD[0] + 0.05 > 0)


@pytest.mark.parametrize("form", [host, device])
@pytest.mark.parametrize(
    ("steps", "subject"),
    [
        ([DEFACE], linked),
        (OF_TARGET[1:], with_nan),
        ([REGISTER, DEFACE], linked),
        ([BRAIN, DEFACE], linked),
        ([REGISTER, BRAIN, DEFACE], linked),
        (OF_TARGET, with_nan),
    ],
    ids=["alone", "nan", "registered", "brain", "all", "nan_brain"],
)
def test_no_name_keeps_the_face(form, steps, subject):
    out = form(steps, subject())
    gone = out["target"][0, 0] == 0
    assert gone.float().mean() > 0.05
    for name in ("image", "kspace", "input"):
        assert float(out[name][0, 0][gone].abs().max()) == 0, name
        assert torch.equal(out[name].nan_to_num(7), out["input"].nan_to_num(7)), name


@pytest.mark.parametrize("form", [host, device])
@pytest.mark.parametrize("extra", ["image", "voxels"])
def test_an_image_that_would_keep_its_face_is_refused_by_name(form, extra):
    third = HEAD.clone()
    if extra == "image":
        third = plane.ScalarImage(tensor=third, affine=route.affine())
    with pytest.raises(ValueError, match=r"deface: \['magnitude'\] would keep the face"):
        form([DEFACE], linked(magnitude=third))
    if extra == "image":
        named = ("deface", {"apply_to": ["input", "target", "magnitude"]})
        out = form([named], linked(magnitude=third))
        assert float(out["magnitude"][0, 0][out["input"][0, 0] == 0].abs().max()) == 0


@pytest.mark.parametrize("form", [host, device])
def test_the_masks_and_the_field_of_other_steps_hold_no_face(form):
    field = plane.ScalarImage(tensor=torch.zeros_like(HEAD), affine=route.affine())
    steps = [("brain_extraction", {}), ("deface", {"mask": "brain_mask"})]
    out = form(steps, linked(susceptibility_field=field, motion_covered=field))
    assert float(out["brain_mask"].sum()) > 0


def test_names_are_one_image_only_when_every_row_says_so():
    apart = linked()
    apart["kspace"].set_data(HEAD.clone())
    with pytest.raises(ValueError, match=r"\['kspace'\] would keep the face"):
        device([DEFACE], linked(), apart)


def test_a_metadata_step_before_the_device_chain_keeps_the_names():
    def stamp(subject):
        subject["b_values"] = torch.zeros(1)
        return subject

    out = device([DEFACE], linked(), head=[stamp])
    assert torch.equal(out["kspace"], out["input"]) and torch.equal(out["image"], out["input"])


def test_images_that_only_look_alike_are_two():
    """Two maps may hold equal voxels; a write to one leaves the other."""
    zeros = [plane.ScalarImage(tensor=HEAD.clone(), affine=route.affine()) for _ in "ab"]
    out = host(
        [("spatial_smoothing", {"fwhm_mm": 9.0})], plane.Subject(input=zeros[0], b0=zeros[1])
    )
    assert torch.equal(out["b0"][0], HEAD) and not torch.equal(out["input"][0], HEAD)


def test_a_step_whose_rows_write_different_names_is_refused():
    class Odd(type(build_transform("deface"))):
        def run(self, item):
            if float(item.entries["odd"]) > 0:
                item.add("extra", item.images["input"].data, "input")

    subjects = [linked(odd=torch.tensor(float(n))) for n in range(2)]
    items = DeviceCollate(create("image").options, active_precision())(subjects)
    with pytest.raises(ValueError, match=r"\['extra'\] in some rows"):
        Odd().apply_device_batch(items[0], items[0])


@pytest.mark.parametrize("first", [[], [REGISTER]], ids=["alone", "registered"])
def test_a_served_batch_and_its_snapshot_hold_no_face(monkeypatch, tmp_path, first):
    data = tmp_path / "data"
    data.mkdir()
    route.write_pairs(data, 0.5 * HEAD[0] + 0.05, HEAD[0] + 0.05)
    steps = [{"name": n, "kwargs": k} for n, k in [*first, DEFACE]]
    gone = cleared()
    for role, loader in route.loaders(monkeypatch, route.paired_settings(data, steps)).items():
        batch = next(iter(loader))
        voxels = {
            k: v for k, v in batch.items()
            if torch.is_tensor(v) and tuple(v.shape[-3:]) == route.SIZE
        }  # fmt: skip
        assert {"input", "target", "image", "kspace"} <= {*voxels}
        trace = SnapshotTrace(phase=role, step=0)
        with active(trace):
            trace_sample(trace, loader.dataset, 0, 0)
            record("batch", "collated", voxels)
        trace.settle()
        out = TraceWriter(tmp_path / role, save_images=False, save_tensors=True).write(trace, {})
        stages = torch.load(out / TENSORS, weights_only=True)
        assert {*stages["batch/collated"]} == {*voxels} and "loader/dataset_output" in stages
        for name, v in [*voxels.items(), *(kv for s in stages.values() for kv in s.items())]:
            if tuple(v.shape[-3:]) == route.SIZE:
                assert float(v[..., gone].abs().max()) == 0, (role, name)
            elif tuple(v.shape[-2:]) == route.SIZE[:2]:
                assert float(v[..., gone[..., route.SIZE[2] // 2]].abs().max()) == 0, (role, name)


def test_the_trace_of_a_sample_that_cannot_be_defaced_holds_no_voxel():
    """The session writes a trace whose sample failed; the dataset had recorded the raw image."""

    class Items:
        def __len__(self):
            return 1

        def __getitem__(self, i):
            record("loader", "coil_head", {"primary": HEAD})
            return host([DEFACE], linked(magnitude=plane.ScalarImage(tensor=HEAD)))

    trace = SnapshotTrace(phase="train", step=0)
    with active(trace), pytest.raises(ValueError, match="would keep the face"):
        trace_sample(trace, Items(), 0, 0)
    assert [s.name for s in trace.stages] == ["withheld"]


def test_a_loader_trace_starts_after_the_face_is_gone():
    trace = SnapshotTrace(phase="train", step=0, batched=False)
    with active(trace):
        host(
            [("spatial_smoothing", {"fwhm_mm": 9.0}), OF_TARGET[1], ("gibbs_unringing", {})],
            linked(),
        )
    assert [s.name for s in trace.stages] == ["withheld", "dataset_output", "02_GibbsUnringing"]
    assert trace.stages[0].params == {"until_after": "01_Deface"}
    assert {*trace.stages[1].tensors} == {"image", "kspace", "input", "target"}
    first = trace.stages[1].tensors
    gone = first["target"] == 0
    assert gone.any()
    for name in ("image", "kspace", "input"):
        assert float(first[name][gone].abs().max()) == 0, name
