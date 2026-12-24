"""The Rust item path on its less travelled branches, against the Python path (forced by a
collate that is not the default): path-backed subjects with and without ``load_getitem``, a file
that cannot be read, and a ``copy=False`` chain whose last member raises."""

from __future__ import annotations

import pytest
import torch

from tests.unit.data.plane._cases import plane


def _python_collate(subjects):
    return plane.SubjectsLoader._collate(subjects)


def _subject(path):
    return plane.Subject(
        t=plane.ScalarImage(tensor=torch.ones(1, 4, 4, 3)), u=plane.ScalarImage(path), name="s"
    )


def _run(path, transform, load, collate):
    dataset = plane.SubjectsDataset([_subject(path)], transform=transform, load_getitem=load)
    with plane.draw_scope("edges", seed=1):
        try:
            return list(plane.SubjectsLoader(dataset, batch_size=1, collate_fn=collate)), dataset
        except Exception as e:  # the error is part of the contract
            return (type(e), str(e), getattr(e, "__notes__", None)), dataset


@pytest.fixture
def files(tmp_path):
    good, bad = tmp_path / "good.nii.gz", tmp_path / "bad.nii.gz"
    plane.ScalarImage(tensor=torch.arange(48.0).reshape(1, 4, 4, 3)).save(good)
    bad.write_bytes(b"not a nifti")
    return good, bad


@pytest.mark.parametrize("load", [True, False])
@pytest.mark.parametrize("include", [None, ["t"]])
def test_path_backed_subjects_match_the_python_path(files, load, include):
    good, bad = files
    transform = plane.RandomFlip(axes=(0,), include=include)
    rust, dataset = _run(good, transform, load, None)
    python, _ = _run(good, transform, load, _python_collate)
    for a, b in zip(rust, python, strict=True):
        assert torch.equal(a["u"]["data"], b["u"]["data"])
        assert torch.equal(a["t"]["data"], b["t"]["data"])
    assert not dataset._subjects[0]["u"].is_loaded  # the dataset's subject is never loaded
    assert _run(bad, transform, load, None)[0] == _run(bad, transform, load, _python_collate)[0]


def _two_images():
    g = torch.Generator().manual_seed(0)
    return plane.Subject(
        f=plane.ScalarImage(tensor=torch.rand(1, 6, 5, 4, generator=g)),
        u=plane.ScalarImage(tensor=(torch.rand(1, 6, 5, 4, generator=g) * 200).to(torch.uint8)),
    )


def _plus_one(x):
    return x + 1


@pytest.mark.parametrize(
    ("chain", "prefix", "history"),
    [
        (
            lambda: plane.Compose([plane.Flip(0), plane.Blur(1.0)], copy=False),
            [plane.Flip(0), plane.Blur(1.0, include=["f"])],
            ["Flip"],
        ),
        (
            lambda: plane.Compose(
                [plane.Flip(0), plane.Lambda(_plus_one), plane.Blur(1.0)], copy=False
            ),
            [plane.Flip(0), plane.Lambda(_plus_one), plane.Blur(1.0, include=["f"])],
            ["Flip", "Lambda"],
        ),
        (lambda: plane.Blur(1.0, copy=False), [plane.Blur(1.0, include=["f"])], []),
    ],
)
def test_a_copy_false_chain_that_raises_leaves_what_ran_before_it(chain, prefix, history):
    """In place, as the Python path runs it: the members before the failing one stay applied
    (data and history), and the failing one keeps the images it finished."""
    subject, expected = _two_images(), _two_images()
    with plane.draw_scope("c", seed=3), pytest.raises(NotImplementedError, match="uint8"):
        chain()(subject)
    with plane.draw_scope("c", seed=3):
        for op in prefix:
            expected = op(expected)
    for name in ("f", "u"):
        assert torch.equal(subject[name].data, expected[name].data)
    assert [n for n, _ in subject.applied_transforms] == history


def _double_in_place(x):
    return x.mul_(2)


def _same(x):
    return x


def test_a_stage_after_a_python_step_reads_what_the_step_wrote_in_place():
    """The re-lift reuses an image the step left in place (same image, tensor, affine and
    layout); a step that writes that tensor in place must still be seen by the next stage."""
    ops = (
        plane.Lambda(_same),
        plane.Flip(0, include=["f"]),
        plane.Lambda(_double_in_place),
        plane.Pad(1),
    )
    with plane.draw_scope("c", seed=3):
        got = plane.Compose(list(ops))(_float_pair())
    expected = _float_pair()
    for op in ops:
        expected = op(expected)
    for name in ("f", "g"):
        assert torch.equal(got[name].data, expected[name].data)


def _float_pair():
    g = torch.Generator().manual_seed(1)
    return plane.Subject(
        f=plane.ScalarImage(tensor=torch.rand(1, 6, 5, 4, generator=g)),
        g=plane.ScalarImage(tensor=torch.rand(1, 6, 5, 4, generator=g)),
    )


def _transpose_in_place(x):
    return x.transpose_(2, 3)


def _require_grad(x):
    return x.requires_grad_()


# The leading step makes each image's tensor private (no longer copy-on-write), so the re-lift
# after the second step meets the very tensor it handed back.
def test_a_python_step_that_changes_layout_in_place_is_read_again():
    """Same tensor, same address, new strides: the next stage reads the transposed layout."""
    ops = (
        plane.Lambda(_same),
        plane.Flip(0, include=["f"]),
        plane.Lambda(_transpose_in_place),
        plane.ZNormalization(),
    )
    with plane.draw_scope("c", seed=3):
        got = plane.Compose(list(ops))(_float_pair())
    expected = _float_pair()
    for op in ops:
        expected = op(expected)
    for name in ("f", "g"):
        assert got[name].data.shape == expected[name].data.shape
        assert torch.equal(got[name].data, expected[name].data)


def test_a_python_step_that_requires_grad_is_refused_as_on_the_python_path():
    ops = (
        plane.Lambda(_same),
        plane.Flip(0, include=["f"]),
        plane.Lambda(_require_grad),
        plane.ZNormalization(),
    )
    with pytest.raises(ValueError) as chained:
        plane.Compose(list(ops))(_float_pair())
    expected = _float_pair()
    with pytest.raises(ValueError) as stepwise:
        for op in ops:
            expected = op(expected)
    assert str(chained.value) == str(stepwise.value)


def _zeroing_collate(subjects):
    seen = [s["target"].data.clone() for s in subjects]
    for s in subjects:
        s["target"].data.mul_(0)
    return seen


@pytest.mark.parametrize("workers", [0, 2])
def test_a_collate_that_writes_the_items_in_place_leaves_the_dataset_alone(workers):
    """The chain leaves ``target`` untouched, so its image is still copy-on-write when the
    collate receives it; a write through it must not reach the dataset's subject."""
    g = torch.Generator().manual_seed(2)
    subjects = [
        plane.Subject(
            input=plane.ScalarImage(tensor=torch.rand(1, 6, 5, 4, generator=g)),
            target=plane.ScalarImage(tensor=torch.rand(1, 6, 5, 4, generator=g) + 1),
        )
        for _ in range(3)
    ]
    before = [s["target"].data.clone() for s in subjects]
    dataset = plane.SubjectsDataset(subjects, transform=plane.RandomFlip(axes=(0,), include=["input"]))
    loader = plane.SubjectsLoader(
        dataset, batch_size=2, num_workers=workers, collate_fn=_zeroing_collate
    )
    with plane.draw_scope("cow", seed=4):
        seen = [t for _ in range(2) for batch in loader for t in batch]
    assert all(torch.equal(s["target"].data, b) for s, b in zip(dataset._subjects, before, strict=True))
    assert all(torch.equal(t, b) for t, b in zip(seen, before + before, strict=True))


@pytest.mark.parametrize("collate", [None, _python_collate])
def test_the_first_failing_sample_raises_whichever_step_failed(files, collate):
    """Sample 0 fails in its chain, sample 1 in its load: sample 0's error is the batch's."""
    _, bad = files
    first = plane.Subject(t=plane.ScalarImage(tensor=torch.ones(1, 4, 4, 3, dtype=torch.uint8)))
    dataset = plane.SubjectsDataset(
        [first, plane.Subject(t=plane.ScalarImage(bad))], transform=plane.Blur(1.0), load_getitem=True
    )
    loader = plane.SubjectsLoader(dataset, batch_size=2, collate_fn=collate)
    with plane.draw_scope("order", seed=1), pytest.raises(NotImplementedError, match="uint8"):
        list(loader)
    alone = plane.SubjectsDataset([plane.Subject(t=plane.ScalarImage(bad))], load_getitem=True)
    with plane.draw_scope("order", seed=1), pytest.raises(Exception) as load_error:
        list(plane.SubjectsLoader(alone, batch_size=1, collate_fn=collate))
    assert not isinstance(load_error.value, NotImplementedError)
