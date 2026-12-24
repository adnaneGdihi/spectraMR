"""SubjectsLoader on worker threads: order, thread-count independence, errors, shutdown and fork."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import plane
from tests.unit.data.plane._frozen_twin import twin

volumes = twin(__name__, "spectramr.data.volumes")


def _subject(tio, i: int, n: int = 10):
    g = torch.Generator().manual_seed(i)
    return tio.Subject(
        t1=tio.ScalarImage(tensor=torch.rand(1, n, n, n, generator=g)),
        seg=tio.LabelMap(tensor=(torch.rand(1, n, n, n, generator=g) > 0.5).float()),
        name=f"s{i}",
        age=i,
    )


def _dataset(tio, n=9, transform=None):
    return tio.SubjectsDataset([_subject(tio, i) for i in range(n)], transform=transform)


RANDOM = plane.Compose([plane.RandomFlip(axes=(0, 1, 2)), plane.RandomNoise(std=0.1)])


def _pass(workers, shuffle=True, passes=2):
    loader = plane.SubjectsLoader(
        _dataset(plane, transform=RANDOM), batch_size=2, num_workers=workers, shuffle=shuffle
    )
    with plane.draw_scope("loader", seed=7):
        return [b for _ in range(passes) for b in loader]


def test_a_pass_does_not_depend_on_the_thread_count():
    one, four = _pass(1), _pass(4)
    assert len(one) == len(four) == 10
    for a, b in zip(one, four, strict=True):
        assert a["name"] == b["name"] and torch.equal(a["t1"]["data"], b["t1"]["data"])
    assert one[0]["name"] != one[5]["name"] or not torch.equal(
        one[0]["t1"]["data"], one[5]["t1"]["data"]
    )
    assert all(
        torch.equal(a["t1"]["data"], b["t1"]["data"]) for a, b in zip(one, _pass(0), strict=True)
    )


def test_batches_come_back_in_index_order_whichever_thread_finishes_first():
    def slow(t):
        seen.append(1)
        time.sleep(0.003 * max(0, 12 - len(seen)))
        return t

    seen: list[int] = []
    loader = plane.SubjectsLoader(_dataset(plane, transform=plane.Lambda(slow)), num_workers=4)
    assert [b["name"][0] for b in loader] == [f"s{i}" for i in range(9)]


def test_the_batch_layout_is_the_owners():
    mine = next(iter(plane.SubjectsLoader(_dataset(plane), batch_size=3)))
    want = next(iter(volumes.SubjectsLoader(_dataset(volumes), batch_size=3)))
    assert set(mine) == set(want) and mine["name"] == want["name"]
    assert torch.equal(mine["age"], want["age"])
    for key in ("t1", "seg"):
        assert set(mine[key]) == set(want[key])
        assert torch.equal(mine[key]["data"], want[key]["data"])
        assert np.array_equal(mine[key]["affine"], want[key]["affine"])
        assert mine[key]["type"] == want[key]["type"]


def test_a_failing_sample_raises_once_after_every_earlier_batch():
    def boom(t):
        if float(t.flatten()[0]) == float(_subject(plane, 5)["t1"].data.flatten()[0]):
            raise KeyError("bad voxel")
        return t

    names = []
    loader = plane.SubjectsLoader(
        _dataset(plane, transform=plane.Lambda(boom)), batch_size=2, num_workers=4
    )
    with pytest.raises(KeyError, match="bad voxel") as info:
        for batch in loader:
            names.append(batch["name"])
    assert names == [["s0", "s1"], ["s2", "s3"]]
    assert info.value.__notes__ == [
        "spectramr.data.plane loader: sample 5, pass 0, stage 'transform'"
    ]


def test_lengths_and_refused_options():
    loader = plane.SubjectsLoader(_dataset(plane), batch_size=4, drop_last=False)
    assert len(loader) == 3 and len(iter(loader)) == 3
    refused = ({"pin_memory_device": "cuda"}, {"persistent_workers": True}, {"worker_init_fn": print})
    for option in refused:
        with pytest.raises(NotImplementedError, match=next(iter(option))):
            plane.SubjectsLoader(_dataset(plane), num_workers=2, **option)
    with pytest.raises(ValueError):
        plane.SubjectsLoader(_dataset(plane), prefetch_factor=2)


def _run(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    script = "import torch\nimport spectramr.data.plane as tio\n" + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
    )


SLOW_LOADER = """
    def slow(t):
        import time
        time.sleep(0.05)
        return t
    subjects = [tio.Subject(t1=tio.ScalarImage(tensor=torch.rand(1, 8, 8, 8))) for _ in range(64)]
    loader = tio.SubjectsLoader(tio.SubjectsDataset(subjects, transform=tio.Lambda(slow)), num_workers=4)
"""


def test_an_abandoned_pass_shuts_down_and_the_interpreter_exits():
    done = _run(
        SLOW_LOADER
        + """
    import gc, time
    it = iter(loader)
    next(it)
    start = time.monotonic()
    del it
    gc.collect()
    print(round(time.monotonic() - start, 2))
    it = iter(loader)
    next(it)
    """
    )
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.split()[-1]) < 1.0


def test_a_forked_child_refuses_the_parents_pass_and_starts_its_own():
    done = _run(
        SLOW_LOADER
        + """
    import os
    it = iter(loader)
    next(it)
    pid = os.fork()
    if pid == 0:
        import gc, sys
        try:
            next(it)
            os._exit(3)
        except RuntimeError as exc:
            ok = "forked" in str(exc)
        del it
        gc.collect()
        sys.exit(0 if ok and len(list(iter(loader))) == 64 else 4)
    _, status = os.waitpid(pid, 0)
    print(os.waitstatus_to_exitcode(status))
    """
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[-1] == "0"


def test_the_native_collate_matches_a_custom_collate_with_a_python_step_mid_chain():
    mid = plane.Compose(
        [plane.RandomFlip(axes=(0, 1, 2)), plane.Lambda(lambda t: t * 2), plane.RandomNoise(std=0.1)]
    )

    def run(workers, collate=None):
        kw = {} if collate is None else {"collate_fn": collate}
        loader = plane.SubjectsLoader(
            _dataset(plane, transform=mid), batch_size=2, num_workers=workers, **kw
        )
        with plane.draw_scope("loader", seed=7):
            return [b for _ in range(2) for b in loader]

    from spectramr.data.plane.loader import _collate

    custom = run(1, lambda subjects: _collate(subjects))
    for workers in (0, 1, 4):
        for a, b in zip(run(workers), custom, strict=True):
            assert a["name"] == b["name"] and a["age"].tolist() == b["age"].tolist()
            for key in ("t1", "seg"):
                assert torch.equal(a[key]["data"], b[key]["data"])
                assert np.array_equal(a[key]["affine"], b[key]["affine"])


@pytest.mark.parametrize("role", [None, "train"])
@pytest.mark.parametrize("shuffle", [True, False])
def test_the_notified_epoch_is_the_pass_and_a_resume_skips_into_it(shuffle, role):
    from spectramr.data.builders.data_loader_builder import notify_epoch
    from spectramr.data.resumable_sampler import skip_consumed_batches

    def loader():
        built = plane.SubjectsLoader(
            _dataset(plane, transform=RANDOM), batch_size=2, shuffle=shuffle
        )
        built.draw_role = role
        return built

    with plane.draw_scope("loader", seed=7):
        counted = loader()
        passes = [list(counted) for _ in range(6)]
        notified = loader()
        notify_epoch(notified, 5)
        resumed = loader()
        notify_epoch(resumed, 5)
        assert skip_consumed_batches(resumed, 2, served_batches=12)
        got, tail = list(notified), list(resumed)
    for want, have in ((passes[5], got), (passes[5][2:], tail)):
        assert len(want) == len(have)
        for a, b in zip(want, have, strict=True):
            assert a["name"] == b["name"] and torch.equal(a["t1"]["data"], b["t1"]["data"])


def _role_pass(role, *, seed=7, collate=None, workers=0):
    kw = {} if collate is None else {"collate_fn": collate}
    loader = plane.SubjectsLoader(
        _dataset(plane, transform=RANDOM), batch_size=3, num_workers=workers, **kw
    )
    loader.draw_role = role
    with plane.draw_scope("loader", seed=seed):
        return [b["t1"]["data"] for b in loader]


def test_a_train_and_a_val_loader_draw_differently_for_the_same_sample_and_pass():
    train, val = _role_pass("train"), _role_pass("val")
    assert not any(torch.equal(a, b) for a, b in zip(train, val, strict=True))
    assert not any(torch.equal(a, b) for a, b in zip(train, _role_pass(None), strict=True))


def test_the_same_role_and_seed_reproduce_on_either_item_path():
    from spectramr.data.plane.loader import _collate

    want = _role_pass("val")
    for got in (_role_pass("val", workers=4), _role_pass("val", collate=lambda s: _collate(s))):
        assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))
    assert not torch.equal(want[0], _role_pass("val", seed=8)[0])


def test_the_role_folds_into_the_plans_root_once():
    from spectramr.core.seeding import SeedPlan, active_plan, install_plan
    from spectramr.data.plane import draws

    previous = active_plan()
    install_plan(SeedPlan(11))
    try:
        root = draws.loader_seed("train")
        assert root is not None and root != draws.loader_seed("val")
        with plane.draw_scope(0, seed=root, role="train"):
            assert draws.loader_seed("train") == root
            with pytest.raises(RuntimeError, match="val loader iterated inside a train"):
                draws.loader_seed("val")
    finally:
        install_plan(previous)


@pytest.mark.parametrize("pin", [False, True])
def test_pin_memory_is_handed_to_the_pass_and_the_collate_is_not_wrapped(monkeypatch, pin):
    from spectramr.data.plane import loader as loader_mod

    seen = {}

    class _Pass:  # the loader keeps a weak reference to each live pass
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

    def item_pass(*args, pin=False, **kwargs):
        seen["pin"], seen["collate"] = pin, args[8]
        return _Pass()

    monkeypatch.setattr(loader_mod.native, "plane_item_pass", item_pass)
    collate = lambda samples: samples  # noqa: E731
    loader = plane.SubjectsLoader(_dataset(plane), batch_size=3, collate_fn=collate, pin_memory=pin)
    list(loader)
    assert seen == {"pin": pin, "collate": collate} and loader.collate_fn is collate
