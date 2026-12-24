"""The plane TRAIN stream across epochs and resume equals the recorded golden.

The loaders are built by ``build_plane_train_loader``, the call ``DataPipelineDirector.build_dataloaders``
makes, over ``spectramr.data.plane`` subjects, under the ``SeedPlan`` of a fixed ``run.seed``. Two
routes are pinned: ``plain`` (one shuffled item per sample) and ``queue`` (shuffled random patches
through a plane ``Queue``, whose full queue cuts a subject's visit). Each walks epochs 0 and 1 as the
training loop does (``notify_epoch``); a resume rebuilds the loader inside epoch 1, skips what was
served and must continue the uninterrupted stream. Sharding is tested in
``test_shard.py``. Regenerate the golden only for a change that is meant to
alter the stream: ``python tests/unit/data/plane/test_plane_train_stream_golden.py --write``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.data_loader_builder import notify_epoch
from spectramr.data.builders.queue_config import TorchIOQueueConfig
from spectramr.data.builders.train_route import TrainLoaderRequest
from spectramr.data.plane import loader as loader_module
from spectramr.data.plane import queue as queue_module
from spectramr.data.plane.director_build import build_plane_train_loader
from spectramr.data.resumable_sampler import skip_consumed_batches
from tests.unit.data.plane.test_loader_kwargs import _plan
from tests.unit.data.plane_spec._settings import make_settings

GOLDEN = Path(__file__).with_name("plane_train_stream_golden.json")
ROUTES = ("plain", "queue")
N, SIDE, PATCH, SEED, BATCH, SPV, QUEUE = 6, 16, (8, 8, 1), 7, 2, 2, 5


def _tensors() -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    return [
        (torch.rand(1, SIDE, SIDE, 1, generator=g), torch.rand(1, SIDE, SIDE, 1, generator=g))
        for _ in range(N)
    ]


def _settings():
    return make_settings(
        run__seed=SEED,
        data__collation={"strategy": "image"},
        data__sampling={
            "patch_size": list(PATCH),
            "samples_per_volume": SPV,
            "queue_length": QUEUE,
        },
        data__loader={"batch_size": BATCH},
    )


@pytest.fixture(autouse=True)
def _seed_plan(monkeypatch):
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan.for_data(_settings()))


def build(route: str, workers: int = 0):
    settings = _settings()
    subjects = [
        plane.Subject(
            input=plane.ScalarImage(tensor=x), target=plane.ScalarImage(tensor=y), file_id=f"f{i}"
        )
        for i, (x, y) in enumerate(_tensors())
    ]
    queue_config = TorchIOQueueConfig(
        queue_length=QUEUE,
        samples_per_volume=SPV,
        patch_size=PATCH,
        batch_size=BATCH,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=False,
        collation=settings.data.collation,
        dataset_type=settings.data.dataset_type,
        seed_plan=SeedPlan.for_data(settings),
    )
    request = TrainLoaderRequest(
        config=settings,
        data_config=settings.data,
        dataset=plane.SubjectsDataset(subjects),
        loader_patch=PATCH,
        num_workers=0,
        pin_memory=False,
        persistent=False,
        prefetch=2,
        shuffle=True,
        group_sampler=None,
        slice_sampler=lambda: None,
        queue_config=queue_config if route == "queue" else None,
    )
    return build_plane_train_loader(route, request, plan=_plan(workers, 0))


def fingerprint(route: str, batch: dict) -> object:
    """The subject indices a whole-item batch holds; a patch batch is hashed (patches are crops)."""
    if route == "plain":
        subjects = [x for x, _ in _tensors()]  # the collate squeezes the depth axis
        return [
            i
            for row in batch["input"]
            for i, x in enumerate(subjects)
            if torch.equal(row, x.reshape(row.shape))
        ]
    h = hashlib.sha256()
    for key in ("input", "target"):
        h.update(batch[key].contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _epochs(route: str, loader, epochs: range, resume_at: int | None = None) -> list:
    out = []
    for epoch in epochs:
        notify_epoch(loader, epoch)
        if resume_at is not None and epoch == epochs[0]:
            skip_consumed_batches(loader, resume_at % len(loader), served_batches=resume_at)
        out.append([fingerprint(route, b) for b in loader])
    return out


def _close(loader) -> None:
    close = getattr(loader.dataset, "close", None)
    if callable(close):
        close()


def uninterrupted(route: str, workers: int = 0) -> dict:
    loader = build(route, workers)
    per_epoch = len(loader)
    epoch0, epoch1 = _epochs(route, loader, range(2))
    _close(loader)
    return {"batches_per_epoch": per_epoch, "epoch0": epoch0, "epoch1": epoch1}


def resumed(route: str) -> dict:
    loader = build(route)
    resume_at = len(loader) + len(loader) // 2
    (rest,) = _epochs(route, loader, range(1, 2), resume_at=resume_at)
    _close(loader)
    return {"resume_at": resume_at, "resume_continuation": rest}


def record(route: str) -> dict:
    return {**uninterrupted(route), **resumed(route)}


def _golden(route: str) -> dict:
    return json.loads(GOLDEN.read_text())[route]


@pytest.mark.parametrize("route", ROUTES)
def test_the_train_stream_equals_the_golden(route):
    assert record(route) == _golden(route)


@pytest.mark.parametrize("route", ROUTES)
def test_epoch_one_differs_from_epoch_zero_and_a_rerun_reproduces_both(route):
    first, again = uninterrupted(route), uninterrupted(route)
    assert first == again
    assert first["epoch0"] != first["epoch1"]
    assert len(first["epoch0"]) == len(first["epoch1"]) == first["batches_per_epoch"]
    if route == "plain":  # every subject exactly once per epoch, in a shuffled order
        for epoch in ("epoch0", "epoch1"):
            ids = [i for batch in first[epoch] for i in batch]
            assert sorted(ids) == list(range(N)) and ids != list(range(N))


@pytest.mark.parametrize("route", ROUTES)
def test_a_resume_in_epoch_one_continues_the_uninterrupted_stream(route):
    full, cut = uninterrupted(route), resumed(route)
    offset = cut["resume_at"] - full["batches_per_epoch"]
    assert 0 < offset < full["batches_per_epoch"]
    assert cut["resume_continuation"] == full["epoch1"][offset:]


@pytest.mark.parametrize("route", ROUTES)
def test_the_stream_does_not_depend_on_the_worker_thread_count(route):
    assert uninterrupted(route, workers=2) == uninterrupted(route, workers=0)


def _plant_epoch_seed_frozen(monkeypatch):
    iter_loader, subject_pass = (
        loader_module.SubjectsLoader.__iter__,
        queue_module.Queue._get_subjects_iterable,
    )

    def frozen_loader(self):
        self._plane_pass = 0
        return iter_loader(self)

    def frozen_pass(self, start=0):
        self.pass_index = -1
        return subject_pass(self, start)

    monkeypatch.setattr(loader_module.SubjectsLoader, "__iter__", frozen_loader)
    monkeypatch.setattr(queue_module.Queue, "_get_subjects_iterable", frozen_pass)


def _plant_shuffle_dropped(monkeypatch):
    monkeypatch.setattr(loader_module.draws, "permutation", lambda *a, **k: list(range(a[2])))
    init = queue_module.Queue.__init__

    def unshuffled(self, *a, **k):
        init(self, *a, **{**k, "shuffle_subjects": False, "shuffle_patches": False})

    monkeypatch.setattr(queue_module.Queue, "__init__", unshuffled)


def _plant_resume_from_epoch_zero(monkeypatch):
    monkeypatch.setattr(
        loader_module.SubjectsLoader,
        "set_epoch",
        lambda self, epoch: setattr(self, "_plane_pass", 0),
    )
    monkeypatch.setattr(queue_module.Queue, "advance_patches", lambda self, patches: None)


#: plant -> (what it breaks, the golden key it must move)
PLANTS = {
    _plant_epoch_seed_frozen: (uninterrupted, "epoch1"),
    _plant_shuffle_dropped: (uninterrupted, "epoch0"),
    _plant_resume_from_epoch_zero: (resumed, "resume_continuation"),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("plant", PLANTS, ids=lambda p: p.__name__.removeprefix("_plant_"))
def test_a_planted_stream_violation_turns_the_golden_red(route, plant, monkeypatch):
    run, key = PLANTS[plant]
    plant(monkeypatch)
    assert run(route)[key] != _golden(route)[key]


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    seeding._ACTIVE = SeedPlan.for_data(_settings())
    golden = {route: record(route) for route in ROUTES}
    GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
