"""Mixed epochs: the share of real batches, whose items they hold, ranks, resumes and markers."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.utils.data import Dataset

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.data_loader_builder import notify_epoch, wrap_with_distributed_sampler
from spectramr.data.plane.device_chain import served_batches
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.plane.mixed_loader import (
    REAL,
    SIMULATED,
    KindMixedLoader,
    MixedLoader,
    MixedPass,
    as_simulated_view,
)
from spectramr.data.resumable_sampler import skip_consumed_batches
from spectramr.pipelines.training.loop.device_feed import open_feed
from tests.unit.data.plane._cases import plane

PLAN = SeedPlan(master=7)


class _Scans(Dataset):
    """Item ``i`` is a 2-coil scan filled with ``i``; a real one is stacked and has no lesion mask."""

    def __init__(self, n: int, real: bool, size: int = 4) -> None:
        self.n, self.real, self.size = n, real, size

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict:
        k = torch.full((2, self.size, self.size), complex(index, 1.0))
        if self.real:
            k = as_interleaved(k[None])[0]
        item = {"input": k, "target": k, "name": index}
        return item if self.real else {**item, "lesion_mask": torch.ones(1, self.size, self.size)}


def _collate(items):
    return {
        k: torch.stack([x[k] for x in items]) if torch.is_tensor(items[0][k])
        else [x[k] for x in items]
        for k in items[0]
    }  # fmt: skip


def _side(n: int, *, real: bool, workers: int = 0, size: int = 4) -> SubjectsLoader:
    loader = SubjectsLoader(
        _Scans(n, real, size), collate_fn=_collate, batch_size=2, shuffle=True, num_workers=workers
    )
    loader.draw_role = "train"
    return loader


def _mixed(share: float = 0.5, n_real: int = 10, workers: int = 0, n_sim: int = 16) -> Any:
    sides = (_side(n_sim, real=False, workers=workers), _side(n_real, real=True, workers=workers))
    return MixedLoader(*sides, share, PLAN)


def _served(loader: Any, epoch: int) -> list[tuple[str, tuple[int, ...]]]:
    notify_epoch(loader, epoch)
    return [(b["data_side"], tuple(b["name"])) for b in loader]


@pytest.fixture(autouse=True)
def _seeded():
    with plane.draw_scope("loader", seed=7):
        yield


@pytest.mark.parametrize(("share", "real"), [(0.01, 1), (0.2, 2), (0.5, 8), (0.8, 32)])
def test_an_epoch_is_one_simulated_epoch_and_its_share_of_real_batches(share, real):
    loader = _mixed(share)
    served = _served(loader, 0)
    assert len(served) == len(loader) == 8 + real
    names = [i for side, batch in served if side == SIMULATED for i in batch]
    assert sorted(names) == list(range(16))
    assert loader.stamp()["realised_real_share"] == real / (8 + real)
    assert loader.stamp()["batches_per_epoch"] == {SIMULATED: 8, REAL: real}


def test_real_passes_go_on_from_one_mixed_epoch_to_the_next():
    loader = _mixed(0.5, n_real=22)  # 11 real batches a pass, 8 an epoch
    real = [batch for e in range(11) for side, batch in _served(loader, e) if side == REAL]
    alone = _side(22, real=True)
    passes = []
    for number in range(8):
        alone.set_epoch(number)
        passes += [tuple(b["name"]) for b in alone]
    assert real == passes


def test_the_order_is_drawn_from_the_seed_plan_for_each_epoch():
    loader = _mixed()
    orders = [loader.order(e) for e in range(4)]
    assert orders == [_mixed().order(e) for e in range(4)]
    assert len({tuple(o) for o in orders}) == 4
    other = MixedLoader(loader.simulated, loader.real, 0.5, SeedPlan(master=8))
    assert other.order(0) != orders[0]


def test_the_batches_do_not_depend_on_the_number_of_workers():
    assert [_served(_mixed(workers=3), e) for e in (0, 5)] == [_served(_mixed(), e) for e in (0, 5)]


@pytest.mark.parametrize("gone", [0, 1, 7, 15, 16])
def test_a_resume_serves_the_rest_of_the_epoch(gone):
    whole, loader = _served(_mixed(), 3), _mixed()
    notify_epoch(loader, 3)
    assert skip_consumed_batches(loader, gone)
    assert [(b["data_side"], tuple(b["name"])) for b in loader] == whole[gone:]
    assert _served(loader, 4) == _served(_mixed(), 4)


def test_ranks_serve_the_same_side_at_each_step_and_different_scans():
    one = _served(_mixed(n_real=16), 2)
    ranks = [
        _served(wrap_with_distributed_sampler(_mixed(n_real=16), num_replicas=2, rank=r, seed=0), 2)
        for r in range(2)
    ]
    assert [s for s, _ in ranks[0]] == [s for s, _ in ranks[1]]
    assert len(ranks[0]) == len(one) // 2
    for side in (SIMULATED, REAL):
        mine, theirs = ({i for s, b in r if s == side for i in b} for r in ranks)
        assert not mine & theirs
        assert mine | theirs == {i for s, b in one if s == side for i in b}


def test_a_batch_says_its_side_and_which_answers_it_has():
    for batch in _mixed():
        simulated = batch["data_side"] == SIMULATED
        assert batch["available"] == {"lesion_mask": simulated}
        assert ("lesion_mask" in batch) == simulated  # absent, never filled with zeros
        assert batch["input"].dtype == torch.complex64 and batch["input"].shape == (2, 2, 4, 4)
        assert [int(v) for v in batch["target"][:, 0, 0, 0].real] == batch["name"]


def test_the_feed_serves_what_iterating_serves_and_closes_both_sides():
    loader = _mixed()
    want = _served(loader, 1)
    notify_epoch(loader, 1)
    opened = served_batches(loader)
    assert isinstance(opened, MixedPass)
    feed = open_feed(opened, "cpu", 0)
    first = list(itertools.islice(feed, 3))
    assert [(b["data_side"], tuple(b["name"])) for b in first] == want[:3]
    cast(Any, feed).close()
    assert all(next(side, None) is None for side in opened.sides.values())


def test_sides_of_different_matrices_are_refused():
    loader = MixedLoader(_side(8, real=False), _side(8, real=True, size=6), 0.5, PLAN)
    with pytest.raises(ValueError, match="Give both sides one matrix and coil count"):
        list(loader)


def test_a_side_whose_batches_cannot_be_counted_is_refused():
    side, odd = _side(8, real=False), _side(8, real=True)
    cast(Any, odd.dataset)._plane_pops_patches = True
    with pytest.raises(ValueError, match=r"real side of data\.mixed must serve whole items"):
        MixedLoader(side, odd, 0.5, PLAN)
    empty = SubjectsLoader(_Scans(1, True), collate_fn=_collate, batch_size=2, drop_last=True)
    with pytest.raises(ValueError, match="serves no batch"):
        MixedLoader(side, empty, 0.5, PLAN)
    one = SubjectsLoader(_Scans(4, True), collate_fn=_collate, batch_size=1)
    with pytest.raises(ValueError, match="batch sizes 2 and 1 differ"):
        MixedLoader(side, one, 0.5, PLAN)
    with pytest.raises(ValueError, match="cannot skip"):
        _mixed().skip_next_batches(17)


def test_a_held_out_real_batch_is_marked_as_a_training_one() -> None:
    loader = _mixed()
    item = _collate([_Scans(2, real=True)[0], _Scans(2, real=True)[1]])
    batch = loader.mark_real(item)
    assert batch["data_side"] == REAL and batch["available"] == {"lesion_mask": False}
    assert batch["input"].is_complex() and batch["input"].shape == (2, 2, 4, 4)


def test_a_session_set_is_told_the_pass_its_batches_belong_to() -> None:
    loader, told = _mixed(), []
    loader.real.dataset.set_pass = told.append
    for epoch in (0, 1):
        _served(loader, epoch)
    # Passes of the real loader, which is shorter than an epoch's share: counted on, not restarted.
    assert told == sorted(told) and told[0] == 0 and told[-1] >= 1


class _Items(Dataset):
    """An item of kind ``item``: two contrasts, and neighbour slices if it is a stack."""

    def __init__(self, item: str, n: int) -> None:
        self.config, self.n = SimpleNamespace(item=item, neighbor_slices=1), n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> dict:
        images = torch.full((2, 4, 4), float(index + 1))
        item = {"input": images, "target": images, "observed_contrasts": images, "name": index}
        if self.config.item == "stack":
            item["neighbor_contrasts"] = torch.ones(4, 4, 4)
        return item


def _kinds() -> KindMixedLoader:
    sides = []
    for kind, n in (("stack", 8), ("session", 6)):
        side = SubjectsLoader(_Items(kind, n), collate_fn=_collate, batch_size=2, shuffle=True)
        side.draw_role = "train"
        sides.append(side)
    return KindMixedLoader(*sides, 0.5, PLAN)


def test_a_session_batch_beside_stacks_has_zero_neighbours_and_its_real_images():
    loader: Any = _kinds()
    notify_epoch(loader, 0)
    batches = list(loader)
    assert sorted(b["data_side"] for b in batches) == ["session"] * 4 + ["stack"] * 4
    for batch in batches:
        assert batch["neighbor_contrasts"].shape == (2, 4, 4, 4)
        assert batch["neighbor_contrasts"].any() == (batch["data_side"] == "stack")
        assert batch["input"].dtype == torch.float32 and batch["input"].shape == (2, 2, 4, 4)
    assert loader.stamp()["batches_per_epoch"] == {"stack": 4, "session": 4}
    assert type(loader.sharded(0, 2, pad=True)) is KindMixedLoader


def test_the_epoch_line_names_the_two_kinds(caplog):
    loader = _kinds()
    with caplog.at_level("INFO", logger="spectramr.data.plane.mixed_loader"):
        list(loader)
    assert "4 stack and 4 session batches left" in caplog.text


def test_the_second_kind_draws_new_items_each_epoch():
    from spectramr.data.plane.datasets._scanner_twin_drawn import ScannerTwinDrawnDataset

    served = []

    class _Drawn(ScannerTwinDrawnDataset):
        def __init__(self) -> None:
            self._epoch = torch.zeros((1,), dtype=torch.int64)
            self.config = SimpleNamespace(epoch_items=4)

        def __getitem__(self, index):
            served.append((int(self._epoch[0]), index))
            return {"input": torch.zeros(1, 2, 2), "target": torch.zeros(1, 2, 2)}

    loader = _mixed(share=0.5, n_real=4)
    loader.real = SubjectsLoader(_Drawn(), batch_size=4, shuffle=True, collate_fn=_collate_plain)
    loader.batches["real"] = 1
    for epoch in range(3):
        for _ in loader._real(iter, epoch, 1):
            pass
    assert {epoch for epoch, _ in served} == {0, 1, 2}


def _collate_plain(items):
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


def test_a_slice_of_a_ras_volume_is_turned_to_the_simulated_view():
    slab = torch.zeros(1, 1, 4, 6, 1)  # [x to the right, y to the front]
    slab[0, 0, 3, 5] = 1.0  # right, front
    turned = as_simulated_view(slab)
    assert turned.shape == (1, 1, 6, 4) and turned[0, 0, 0, 3] == 1.0
    with pytest.raises(ValueError, match="a slice of a pair is"):
        as_simulated_view(torch.zeros(4, 6))


def test_only_the_real_side_is_turned():
    sides = (_side(4, real=False), _side(4, real=True))
    loader = MixedLoader(*sides, 0.5, PLAN, coils=False, ras_images=True)
    image = torch.arange(16.0).reshape(1, 1, 4, 4)
    batch = {"input": image, "target": image}
    assert torch.equal(loader.mark_real(batch)["input"], as_simulated_view(image))
    assert torch.equal(loader._marked(SIMULATED, batch)["input"], image)
    assert loader.sharded(0, 1, pad=True)._ras_images


def test_simulated_inputs_reach_training_batches_only_and_survive_a_resume():
    class _Step:
        def __call__(self, batch, number):
            return {**batch, "number": number}

    def numbers(loader):
        return [b["number"] for b in loader if b["data_side"] == REAL]

    def loader():
        sides = (_side(8, real=False), _side(6, real=True))
        return MixedLoader(*sides, 0.5, PLAN, simulated_input=cast("Any", _Step()))

    whole = loader()
    assert numbers(whole) == [0, 1, 2, 3] and numbers(whole) == [4, 5, 6, 7]
    assert "number" not in whole.mark_real(next(iter(_side(2, real=True))))
    resumed = loader()
    resumed.skip_next_batches(5)
    left = whole.order(0)[5:].count(REAL)
    assert numbers(resumed) == [0, 1, 2, 3][4 - left :]
