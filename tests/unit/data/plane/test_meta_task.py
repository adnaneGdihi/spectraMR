"""``MetaTaskDataset`` against ``MetaLearningDataset`` (``data/datasets/meta_learning_dataset.py``).

Parity: the owner draws with ``random.choice`` and ``random.sample``, the plane from a keyed
stream, so the draws are injected into both sides and the tensors compared on 2-D inputs
(``D = 1``, one channel), where the owner's (W, D) and the plane's (H, W) masking agree on the
(H, W) plane: ``task_target`` byte-equal, ``task_input`` within float32 FFT rounding (2e-6).
Also the flat item and batch, the draw keying, the director route and its refusals."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

from spectramr.data.plane import director_build
from spectramr.data.plane import meta_task as M
from spectramr.data.plane_spec.errors import PlaneRefused
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T

owner_mod = twin(__name__, "spectramr.data.datasets.meta_learning_dataset")

H, W, N = 32, 24, 6


def _images(n=N, h=H, w=W):
    g = torch.Generator().manual_seed(3)
    return [torch.rand(1, h, w, 1, generator=g) for _ in range(n)]


def _base(n=N, h=H, w=W):
    subjects = [build(T, {"target": ("scalar", x)}) for x in _images(n, h, w)]
    return T.SubjectsDataset(subjects)


def _dataset(base=None, **kw):
    options = {"support_size": 2, "query_size": 2, "tasks_per_epoch": 5} | kw
    return M.MetaTaskDataset(base or _base(), **options)


class _OwnerBase(Dataset):
    def __len__(self):
        return N

    def __getitem__(self, i):
        return {"target": _images()[i][..., 0]}


@pytest.mark.parametrize("acceleration", [2.0, 4.0, 8.0, 16.0, 64.0])
def test_given_the_owners_draws_the_task_is_the_owners(monkeypatch, acceleration):
    support, query = [4, 1], [0, 5]
    monkeypatch.setattr(
        owner_mod,
        "random",
        SimpleNamespace(choice=lambda _s: acceleration, sample=lambda _r, _k: support + query),
    )
    want = owner_mod.MetaLearningDataset(
        _OwnerBase(),
        {"acceleration_factors": [acceleration]},
        support_size=2,
        query_size=2,
        tasks_per_epoch=5,
    )[0]
    ds = _dataset(task_params={"acceleration_factors": [acceleration]})
    monkeypatch.setattr(ds, "_draw", lambda: (acceleration, support, query))
    with T.draw_scope(0, seed=1):
        got = ds[0]
    for side in ("support", "query"):
        x, y = want[side]
        assert torch.equal(got[f"{side}_target"][..., 0], y), side
        err = (got[f"{side}_input"][..., 0] - x).abs().max()
        assert err < 2e-6, (side, acceleration, err)
    assert want["task_params"] == {"acceleration": acceleration}
    assert got["acceleration"].item() == acceleration


def test_without_factors_the_input_is_the_target_and_no_acceleration_is_stamped():
    with T.draw_scope(0, seed=1):
        item = _dataset()[0]
    assert torch.equal(item["support_input"], item["support_target"])
    assert "acceleration" not in item


def test_a_batch_stacks_tasks_into_the_flat_keys():
    from torch.utils.data import default_collate

    ds = _dataset(task_params={"acceleration_factors": [2, 4, 8]})
    loader = T.SubjectsLoader(ds, batch_size=3, collate_fn=default_collate)
    with T.draw_scope("run", seed=11):
        batch = next(iter(loader))
    assert set(batch) == {
        "support_input",
        "support_target",
        "query_input",
        "query_target",
        "acceleration",
    }
    assert batch["support_input"].shape == (3, 2, 1, H, W, 1)
    assert batch["acceleration"].shape == (3,) and set(batch["acceleration"].tolist()) <= {2, 4, 8}


def _draw(ds, index, pass_index, seed):
    with T.draw_scope(index, pass_index=pass_index, seed=seed):
        return ds._draw()


def test_a_task_is_a_function_of_seed_task_and_pass_and_each_of_them_changes_it():
    ds = _dataset(support_size=3, query_size=3, task_params={"acceleration_factors": [2, 4, 8]})
    base = _draw(ds, 0, 0, 5)
    assert base == _draw(ds, 0, 0, 5)
    assert len(set(base[1] + base[2])) == 6
    for index, pass_index, seed in [(0, 1, 5), (1, 0, 5), (0, 0, 6)]:
        assert _draw(ds, index, pass_index, seed) != base, (index, pass_index, seed)


def test_a_task_without_a_draw_scope_raises_instead_of_drawing_unseeded():
    with pytest.raises(RuntimeError, match=r"no spectramr\.data\.plane\.draw_scope"):
        _dataset()._draw()


def test_every_base_item_is_reached_over_many_tasks():
    ds = _dataset(support_size=1, query_size=1)
    drawn = [_draw(ds, i, 0, 9) for i in range(60)]
    assert {j for _, s, q in drawn for j in s + q} == set(range(N))


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"support_size": 0}, "support_size must be an int >= 1"),
        ({"query_size": -1}, "query_size must be an int >= 1"),
        ({"tasks_per_epoch": 0}, "tasks_per_epoch must be an int >= 1"),
        ({"support_size": True}, "support_size must be an int"),
        ({"query_size": 1.5}, "query_size must be an int"),
        ({"task_params": {"acceleration_factors": [2, float("nan")]}}, "must be finite"),
        ({"task_params": {"acceleration_factors": ["4"]}}, "takes numbers"),
        ({"task_params": {"acceleration_factors": [True]}}, "takes numbers"),
        ({"task_params": {"acceleration_factor": [4]}}, "no key 'acceleration_factor'"),
        ({"support_size": 5, "query_size": 2}, "7 distinct base items, but the base dataset has 6"),
    ],
)
def test_a_bad_option_is_refused_by_name(kw, match):
    with pytest.raises((ValueError, TypeError), match=match):
        _dataset(**kw)


def test_a_task_index_past_the_epoch_is_an_index_error():
    with pytest.raises(IndexError), T.draw_scope(0, seed=1):
        _dataset()[5]


def test_the_provenance_states_the_options_the_mask_and_the_draw_key():
    stamp = _dataset(task_params={"acceleration_factors": [2, 4]}).provenance()
    assert stamp["options"] == {
        "support_size": 2,
        "query_size": 2,
        "tasks_per_epoch": 5,
        "acceleration_factors": [2, 4],
    }
    assert stamp["stage"]["mask"] == "linear" and stamp["stage"]["mask_axes"] == "(H, W)"
    assert stamp["stage"]["permutation_seed"] == 99999
    assert stamp["pass_index_in_key"] is True and "pass index" in stamp["draw"]


@dataclass(frozen=True)
class _Provenance:
    plane: dict


def _request(**meta):
    config = SimpleNamespace(
        meta_learning=SimpleNamespace(
            enabled=True, support_size=2, query_size=2, tasks_per_epoch=4,
            task_params={"acceleration_factors": [4]}, **meta,
        ),
        loader=SimpleNamespace(batch_size=2),
    )  # fmt: skip
    return SimpleNamespace(data_config=config, dataset=_base(), shuffle=False)


def test_the_director_route_builds_the_meta_loader_and_stamps_it(monkeypatch):
    plan = SimpleNamespace(train=SimpleNamespace(workers=0), pin_memory=False, prefetch_factor=2)
    monkeypatch.setattr(director_build, "_refuse_order_samplers", lambda _r: None)
    loader = director_build.build_plane_train_loader("plain", _request(), plan=plan)
    assert isinstance(loader.dataset, M.MetaTaskDataset) and loader.draw_role == "train"
    with T.draw_scope("run", seed=2):
        assert next(iter(loader))["support_input"].shape == (2, 2, 1, H, W, 1)
    window = {k: {"train": None} for k in ("prefetch_factor", "window", "window_unit")}
    stamped = director_build.stamp_train_loader(_Provenance({"loader": window}), loader)
    assert stamped.plane["meta_task"]["options"]["tasks_per_epoch"] == 4


def test_the_queue_route_is_refused_for_a_meta_arm():
    with pytest.raises(PlaneRefused) as err:
        director_build.build_plane_train_loader("queue", _request(), plan=None)
    assert (err.value.area, err.value.kind) == ("wrapper", "meta_learning")


def test_meta_learning_is_served_and_every_other_wrapper_is_still_refused():
    data = SimpleNamespace(
        multi_domain=None,
        sampling=SimpleNamespace(group_balanced=False),
        meta_learning=None,
        modes=SimpleNamespace(infer=None),
    )
    director_build.refuse_unserved(data, ("meta_learning",))
    with pytest.raises(PlaneRefused) as err:
        director_build.refuse_unserved(data, ("meta_learning", "no_such_wrapper"))
    assert err.value.kind == "no_such_wrapper"
