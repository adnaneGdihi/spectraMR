"""``GroupBalancedSampler`` (SPEC-LIFECYCLE-001 F7, lane F D4).

Green: declarations, the reuse of ``SkipOnceMixin``, that the prototype is not wired, and an
AST guard (with its planted violation) that weight construction never syncs or decodes. The
guard is green, not an xfail: it passes on the stub body and must keep passing once the body
is written, so a strict xfail would report XPASS. Strict xfails: the sampler behaviour.
"""

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Sampler

from spectramr.config.schemas.enums import GroupAxis
from spectramr.core.seeding import SeedPlan
from spectramr.data import group_sampler
from spectramr.data.group_sampler import (
    GROUP_BALANCED_ROUTES,
    GroupBalancedSampler,
    GroupIndexed,
    inverse_frequency_weights,
    require_order_sampler_route,
)
from spectramr.data.resumable_sampler import SkipOnceMixin, skip_consumed_batches

AXES = (GroupAxis.VENDOR,)


class _Tagged:
    """A ``GroupIndexed`` whose items cannot be loaded: reading one is a decode."""

    def __init__(self, groups: list[int]) -> None:
        self._groups = torch.tensor(groups, dtype=torch.long)

    def __len__(self) -> int:
        return len(self._groups)

    def group_indices(self) -> torch.Tensor:
        return self._groups

    def __getitem__(self, i: int):
        raise AssertionError(f"the sampler decoded item {i} to learn its group")


def _ninety_ten() -> _Tagged:
    return _Tagged([0] * 90 + [1] * 10)


# --- declarations and placement (green) -----------------------------------------------------


def test_the_sampler_is_a_resumable_int_sampler():
    assert issubclass(GroupBalancedSampler, SkipOnceMixin)
    assert issubclass(GroupBalancedSampler, Sampler)
    assert GroupBalancedSampler.__mro__.index(SkipOnceMixin) < GroupBalancedSampler.__mro__.index(
        Sampler
    )


def test_the_queue_route_is_not_an_accepted_route():
    assert frozenset({"plain", "full_slice"}) == GROUP_BALANCED_ROUTES


def test_a_tagged_dataset_satisfies_the_accessor_protocol():
    assert isinstance(_ninety_ten(), GroupIndexed)
    assert not isinstance([1, 2, 3], GroupIndexed)


def test_required_axes_is_keyword_only_with_no_default():
    param = inspect.signature(GroupBalancedSampler.__init__).parameters["required_axes"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty


def test_the_sampler_is_reached_only_through_the_loader_owners():
    # Pinned "not wired" while a prototype; now the director route and the DDP rewrap reach it.
    src = Path(group_sampler.__file__).parents[1]
    hits = sorted(
        p.relative_to(src).as_posix()
        for p in src.rglob("*.py")
        if p.name != "group_sampler.py" and "group_sampler" in p.read_text(encoding="utf-8")
    )
    assert hits == [
        "core/seed_streams.py",
        "data/builders/data_loader_builder.py",
        "data/builders/group_sampler_builder.py",
        "data/builders/train_route.py",
        "data/splits/split_provenance.py",  # the ``group_sampler`` stamp's field name only
        "infrastructure/builders/directors/build_guard.py",
        "infrastructure/builders/directors/build_loader_request.py",
        "infrastructure/builders/directors/data_pipeline_director.py",
    ]


# --- AST guard on weight construction (green, with its plant) ------------------------------

_SYNC_ATTRS = frozenset({"item", "tolist", "numpy", "cpu"})
_DECODE_ATTRS = frozenset({"__getitem__"})


def _names_a_dataset(node: ast.AST) -> bool:
    """``dataset``, ``self.dataset``, ``self._dataset`` and the like."""
    if isinstance(node, ast.Name):
        return "dataset" in node.id
    return isinstance(node, ast.Attribute) and "dataset" in node.attr


def _sync_or_decode_calls(source: str, functions: frozenset[str]) -> list[str]:
    """Host syncs and item decodes inside ``functions``.

    A decode is a subscript of a dataset, ``.__getitem__``, iteration over a dataset
    (``for``, a comprehension) or ``list``/``tuple``/``iter`` of one.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef) or node.name not in functions:
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Attribute) and inner.attr in _SYNC_ATTRS | _DECODE_ATTRS:
                found.append(f"{node.name}: .{inner.attr}")
            if isinstance(inner, ast.Subscript) and _names_a_dataset(inner.value):
                found.append(f"{node.name}: dataset[...]")
            if isinstance(inner, ast.For | ast.comprehension) and _names_a_dataset(inner.iter):
                found.append(f"{node.name}: iterates a dataset")
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id in {"list", "tuple", "iter"}
                and any(_names_a_dataset(a) for a in inner.args)
            ):
                found.append(f"{node.name}: {inner.func.id}(dataset)")
    return found


_WEIGHT_FUNCTIONS = frozenset({"inverse_frequency_weights", "__init__"})


def test_weight_construction_never_syncs_or_decodes():
    source = Path(group_sampler.__file__).read_text(encoding="utf-8")
    assert _sync_or_decode_calls(source, _WEIGHT_FUNCTIONS) == []


@pytest.mark.parametrize(
    "planted",
    [
        "def inverse_frequency_weights(g):\n    return 1.0 / g.bincount().max().item()\n",
        "def inverse_frequency_weights(g):\n    return [1.0 / n for n in g.bincount().tolist()]\n",
        "def __init__(self, dataset):\n    self.g = [dataset[i]['group_index'] for i in range(len(dataset))]\n",
        "def __init__(self, dataset):\n    self.g = dataset.__getitem__(0)\n",
        "def __init__(self, dataset):\n    self.g = self.dataset[0]['group_index']\n",
        "def __init__(self, dataset):\n    self.g = self._dataset[0]\n",
        "def __init__(self, dataset):\n    for item in dataset:\n        pass\n",
        "def __init__(self, dataset):\n    self.items = list(self.dataset)\n",
        "def inverse_frequency_weights(g):\n    return g.bincount().cpu()\n",
        "def inverse_frequency_weights(g):\n    return g.bincount().numpy()\n",
    ],
)
def test_the_guard_turns_red_on_a_planted_sync_or_decode(planted):
    assert _sync_or_decode_calls(planted, _WEIGHT_FUNCTIONS) != []


# --- prototype behaviour (strict xfail) -----------------------------------------------------


def test_weights_are_inverse_to_group_size_and_sum_to_one():
    groups = torch.tensor([0] * 6 + [1] * 3 + [2] * 1)
    w = inverse_frequency_weights(groups)
    assert w.dtype.is_floating_point and w.shape == (10,)
    torch.testing.assert_close(w.sum(), torch.tensor(1.0, dtype=w.dtype))
    for g, n in ((0, 6), (1, 3), (2, 1)):
        torch.testing.assert_close(w[groups == g], torch.full((n,), 1.0 / (3 * n), dtype=w.dtype))


def test_an_out_of_vocabulary_item_raises_in_the_weights():
    with pytest.raises(ValueError, match="-1"):
        inverse_frequency_weights(torch.tensor([0, 1, -1]))


def test_an_out_of_vocabulary_item_raises_at_construction():
    with pytest.raises(ValueError, match="vocabulary"):
        GroupBalancedSampler(_Tagged([0, 0, 1, -1]), required_axes=AXES)


def test_empty_required_axes_raise():
    with pytest.raises(ValueError, match="required_axes"):
        GroupBalancedSampler(_ninety_ten(), required_axes=())


def test_construction_reads_the_accessor_and_decodes_nothing():
    sampler = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=3))
    assert len(sampler) == 100
    # A subset check: the plant compared sorted lists, which is lexicographic order.
    assert set(iter(sampler)) <= set(range(100))


def test_a_batch_mixes_groups():
    """Balanced draws over 90/10 groups: a batch of 8 is single-group with p ~ 0.8%."""
    dataset = _ninety_ten()
    sampler = GroupBalancedSampler(dataset, required_axes=AXES, plan=SeedPlan(master=0), num_samples=800)
    order = torch.tensor(list(iter(sampler)))
    batches = dataset.group_indices()[order].view(100, 8)
    mixed = (batches.min(dim=1).values != batches.max(dim=1).values).float().mean()
    assert mixed >= 0.9
    assert 0.4 <= (dataset.group_indices()[order] == 1).float().mean() <= 0.6


def test_the_order_is_a_function_of_seed_and_epoch():
    a = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=5))
    b = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=5))
    a.set_epoch(2)
    b.set_epoch(2)
    assert list(a) == list(b)
    b.set_epoch(3)
    assert list(a) != list(b)


def test_a_resume_continues_the_same_order_after_the_skip():
    full_sampler = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=7))
    full_sampler.set_epoch(4)
    full = list(full_sampler)
    resumed = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=7))
    resumed.set_epoch(4)
    assert skip_consumed_batches(SimpleNamespace(sampler=resumed, batch_size=8), 3) is True
    assert list(resumed) == full[24:]
    assert list(resumed) == full  # the skip applies to one epoch only


# --- data parallelism -----------------------------------------------------------------------


def test_shards_split_the_single_process_draw_by_stride():
    whole = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=2), num_samples=12)
    shards = [whole.sharded(r, 3) for r in range(3)]
    for s in (whole, *shards):
        s.set_epoch(1)
    orders = [list(s) for s in shards]
    assert [len(s) for s in shards] == [4, 4, 4]
    assert [i for row in zip(*orders, strict=True) for i in row] == list(whole)


def test_uneven_shards_pad_to_equal_length():
    whole = GroupBalancedSampler(_ninety_ten(), required_axes=AXES, plan=SeedPlan(master=2), num_samples=10)
    assert [len(whole.sharded(r, 4)) for r in range(4)] == [3, 3, 3, 3]


def test_a_rank_outside_the_group_raises():
    with pytest.raises(ValueError, match="rank 2"):
        GroupBalancedSampler(_ninety_ten(), required_axes=AXES).sharded(2, 2)


def test_the_queue_route_is_refused_naming_the_knob():
    with pytest.raises(ValueError, match=re.escape("data.sampling.group_balanced")):
        require_order_sampler_route("queue")


def test_the_plain_and_full_slice_routes_are_accepted():
    for route in sorted(GROUP_BALANCED_ROUTES):
        assert require_order_sampler_route(route) is None  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        require_order_sampler_route("queue")
