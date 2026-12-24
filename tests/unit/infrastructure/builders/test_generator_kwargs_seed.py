"""``inject_mask_seed`` forwards the ``mask`` stream unless an alias or ``run.seeds.mask`` pins it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.builders.generator_kwargs_seed import inject_mask_seed


class _Seeded:
    mask_seed_kwarg = "seed"


class _Plain:
    pass


def _config(seed=7, **seeds):
    return SimpleNamespace(run=SimpleNamespace(seed=seed, seeds=RunSeedsSchema(**seeds)))


def _inject(config, mask_seed=None, kwargs=None):
    kwargs = {"acceleration_config": SimpleNamespace(mask_seed=mask_seed), **(kwargs or {})}
    owners: dict = {}
    inject_mask_seed(config, kwargs, _Seeded, owners)
    return kwargs, owners


def test_an_undeclared_mask_seed_comes_from_the_mask_stream():
    kwargs, owners = _inject(_config())
    assert kwargs["seed"] == SeedPlan(master=7).stream(SeedStream.MASK, "cascade") % 2**32
    assert kwargs["seed"] == 49218011
    assert owners["seed"] == "run.seed (stream mask)"


def test_the_stream_follows_run_seed_and_run_seeds_mask():
    base = _inject(_config(seed=7))[0]["seed"]
    assert _inject(_config(seed=8))[0]["seed"] != base
    pinned = _inject(_config(seed=7, mask=5))[0]["seed"]
    assert pinned != base
    assert pinned == _inject(_config(seed=9, mask=5))[0]["seed"]


@pytest.mark.parametrize("where", ["mask_seed", "kwargs"])
def test_a_declared_alias_is_kept(where):
    kwargs, _ = _inject(
        _config(),
        mask_seed=42 if where == "mask_seed" else None,
        kwargs={"seed": 11} if where == "kwargs" else None,
    )
    assert kwargs.get("seed") == (None if where == "mask_seed" else 11)


def test_an_alias_beside_run_seeds_mask_is_refused():
    with pytest.raises(ValueError, match=r"run\.seeds\.mask"):
        _inject(_config(mask=5), mask_seed=42)


def test_nothing_is_set_for_a_generator_without_the_seed_kwarg_or_without_the_block():
    config, kwargs = _config(), {"acceleration_config": SimpleNamespace(mask_seed=None)}
    inject_mask_seed(config, kwargs, _Plain, {})
    assert "seed" not in kwargs
    bare: dict = {}
    inject_mask_seed(config, bare, _Seeded, {})
    assert bare == {}
