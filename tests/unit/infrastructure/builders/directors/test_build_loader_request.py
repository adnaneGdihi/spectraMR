"""The train route chosen by ``train_route_and_request`` from the plain flag and the queue config."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from spectramr.data.builders.train_route import train_route
from spectramr.infrastructure.builders.directors import build_loader_request as blr
from spectramr.infrastructure.builders.directors.build_support import _Build


def _call(monkeypatch, *, plain: bool, sampler_type: str = "patch"):
    seen: list[str] = []

    def _queue(director, data_config):
        seen.append("queue")
        return SimpleNamespace(sampler_type=sampler_type)

    monkeypatch.setattr(blr, "resolve_queue_config", _queue)
    monkeypatch.setattr(blr, "_slice_records_fill_patch", lambda *a, **k: False)
    monkeypatch.setattr(blr.SeedPlan, "for_data", staticmethod(lambda cfg: None))
    plan = SimpleNamespace(
        plain_loader=plain,
        train=SimpleNamespace(workers=0),
        pin_memory=False,
        persistent_train=False,
        prefetch_factor=None,
        sampler_shuffle=True,
        volume_ordered=False,
    )
    build = cast(_Build, SimpleNamespace(config=object(), data_config=object(), plan=plan))
    director = SimpleNamespace(
        patch_plan=SimpleNamespace(loader_patch=None), group_sampler=None, _config=None
    )
    route, request = blr.train_route_and_request(director, build, object())
    return route, request, seen


def test_the_plain_route_never_resolves_a_queue_config(monkeypatch) -> None:
    route, request, seen = _call(monkeypatch, plain=True)
    assert seen == [] and request.queue_config is None
    assert route == train_route(plain_loader=True, full_slice=False)


@pytest.mark.parametrize(("sampler_type", "full"), [("full", True), ("patch", False)])
def test_the_queue_route_reads_the_sampler_type(monkeypatch, sampler_type, full) -> None:
    route, request, seen = _call(monkeypatch, plain=False, sampler_type=sampler_type)
    assert seen == ["queue"] and request.queue_config.sampler_type == sampler_type
    assert route == train_route(plain_loader=False, full_slice=full)
