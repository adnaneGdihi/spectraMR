"""Planted violations: the check function the real suite uses turns red on each one.

Every stand-in wraps the production build and breaks exactly one thing, on a knob the
production path honors today, so the red cannot be a listed known violation.
"""

from __future__ import annotations

import functools

import pytest

from tests.contracts.loader_knobs.checks import check, check_knob
from tests.contracts.loader_knobs.harness import BUILDERS, Built
from tests.contracts.loader_knobs.knob_specs import KNOBS

_L = "data.loader."
_REAL = BUILDERS["production"]


def _knob(name: str, route: str):
    return next(k for k in KNOBS if k.name == name and k.route == route)


def _ignores(path: str):
    def build(overrides, **kw):
        return _REAL({k: v for k, v in overrides.items() if k != path}, **kw)

    return build


def _accepts_unknown_context(overrides, **kw):
    # The realistic fallback: an unrecognised start method quietly becomes the default.
    ok = {"fork", "forkserver", "spawn"}
    cleaned = {
        k: v
        for k, v in overrides.items()
        if not (k.endswith("multiprocessing_context") and v not in ok)
    }
    return _REAL(cleaned, **kw)


def _stamps_nothing(overrides, **kw):
    built = _REAL(overrides, **kw)
    return Built(built.observed, {})


PLANTS = [
    pytest.param(
        _ignores(_L + "prefetch_factor"),
        _knob(_L + "prefetch_factor", "dataloader"),
        "applied",
        id="ignores-prefetch_factor",
    ),
    pytest.param(
        _ignores("data.sampling.samples_per_volume"),
        _knob("data.sampling.samples_per_volume", "queue"),
        "applied",
        id="ignores-samples_per_volume",
    ),
    pytest.param(
        _accepts_unknown_context,
        _knob(_L + "multiprocessing_context", "dataloader"),
        "validated",
        id="accepts-unknown-context",
    ),
    pytest.param(
        _accepts_unknown_context,
        _knob(_L + "multiprocessing_context", "queue"),
        "validated",
        id="accepts-unknown-context-queue",
    ),
    pytest.param(
        _stamps_nothing,
        _knob(_L + "worker_timeout_s", "dataloader"),
        "stamped",
        id="stamps-nothing",
    ),
    pytest.param(
        _stamps_nothing,
        _knob("data.sampling.samples_per_volume", "queue"),
        "stamped",
        id="stamps-nothing-queue",
    ),
]


@pytest.mark.parametrize("stand_in, knob, kind", PLANTS)
def test_the_check_names_each_planted_violation(stand_in, knob, kind, tmp_path):
    found = check_knob(functools.partial(stand_in, workdir=tmp_path), knob)
    assert (knob.name, knob.route, kind) in found


@pytest.mark.parametrize("stand_in, knob, kind", PLANTS)
def test_the_same_knob_is_clean_on_the_production_build(stand_in, knob, kind, tmp_path):
    found = check_knob(functools.partial(_REAL, workdir=tmp_path), knob)
    assert (knob.name, knob.route, kind) not in found


def test_a_stand_in_that_crashes_is_not_a_pass(tmp_path):
    def broken(overrides, **kw):
        raise RuntimeError("stand-in crashed")

    with pytest.raises(RuntimeError):
        check(functools.partial(broken, workdir=tmp_path), [KNOBS[0]])
