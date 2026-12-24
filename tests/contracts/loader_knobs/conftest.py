"""``build`` is the one seam: point BUILDERS at the new layer to run the same suite against it."""

from __future__ import annotations

import functools

import pytest

from tests.contracts.loader_knobs.harness import BUILDERS


@pytest.fixture(params=sorted(BUILDERS))
def build(request, tmp_path):
    return functools.partial(BUILDERS[request.param], workdir=tmp_path)
