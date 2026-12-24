"""Every loader and queue knob is read, validated and stamped by the layer that builds loaders.

``_known_unread.json`` lists today's violations: the suite stays green on them, a new one
fails, and a listed one that is fixed must be removed.
"""

from __future__ import annotations

import pytest

from tests.contracts.loader_knobs.checks import check_knob, known_unread
from tests.contracts.loader_knobs.knob_specs import KNOBS

_KNOWN = known_unread()


@pytest.mark.parametrize("knob", KNOBS, ids=lambda k: k.id)
def test_knob_is_applied_validated_and_stamped(build, knob):
    got = set(check_knob(build, knob))
    listed = {key for key in _KNOWN if key[:2] == (knob.name, knob.route)}
    assert got - listed == set(), f"new violation: {sorted(got - listed)}"
    assert listed - got == set(), f"fixed, remove from _known_unread.json: {sorted(listed - got)}"
