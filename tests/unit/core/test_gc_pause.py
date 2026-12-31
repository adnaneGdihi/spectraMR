"""``gc_paused`` restores the collector state it found."""

from __future__ import annotations

import gc

import pytest

from spectramr.core.gc_pause import gc_paused


@pytest.mark.parametrize("enabled", [True, False])
def test_state_is_restored_after_an_error(enabled: bool) -> None:
    before = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError), gc_paused():
            assert not gc.isenabled()
            raise RuntimeError
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if before else gc.disable)()
