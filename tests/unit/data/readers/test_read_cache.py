"""``data.caching`` for the Rust readers: schema, resolution, worker init and the production path.

Tests that need a configured cache run it in a DataLoader worker or a fresh interpreter: the
first ``reader_cache_configure`` of a process wins, and this process must stay uncached.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import CachingPolicy
from spectramr.data.readers import read_cache
from spectramr.data.readers.read_cache import (
    ReaderCachePolicy,
    apply_reader_cache,
    resolve_reader_cache,
)

pytestmark = pytest.mark.unit


def test_the_default_is_off_with_a_512_mib_budget() -> None:
    c = CachingPolicy()
    assert (c.strategy, c.ram_budget_mb) == ("none", 512)
    assert not resolve_reader_cache(c).enabled


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({"strategy": "disk"}, "not implemented"),
        ({"strategy": "memory"}, "strategy"),
        ({"strategy": "ram", "ram_budget_mb": 0}, "greater than or equal to 1"),
        ({"ram_budget_mb": 64}, "only under strategy: ram"),
        ({"max_over_read_factor": 0.5}, "greater than or equal to 1"),
        ({"max_over_read_factor": float("inf")}, "finite"),
    ],
)
def test_the_schema_raises_on_what_cannot_run(block: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        CachingPolicy(**block)


def test_the_chunk_budget_is_the_one_the_rust_readers_apply(monkeypatch) -> None:
    monkeypatch.setattr(read_cache.native_extension, "extension_for", lambda *a: None)
    assert read_cache.chunk_budget_bytes(CachingPolicy()) == 512 << 20
    assert read_cache.chunk_budget_bytes(CachingPolicy(strategy="none")) == 0
    ram = CachingPolicy(strategy="ram", ram_budget_mb=2048)
    assert read_cache.chunk_budget_bytes(ram) == 2048 << 20
    assert read_cache.chunk_budget_bytes(ram, plane=True) == 2048 << 20
    assert CachingPolicy().max_over_read_factor == 2.0


def test_an_unknown_strategy_raises() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        resolve_reader_cache(SimpleNamespace(strategy="memory", ram_budget_mb=1))


def test_the_stamp_says_what_was_applied(monkeypatch) -> None:
    budgets: list[int] = []
    fake = SimpleNamespace(reader_cache_configure=budgets.append)
    monkeypatch.setattr(read_cache.native_extension, "extension_for", lambda *a: fake)
    stamp = apply_reader_cache(CachingPolicy(strategy="ram", ram_budget_mb=32), num_workers=3)
    assert budgets == [32 << 20]
    assert stamp["applied"] and stamp["scope"] == "per_process"
    assert (stamp["reader"], stamp["workers"]) == ("native", "processes")
    assert (stamp["ram_budget_mb"], stamp["total_bound_mb"]) == (32, 4 * 32)
    assert stamp["equivalence_to_uncached"] == "bitwise" and stamp["kept_across_epochs"]
    off: list[int] = []
    monkeypatch.setattr(
        read_cache.native_extension,
        "spectramr_io",
        SimpleNamespace(reader_cache_configure=off.append),
    )
    assert apply_reader_cache(CachingPolicy(strategy="none"), num_workers=3) == {
        "strategy": "none",
        "applied": False,
    }
    assert off == [0], "an explicit none turns the readers' default off"
    auto = apply_reader_cache(CachingPolicy(), num_workers=3)
    assert off == [0] and budgets == [32 << 20], "the default configures nothing"
    assert (auto["strategy"], auto["applied"]) == ("auto", "per_file")
    assert auto["chunked_compressed_hdf5"] == {"cached": True, "ram_budget_mb": 512}
    assert auto["nifti_gz_slices"] == {"cached": True, "ram_budget_mb": 512}
    assert not auto["contiguous_hdf5"]["cached"]
    assert not auto["nifti_gz_whole_and_volume_bodies"]["cached"]


def test_the_plane_shares_one_cache_between_its_threads(monkeypatch) -> None:
    budgets: list[int] = []
    fake = SimpleNamespace(reader_cache_configure=budgets.append)
    monkeypatch.setattr(read_cache.native_extension, "extension_for", lambda *a: fake)
    ram = CachingPolicy(strategy="ram", ram_budget_mb=32)
    stamp = apply_reader_cache(ram, num_workers=3, plane=True)
    assert budgets == [32 << 20]
    assert (stamp["reader"], stamp["workers"]) == ("native", "threads")
    assert stamp["total_bound_mb"] == 32, "the plane's threads share one process's cache"
    auto = apply_reader_cache(CachingPolicy(), num_workers=3, plane=True)
    assert auto["chunked_compressed_hdf5"]["cached"] and auto["total_bound_mb"] == 512


def test_a_process_without_logging_reports_its_budget_on_stderr_once(monkeypatch, capsys) -> None:
    # A process may have no logging handlers; the line must still reach the job's log.
    fake = SimpleNamespace(reader_cache_configure=lambda b: None)
    monkeypatch.setattr(read_cache.native_extension, "extension_for", lambda *a: fake)
    monkeypatch.setattr(read_cache.logger, "hasHandlers", lambda: False)
    monkeypatch.setattr(read_cache, "_configured_pid", None)
    for _ in range(2):
        read_cache.configure_reader_cache(ReaderCachePolicy("ram", 2))
    assert capsys.readouterr().err.count("[reader-cache] pid") == 1


def _native():
    return pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")


_NIFTI_ROUTE = textwrap.dedent(
    """
    import gzip, json, sys
    import numpy as np, spectramr_io
    from spectramr.data.io_strategies import NiftiStrategy
    from spectramr.data.readers.read_cache import (
        ReaderCachePolicy, configure_reader_cache, reader_cache_stats,
    )

    path = sys.argv[1]
    vol = np.arange(8 * 9 * 5, dtype=np.int16).reshape(8, 9, 5)
    spectramr_io.write_nifti(path, vol, np.eye(4), gzip_level=6)
    configure_reader_cache(ReaderCachePolicy("ram", 4))
    loads = [NiftiStrategy().load(path)["data"] for _ in range(2)]
    loads.append(NiftiStrategy().load(path, {"slice_index": 2})["data"])
    same = bool((loads[0] == loads[1]).all())
    print(json.dumps({"same": same, "stats": reader_cache_stats()}))
    """
)


def test_the_production_nifti_route_hits_the_cache(tmp_path) -> None:
    """``NiftiStrategy.load``, the one production caller of ``read()``, reaches the cache."""
    _native()
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-c", _NIFTI_ROUTE, str(tmp_path / "v.nii.gz")],
        capture_output=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()[-3000:]
    got = json.loads(proc.stdout.decode().strip().splitlines()[-1])
    assert got["same"]
    assert (got["stats"]["inserts"], got["stats"]["hits"]) == (1, 2)


def test_a_stale_build_without_the_cache_functions_raises_when_ram_is_selected(monkeypatch):
    from spectramr.core import native_extension

    monkeypatch.setattr(native_extension, "spectramr_io", SimpleNamespace())
    ram = SimpleNamespace(strategy="ram", ram_budget_mb=8)
    with pytest.raises(ImportError, match="reader_cache_configure"):
        resolve_reader_cache(ram)
    assert not resolve_reader_cache(SimpleNamespace(strategy="none", ram_budget_mb=8)).enabled


def _spy_extension(monkeypatch) -> list[tuple]:
    calls: list[tuple] = []
    fake = SimpleNamespace(
        __name__="fake_io",
        reader_cache_configure=lambda b: calls.append(("blocks", b)),
        reader_cache_configure_items=lambda b, p: calls.append(("items", b, p)),
        reader_cache_configure_device_items=lambda b: calls.append(("device_items", b)),
        reader_cache_configure_readahead=lambda n: calls.append(("readahead", n)),
        reader_cache_configure_memo=lambda b: calls.append(("headers", b)),
    )
    monkeypatch.setattr(read_cache.native_extension, "spectramr_io", fake)
    return calls


def test_declared_item_knobs_reach_the_extension_through_the_build_and_are_stamped(monkeypatch) -> None:
    calls = _spy_extension(monkeypatch)
    caching = CachingPolicy(
        item_budget_mb=64, item_policy="lru", device_item_budget_mb=8, readahead_batches=3
    )
    stamp = apply_reader_cache(caching, num_workers=2, plane=True)
    assert calls == [("items", 64 << 20, "lru"), ("device_items", 8 << 20), ("readahead", 3)]
    assert stamp["strategy"] == "auto"  # the block cache is left to the readers
    assert stamp["item_tier"] == {
        "item_budget_mb": 64,
        "item_policy": "lru",
        "device_item_budget_mb": 8,
        "readahead_batches": 3,
    }


def test_a_declared_header_budget_reaches_the_extension_and_is_stamped(monkeypatch) -> None:
    calls = _spy_extension(monkeypatch)
    stamp = apply_reader_cache(CachingPolicy(header_budget_mb=256), num_workers=2, plane=True)
    assert calls == [("headers", 256 << 20)] and stamp["header_budget_mb"] == 256
    assert "header_budget_mb" not in apply_reader_cache(CachingPolicy(), 2, plane=True)
    assert len(calls) == 1
    with pytest.raises(ValidationError, match="header_budget_mb"):
        CachingPolicy(header_budget_mb=-1)


def test_a_build_without_the_header_budget_is_refused_by_the_knob_that_needs_it(monkeypatch) -> None:
    monkeypatch.setattr(read_cache.native_extension, "spectramr_io", SimpleNamespace(__name__="io"))
    with pytest.raises(ImportError, match="reader_cache_configure_memo"):
        resolve_reader_cache(CachingPolicy(header_budget_mb=8))


def test_an_undeclared_item_tier_calls_nothing(monkeypatch) -> None:
    calls = _spy_extension(monkeypatch)
    stamp = apply_reader_cache(CachingPolicy(), num_workers=0, plane=True)
    assert "item_tier" not in stamp and not [c for c in calls if c[0] != "blocks"]


def test_an_unknown_item_policy_raises() -> None:
    with pytest.raises(ValidationError, match="item_policy"):
        CachingPolicy(item_policy="fifo")
    with pytest.raises(ValueError, match="item_policy"):
        resolve_reader_cache(SimpleNamespace(strategy="none", model_fields_set={"item_policy"}, item_policy="fifo"))
