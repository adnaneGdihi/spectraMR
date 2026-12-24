"""A minimal valid schema-2 manifest for tests that write a RunState by hand."""

from __future__ import annotations

from typing import Any


def stub_manifest(**run: Any) -> dict[str, Any]:
    return {
        "run": {
            "config_fingerprint": "cafe",
            "git_sha": "a" * 40,
            "git_dirty": False,
            "seed": 0,
            "run_id": "r1",
            "library_versions": {"torch": "2"},
            **run,
        },
        "data": {
            "split_hashes": {"*": "declared-none"},
            "split_identity": "declared-none",
            "prior_hash": "declared-none",
            "normalization": {},
            "complex_convention": "unannotated",
        },
    }
