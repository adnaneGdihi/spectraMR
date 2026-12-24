"""Validation of the declared worker knobs and what the resolver stamps."""

import pytest

from spectramr.config.schemas.data import DataLoaderConfigSchema
from spectramr.core.dataloader_workers import (
    DEFAULT_MULTIPROCESSING_CONTEXT,
    DEFAULT_WORKER_TIMEOUT_S,
    resolve_worker_options,
)


class TestKnobs:
    def test_schema_defaults_are_forkserver_and_half_an_hour(self):
        loader = DataLoaderConfigSchema()
        assert loader.multiprocessing_context == "forkserver"
        assert loader.worker_timeout_s == 1800.0
        assert DEFAULT_MULTIPROCESSING_CONTEXT == "forkserver"
        assert DEFAULT_WORKER_TIMEOUT_S == 1800.0

    def test_schema_rejects_an_unknown_context(self):
        with pytest.raises(ValueError):
            DataLoaderConfigSchema(multiprocessing_context="thread")

    def test_schema_rejects_a_negative_timeout(self):
        with pytest.raises(ValueError):
            DataLoaderConfigSchema(worker_timeout_s=-1)

    def test_resolver_rejects_unknown_context_and_nan_timeout(self):
        with pytest.raises(ValueError, match="multiprocessing_context"):
            resolve_worker_options("bogus", 10.0)
        with pytest.raises(ValueError, match="worker_timeout_s"):
            resolve_worker_options("fork", float("nan"))

    def test_zero_timeout_is_an_explicit_opt_out(self):
        assert resolve_worker_options("spawn", 0).worker_timeout_s == 0.0

    def test_the_stamp_holds_every_field(self):
        assert resolve_worker_options("fork", 5).as_dict() == {
            "multiprocessing_context": "fork",
            "worker_timeout_s": 5.0,
            "worker_affinity_cpus": (),
        }
