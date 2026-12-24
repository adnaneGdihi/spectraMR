"""``resolve_distributed_backend``: precedence, and a device-specific backend on the wrong device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.distributed.backend import resolve_distributed_backend


def _config(backend: str | None = None, *, declared: bool = False):
    """``backend=None`` is the schema default: nothing declared."""
    fields = {"backend"} if declared else set()
    return SimpleNamespace(parallel=SimpleNamespace(backend=backend, model_fields_set=fields))


class TestPrecedence:
    def test_the_cli_flag_beats_the_config(self) -> None:
        assert resolve_distributed_backend(_config("nccl", declared=True), "gloo") == (
            "gloo",
            "cli",
        )

    def test_a_declared_config_value_beats_the_default(self) -> None:
        assert resolve_distributed_backend(_config("gloo", declared=True)) == ("gloo", "config")

    def test_an_undeclared_backend_with_no_device_refuses_to_guess(self) -> None:
        with pytest.raises(ValueError, match="No process-group backend was declared"):
            resolve_distributed_backend(_config())

    def test_a_config_without_a_parallel_block_refuses_to_guess_too(self) -> None:
        with pytest.raises(ValueError, match="No process-group backend was declared"):
            resolve_distributed_backend(SimpleNamespace())

    def test_the_schema_default_is_null_not_a_cuda_backend(self) -> None:
        from spectramr.config.schemas.base import ParallelismConfigSchema

        assert ParallelismConfigSchema().backend is None


class TestTheBackendFollowsTheDevice:
    @pytest.mark.parametrize(
        ("device", "native"),
        [("cuda:0", "nccl"), (torch.device("cuda", 1), "nccl"), ("cpu", "gloo"), ("mps", "gloo")],
    )
    def test_an_undeclared_backend_is_the_devices_native_one(self, device, native) -> None:
        assert resolve_distributed_backend(_config(), device=device) == (native, "device")

    def test_a_cpu_run_no_longer_trips_over_the_cuda_schema_default(self) -> None:
        backend, source = resolve_distributed_backend(_config(), device=torch.device("cpu"))
        assert (backend, source) == ("gloo", "device")

    @pytest.mark.parametrize("declared_from", ["cli", "config"])
    def test_a_declared_nccl_on_a_cpu_device_raises(self, declared_from) -> None:
        cli = "nccl" if declared_from == "cli" else None
        with pytest.raises(ValueError, match=r"native one is 'gloo'"):
            resolve_distributed_backend(_config("nccl", declared=True), cli, device="cpu")

    @pytest.mark.parametrize("portable", ["gloo", "mpi"])
    def test_a_portable_backend_is_accepted_on_any_device(self, portable) -> None:
        assert resolve_distributed_backend(_config(portable, declared=True), device="cuda:0") == (
            portable,
            "config",
        )

    def test_a_declared_native_backend_is_kept_with_its_source(self) -> None:
        assert resolve_distributed_backend(_config("nccl", declared=True), device="cuda") == (
            "nccl",
            "config",
        )

    def test_a_device_type_with_no_backend_raises_rather_than_guessing(self) -> None:
        with pytest.raises(ValueError, match="no device backend for device type 'meta'"):
            resolve_distributed_backend(_config("nccl"), device="meta")


class TestBackendNames:
    @pytest.mark.parametrize("spelled", ["NCCL", "Nccl", "nccl"])
    def test_the_spelling_is_case_insensitive_and_stored_lower_case(self, spelled) -> None:
        assert resolve_distributed_backend(_config(spelled, declared=True), device="cuda") == (
            "nccl",
            "config",
        )

    def test_a_cli_backend_is_normalised_the_same_way(self) -> None:
        assert resolve_distributed_backend(_config(), "GLOO", device="cuda") == ("gloo", "cli")

    @pytest.mark.parametrize("name", ["ucc", "nccl2", "tcp"])
    def test_an_unknown_name_is_refused_even_when_no_device_is_known(self, name) -> None:
        with pytest.raises(ValueError, match="is not a process-group backend"):
            resolve_distributed_backend(_config(), name)

    def test_an_unknown_config_name_is_refused_with_its_source(self) -> None:
        cfg = SimpleNamespace(parallel=SimpleNamespace(backend="ucc", model_fields_set={"backend"}))
        with pytest.raises(ValueError, match=r"parallel\.backend='ucc'"):
            resolve_distributed_backend(cfg)

    def test_an_uppercase_nccl_is_still_refused_on_a_cpu_device(self) -> None:
        with pytest.raises(ValueError, match="native one is 'gloo'"):
            resolve_distributed_backend(_config("NCCL", declared=True), device="cpu")


def test_the_known_backend_names_are_the_schemas_not_a_second_list() -> None:
    from typing import get_args

    from spectramr.config.schemas.base import DistBackend
    from spectramr.infrastructure.distributed import backend as resolver

    assert frozenset(get_args(DistBackend)) == resolver._KNOWN
