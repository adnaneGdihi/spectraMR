"""The io_backend block: values from the extension, absent and error states stamped explicitly."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spectramr.infrastructure.logging import io_backend_provenance as mod


def test_block_has_every_field_and_is_json():
    block = mod.io_backend_provenance()
    for key in (
        "extension_version",
        "extension_build",
        "compiled_features",
        "cpu_features",
        "mkl_provenance",
        "backend_provenance",
        "gpu_provenance",
        "gpu_status",
        "reader_cache_provenance",
        "reader_cache_stats",
        "op_coverage",
        "threads",
        "plane_spec_digest",
        "plane_stage_rows",
        "gpu_topology",
        "accelerator",
        "runtime_config",
    ):
        assert key in block
    assert isinstance(block["cpu_features"], list)
    assert isinstance(block["threads"]["num_threads"], int)
    assert "precision_table" not in block
    assert isinstance(block["op_coverage"], list)
    assert block["threads"]["resolve_threads"] == block["threads"]["num_threads"]
    json.dumps(block)


def test_missing_symbol_is_stamped_absent(monkeypatch):
    fake = SimpleNamespace(__name__="fake_io", cpu_features=lambda: ["baseline"])
    monkeypatch.setattr(mod.native_extension, "spectramr_io", fake)
    block = mod.io_backend_provenance()
    assert block["cpu_features"] == ["baseline"]
    assert block["gpu_provenance"]["state"] == mod.ABSENT
    assert "gpu_provenance" in block["gpu_provenance"]["reason"]


def test_raising_probe_is_stamped_error(monkeypatch):
    def boom():
        raise RuntimeError("mkl closed")

    monkeypatch.setattr(mod.native_extension, "spectramr_io", SimpleNamespace(__name__="fake_io", mkl_provenance=boom))
    entry = mod.io_backend_provenance()["mkl_provenance"]
    assert entry == {"state": mod.ERROR, "reason": "RuntimeError: mkl closed"}


def test_gpu_pairs_become_a_mapping():
    assert mod._plain([("a", "1"), ("b", "2")]) == {"a": "1", "b": "2"}
    assert mod._plain(("x", 1)) == ["x", 1]


@pytest.mark.parametrize(
    ("split", "expected"),
    [({"plane": {"plane_spec_digest": "ab"}}, "ab"), ({"plane": {}}, None), (None, None)],
)
def test_plane_digest_points_at_data_split(split, expected):
    block = {"plane_spec_digest": {"state": mod.ABSENT}}
    mod.stamp_plane_digest(block, split)
    assert block["plane_spec_digest"] == (expected or {"state": mod.ABSENT})


def test_collect_run_provenance_carries_the_block():
    from spectramr.infrastructure.logging.provenance import collect_run_provenance

    record = collect_run_provenance(SimpleNamespace(), seed=0, device="cpu", run_name="t")
    assert record["io_backend"]["cpu_features"] == mod.io_backend_provenance()["cpu_features"]


def test_doctor_reads_the_same_block():
    from spectramr.cli import diagnostics

    diag = diagnostics.collect_diagnostics()
    assert "extension_version" in diag["io_backend"]
    assert "spectramr_io  :" in diagnostics.render_diagnostics(diag)


def test_degradation_stamp_carries_the_seam_ledger_and_is_json():
    import torch

    from spectramr.infrastructure.physics.degrade_seam import degrade_axis

    degrade_axis("physics_registry", "rician", torch.ones(1, 1, 8, 8, dtype=torch.complex64), 0.5, 9)
    block: dict = {}
    mod.stamp_degradation(block)
    assert block["degradation"]["physics_registry/rician"]["master_seed"] == 9
    json.dumps(block)


def test_train_record_fires_the_one_writer(monkeypatch):
    from spectramr.infrastructure.logging.provenance import collect_run_provenance

    calls = []
    monkeypatch.setattr(mod, "io_backend_provenance", lambda device=None: calls.append(device) or {"spy": True})
    record = collect_run_provenance(SimpleNamespace(), seed=0, device="cpu", run_name="t")
    assert calls == ["cpu"] and record["io_backend"] == {"spy": True}


def test_infer_summary_stamps_the_block():
    import inspect

    from spectramr.pipelines import infer

    src = inspect.getsource(infer)
    assert '"io_backend": io_backend_provenance(str(device_obj))' in src[src.find("write_inference_run_summary(") :]


def test_op_coverage_failure_is_stamped_error(monkeypatch):
    boom = SimpleNamespace(violations=lambda: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(mod.native_extension, "extension_submodule", lambda *a, **k: boom)
    assert mod._op_coverage() == {"state": mod.ERROR, "reason": "RuntimeError: x"}


def test_gpu_topology_reads_the_numa_node_and_local_cpus_of_the_run_device(monkeypatch):
    import torch

    seen = []
    fake = SimpleNamespace(
        __name__="fake_io",
        gpu_numa_node=lambda d: seen.append(("numa", d)) or 1,
        gpu_local_cpus=lambda d: seen.append(("cpus", d)) or (4, 5),
    )
    monkeypatch.setattr(mod.native_extension, "spectramr_io", fake)
    assert mod._gpu_topology("cuda:1") == {"numa_node": 1, "local_cpus": [4, 5]}
    assert seen == [("numa", torch.device("cuda", 1)), ("cpus", torch.device("cuda", 1))]


@pytest.mark.parametrize("device", [None, "cpu", "auto"])
def test_gpu_topology_is_absent_off_cuda(device):
    assert mod._gpu_topology(device)["state"] == mod.ABSENT


def test_a_probe_that_cannot_open_mkl_is_stamped_unavailable(monkeypatch):
    class NativeMklUnavailable(RuntimeError):  # noqa: N818
        pass

    def boom():
        raise NativeMklUnavailable("no libmkl")

    fake = SimpleNamespace(
        __name__="fake_io", mkl_provenance=boom, NativeMklUnavailable=NativeMklUnavailable
    )
    monkeypatch.setattr(mod.native_extension, "spectramr_io", fake)
    entry = mod.io_backend_provenance()["mkl_provenance"]
    assert entry == {"state": mod.UNAVAILABLE, "reason": "NativeMklUnavailable: no libmkl"}


def test_the_read_ahead_is_flushed_before_the_stats_are_read(monkeypatch):
    order = []
    fake = SimpleNamespace(
        __name__="fake_io",
        reader_cache_flush_readahead=lambda: order.append("flush"),
        reader_cache_stats=lambda: order.append("stats") or {"hits": 1},
    )
    monkeypatch.setattr(mod.native_extension, "spectramr_io", fake)
    assert mod.io_backend_provenance()["reader_cache_stats"] == {"hits": 1}
    assert order == ["flush", "stats"]


def test_threads_stamp_each_field_on_its_own(monkeypatch):
    fake = SimpleNamespace(__name__="fake_io", num_threads=lambda: 3)
    monkeypatch.setattr(mod.native_extension, "spectramr_io", fake)
    threads = mod.io_backend_provenance()["threads"]
    assert threads["num_threads"] == 3 and threads["resolve_threads"]["state"] == mod.ABSENT


def test_the_stage_table_rows_are_stamped():
    rows = mod.io_backend_provenance()["plane_stage_rows"]
    assert "Gamma" in rows["rows"] and rows["shapes"]


def test_the_doctor_probes_the_device_the_resolver_names(monkeypatch):
    from spectramr.cli import diagnostics
    from spectramr.core import compute_device as cd

    def decide(device, accelerated):
        return lambda *a, **k: cd.DeviceDecision(device, accelerated, "doctor", not accelerated)

    monkeypatch.setattr(cd, "resolve_torch_device", decide("cpu", False))
    assert diagnostics._accelerator_device() is None
    monkeypatch.setattr(cd, "resolve_torch_device", decide("cuda", True))
    assert diagnostics._accelerator_device() == "cuda"


def test_compiled_features_are_the_installed_wheels():
    import spectramr_io

    assert mod.io_backend_provenance()["compiled_features"] == spectramr_io.compiled_features()


@pytest.mark.parametrize(
    ("fake", "state"),
    [
        (SimpleNamespace(__name__="fake_io"), mod.ABSENT),
        (SimpleNamespace(__name__="fake_io", compiled_features=lambda: 1 / 0), mod.ERROR),
    ],
)
def test_unreadable_compiled_features_are_stamped_and_logged(monkeypatch, caplog, fake, state):
    monkeypatch.setattr(mod.native_extension, "spectramr_io", fake)
    entry = mod.io_backend_provenance()["compiled_features"]
    assert entry["state"] == state
    assert any(r.levelname == "ERROR" and entry["reason"] in r.getMessage() for r in caplog.records)
