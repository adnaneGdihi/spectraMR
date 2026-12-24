"""The loop stores its CPU profile with the cores the next run should request."""

from types import SimpleNamespace

from spectramr.core import cpu_meter
from spectramr.pipelines.training.loop import cpu_profile

_CONFIG = SimpleNamespace(
    data=SimpleNamespace(loader=SimpleNamespace(reserved_cores=2, num_workers=4)),
    validation=None,
)


def test_the_profile_carries_the_demand(monkeypatch):
    record = {"phases": {"train": {"wall_s": 1000, "cores": {"main": 0.7}, "main_waited_s": {}}}}
    monkeypatch.setattr(cpu_meter, "stop", lambda: record)
    ctx = SimpleNamespace(config=_CONFIG, cpu_profile=None, is_main_process=True)
    cpu_profile.finish_cpu_profile(ctx)
    assert ctx.cpu_profile["demand"]["recommended_cpus"] == 2


def test_a_run_started_with_the_loop_is_measured_and_stopped():
    ctx = SimpleNamespace(config=_CONFIG, cpu_profile=None, is_main_process=True, exit_stack=None)
    cpu_profile.start_cpu_profile(ctx)
    cpu_profile.finish_cpu_profile(ctx)
    assert "startup" in ctx.cpu_profile["phases"]
    assert cpu_meter.stop() is None
