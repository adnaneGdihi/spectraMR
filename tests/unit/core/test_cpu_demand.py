"""The core count a run should request: largest phase, whole core for the training thread."""

import json

from spectramr.core.cpu_demand import core_demand, read_recommendation


def _profile(waited=None, **phases):
    return {
        "phases": {
            k: {"wall_s": w, "cores": c, "main_waited_s": (waited or {}).get(k, {})}
            for k, (w, c) in phases.items()
        }
    }


def test_a_gpu_bound_run_needs_far_less_than_its_grant():
    d = core_demand(_profile(train=(1000, {"main": 0.7, "loader": 0.25})), 10)
    assert d["recommended_cpus"] == 2
    assert d["cpu_efficiency"] == 0.095


def test_phases_are_sized_by_the_largest_not_summed():
    p = _profile(
        train=(1000, {"main": 0.7, "loader": 1.6}), validation=(500, {"main": 1.0, "loader": 1.6})
    )
    assert core_demand(p, 8)["recommended_cpus"] == 3


def test_a_short_snapshot_burst_does_not_size_the_run():
    p = _profile(
        train=(1000, {"main": 0.7}), train_snapshot=(20, {"main": 1, "snapshot_writer": 6})
    )
    d = core_demand(p, 8)
    assert d["recommended_cpus"] == 2 and d["need_by_phase"]["train_snapshot"] == 8.5


def test_startup_is_not_part_of_the_demand():
    p = _profile(startup=(900, {"main": 1, "pools": 9}), train=(1000, {"main": 0.7}))
    assert core_demand(p, 10)["recommended_cpus"] == 2


def test_waiting_on_a_full_grant_asks_for_more():
    p = _profile({"train": {"loader": 300}}, train=(1000, {"main": 0.9, "loader": 1.0}))
    assert core_demand(p, 2)["recommended_cpus"] == 4


def test_waiting_with_idle_cores_keeps_the_threads_not_the_cores():
    """One starved validation thread needs its own core and the reserve, not a 10-core grant."""
    p = _profile(
        {"validation": {"loader": 300}},
        train=(1000, {"main": 0.7, "loader": 0.3}),
        validation=(1000, {"main": 0.5, "loader": 0.9}),
    )
    threads = {"train": 8, "validation": 1}
    d = core_demand(p, 10, reserved_cores=2, loader_threads=threads)
    assert d["recommended_cpus"] == 4 and "idle" in d["waits"]["validation"]
    p["phases"]["train"]["main_waited_s"] = {"loader": 400}
    d = core_demand(p, 10, reserved_cores=2, loader_threads=threads)
    assert d["recommended_cpus"] == 10  # a starved train loader keeps its eight threads


def test_waits_on_the_loader_and_a_writer_add_up():
    waits = {"train": {"loader": 40, "checkpoint_writer": 40}}
    p = _profile(waits, train=(1000, {"main": 1.0, "loader": 0.9}))
    assert core_demand(p, 2)["waits"]


def test_the_worker_clamps_reserve_is_part_of_the_request():
    """3 cores minus a reserve of 2 would leave one thread for a loader that needs two."""
    p = _profile(train=(1000, {"main": 0.7, "loader": 1.6}))
    assert core_demand(p, 10, reserved_cores=2)["recommended_cpus"] == 4
    p = _profile(train=(1000, {"main": 0.7, "loader": 0.25}))
    assert core_demand(p, 10, reserved_cores=2)["recommended_cpus"] == 2


def test_a_short_run_recommends_nothing():
    assert core_demand(_profile(train=(5, {"main": 1.0})), 8)["recommended_cpus"] is None


def test_a_truncated_summary_is_reported_not_raised(tmp_path, caplog):
    (tmp_path / "run_summary.json").write_text('{"cpu_pro')
    assert read_recommendation(tmp_path) is None
    assert "not valid JSON" in caplog.text


def test_the_recommendation_is_read_back_from_the_summary(tmp_path):
    assert read_recommendation(tmp_path) is None
    (tmp_path / "run_summary.json").write_text(json.dumps({"cpu_profile": None}))
    assert read_recommendation(tmp_path) is None
    record = {"cpu_profile": {"demand": {"recommended_cpus": 3}}}
    (tmp_path / "run_summary.json").write_text(json.dumps(record))
    assert read_recommendation(tmp_path) == 3
