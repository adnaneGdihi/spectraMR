"""Planted lane outcomes for the cluster-CI verdict (non-negotiable 15).

``scripts/ci/cluster_ci/verdict.py`` is the gate while GitHub Actions is disabled, so each
way it could read red as green is planted here on canned lane records:

* a failure the base does not have -> FAILURE, and the id is printed;
* a failure the base also has -> not new, SUCCESS (judged against the base, not zero);
* a lane with no record (killed job) -> INCOMPLETE -> FAILURE;
* a shard that never finished, even one the base also lost -> INCOMPLETE -> FAILURE;
* a new unit failure the isolated re-run does not reproduce -> not new, but printed as
  ``unconfirmed:``; a re-run that died excuses nothing;
* an UNRUNNABLE check -> FAILURE unless ``--allow-unrunnable``, which is then printed;
* a base replay that did not finish -> INCOMPLETE, its failures ``undecided``, not new;
* no usable base record -> every failure counts as new;
* a self-baselined lane (ty) -> its ids are already new;
* a merge conflict -> FAILURE with reason ``conflict``;
* an empty expected-lane list -> refuses, never an empty green.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.utils.repo_scripts import require_repo_file


def _load() -> ModuleType:
    path = require_repo_file("scripts/ci/cluster_ci/verdict.py")
    spec = importlib.util.spec_from_file_location("_cluster_ci_verdict", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rec(
    status: str = "ok", failed=(), unrunnable=(), mirrors="pr-required.yml:guards", **kw
) -> dict:
    return {
        "status": status,
        "failed": list(failed),
        "unrunnable": list(unrunnable),
        "mirrors": mirrors,
        **kw,
    }


def _run(
    tmp_path: Path, pr: dict[str, dict], base: dict[str, dict] | None, *extra: str
) -> tuple[int, str]:
    mod = _load()
    for root, lanes in (("pr", pr), ("base", base or {})):
        (tmp_path / root / "lanes").mkdir(parents=True, exist_ok=True)
        for name, rec in lanes.items():
            (tmp_path / root / "lanes" / f"{name}.json").write_text(json.dumps(rec))
    (tmp_path / "pr" / "expected_lanes.txt").write_text("\n".join(pr) + "\n")
    out = tmp_path / "verdict.txt"
    argv = ["--pr-dir", str(tmp_path / "pr"), "--out", str(out), "--header", "base=dev@abc", *extra]
    if base is not None:
        argv += ["--base-dir", str(tmp_path / "base")]
    rc = mod.main(argv)
    return rc, out.read_text()


def test_a_failure_new_on_the_pr_fails_and_is_named(tmp_path: Path) -> None:
    rc, text = _run(
        tmp_path,
        {"guards": _rec(failed=["guards/layering", "old"])},
        {"guards": _rec(failed=["old"])},
    )
    assert rc == 1 and text.splitlines()[0] == "required: FAILURE"
    assert "new=1 pre-existing=1" in text and "new: guards/layering" in text
    assert "base: dev@abc" in text


def test_a_failure_the_base_also_has_is_not_new(tmp_path: Path) -> None:
    rc, text = _run(
        tmp_path,
        {"unit": _rec(failed=["unit::t"], mirrors="extra:unit")},
        {"unit": _rec(failed=["unit::t"], mirrors="extra:unit")},
    )
    assert rc == 0 and text.splitlines()[0] == "required: SUCCESS"


def test_a_lane_without_a_record_is_incomplete_not_green(tmp_path: Path) -> None:
    mod = _load()
    (tmp_path / "pr" / "lanes").mkdir(parents=True)
    (tmp_path / "pr" / "expected_lanes.txt").write_text("physics\n")
    rc = mod.main(["--pr-dir", str(tmp_path / "pr"), "--out", str(tmp_path / "v.txt")])
    text = (tmp_path / "v.txt").read_text()
    assert rc == 1 and "lane physics [?]: INCOMPLETE" in text


def test_a_dead_shard_the_base_shares_is_not_baselined_away(tmp_path: Path) -> None:
    """Base and PR both lose shard 023 (observed: an xdist deadlock on dev) -> not green."""
    dead = "unit::incomplete:shard_023.jsonl"
    rc, text = _run(
        tmp_path,
        {"unit": _rec(failed=[dead, "unit::t"], mirrors="extra:unit")},
        {"unit": _rec(failed=[dead, "unit::t"], mirrors="extra:unit")},
    )
    assert rc == 1 and text.splitlines()[0] == "required: FAILURE"
    assert "lane unit [extra:unit]: INCOMPLETE" in text and f"new: {dead}" in text
    assert "1 shard(s) did not finish" in text


def test_a_real_new_failure_beside_a_dead_shard_is_still_fail(tmp_path: Path) -> None:
    dead = "unit::incomplete:2 of 40 logs missing"
    rc, text = _run(
        tmp_path,
        {"unit": _rec(failed=[dead, "unit::broken"], mirrors="extra:unit")},
        {"unit": _rec(failed=[], mirrors="extra:unit")},
    )
    assert rc == 1 and "lane unit [extra:unit]: FAIL " in text


def _confirm(tmp_path: Path, rec: dict) -> str:
    (tmp_path / "confirm" / "lanes").mkdir(parents=True)
    (tmp_path / "confirm" / "lanes" / "unit-confirm.json").write_text(json.dumps(rec))
    return str(tmp_path / "confirm")


_UNIT_PR = {"unit": _rec(failed=["unit::old", "unit::flaky", "unit::broken"], mirrors="extra:unit")}
_UNIT_BASE = {"unit": _rec(failed=["unit::old"], mirrors="extra:unit")}


def test_a_shard_failure_that_passes_alone_is_unconfirmed_not_new(tmp_path: Path) -> None:
    conf = _confirm(tmp_path, _rec(status="fail", failed=["unit::broken"]))
    rc, text = _run(tmp_path, _UNIT_PR, _UNIT_BASE, "--confirm-dir", conf)
    assert rc == 1 and "new: unit::broken" in text
    assert "unconfirmed: unit::flaky (failed in its shard" in text


def test_every_new_failure_unconfirmed_is_success_with_each_one_printed(tmp_path: Path) -> None:
    conf = _confirm(tmp_path, _rec(status="ok", failed=[]))
    rc, text = _run(tmp_path, _UNIT_PR, _UNIT_BASE, "--confirm-dir", conf)
    assert rc == 0 and "lane unit [extra:unit]: PASS" in text
    assert text.count("unconfirmed: ") == 2


@pytest.mark.parametrize("status", ["error", None])
def test_a_confirm_run_that_died_excuses_nothing(tmp_path: Path, status) -> None:
    conf = _confirm(tmp_path, _rec(status=status, failed=[]))
    rc, text = _run(tmp_path, _UNIT_PR, _UNIT_BASE, "--confirm-dir", conf)
    assert rc == 1 and "new=2" in text and "unconfirmed: " not in text


def test_a_confirm_run_never_excuses_a_dead_shard(tmp_path: Path) -> None:
    dead = "unit::incomplete:shard_023.jsonl"
    conf = _confirm(tmp_path, _rec(status="ok", failed=[]))
    rc, text = _run(
        tmp_path,
        {"unit": _rec(failed=[dead], mirrors="extra:unit")},
        {"unit": _rec(failed=[dead], mirrors="extra:unit")},
        "--confirm-dir",
        conf,
    )
    assert rc == 1 and "INCOMPLETE" in text


@pytest.mark.parametrize("status", ["error", "running", None])
def test_a_lane_that_errored_is_incomplete(tmp_path: Path, status) -> None:
    rc, text = _run(tmp_path, {"physics": _rec(status=status)}, {})
    assert rc == 1 and "INCOMPLETE" in text


def test_an_unrunnable_check_fails_unless_explicitly_allowed(tmp_path: Path) -> None:
    pr = {"security": _rec(unrunnable=["security/gitleaks: not installed"])}
    rc, text = _run(tmp_path, pr, {"security": _rec()})
    assert rc == 1 and "UNRUNNABLE" in text
    assert "unrunnable: security/gitleaks: not installed" in text.splitlines()
    rc, text = _run(tmp_path, pr, {"security": _rec()}, "--allow-unrunnable")
    assert rc == 0 and "allow-unrunnable: yes" in text
    # still named on its own line when accepted: an accepted gap is not a pass
    assert "unrunnable: security/gitleaks: not installed" in text.splitlines()
    assert "lane security [pr-required.yml:guards]: UNRUNNABLE-ACCEPTED" in text


def test_without_a_base_record_every_failure_is_new(tmp_path: Path) -> None:
    rc, text = _run(tmp_path, {"rust": _rec(failed=["rust:crate:fmt"], mirrors="extra:rust")}, {})
    assert rc == 1 and "no usable base record" in text


def test_a_self_baselined_lane_is_not_subtracted_again(tmp_path: Path) -> None:
    ty = _rec(failed=["src/a.py: error[x] y"], mirrors="extra:ty", baselined=True)
    rc, _ = _run(
        tmp_path, {"ty": ty}, {"ty": _rec(failed=["src/a.py: error[x] y"], mirrors="extra:ty")}
    )
    assert rc == 1


def test_a_skipped_lane_is_green(tmp_path: Path) -> None:
    rc, text = _run(tmp_path, {"rust": _rec(status="skipped", mirrors="extra:rust")}, {})
    assert rc == 0 and "SKIPPED" in text


def test_mirror_only_line_ignores_the_extra_lanes(tmp_path: Path) -> None:
    rc, text = _run(
        tmp_path, {"guards": _rec(), "unit": _rec(failed=["unit::t"], mirrors="extra:unit")}, {}
    )
    assert rc == 1
    assert text.splitlines()[:2] == [
        "required: FAILURE",
        "mirror-only: SUCCESS  (pr-required.yml jobs alone)",
    ]


def test_a_conflict_is_a_failure_with_its_reason(tmp_path: Path) -> None:
    mod = _load()
    conflicts = tmp_path / "c.txt"
    conflicts.write_text("src/spectramr/a.py\n")
    rc = mod.main(
        ["--pr-dir", str(tmp_path), "--conflict-file", str(conflicts), "--out", str(tmp_path / "v")]
    )
    text = (tmp_path / "v").read_text()
    assert rc == 1 and text.startswith("required: FAILURE\n")
    assert "reason: conflict" in text and "conflict: src/spectramr/a.py" in text


def test_an_empty_expected_lane_list_refuses(tmp_path: Path) -> None:
    mod = _load()
    (tmp_path / "expected_lanes.txt").write_text("")
    with pytest.raises(SystemExit, match="no expected lanes"):
        mod.main(["--pr-dir", str(tmp_path)])


def test_the_first_line_is_exact_for_a_merge_agent(tmp_path: Path) -> None:
    """Negative control: an all-green run prints exactly ``required: SUCCESS`` first."""
    rc, text = _run(
        tmp_path, {"guards": _rec(), "physics": _rec()}, {"guards": _rec(), "physics": _rec()}
    )
    assert rc == 0 and text.splitlines()[0] == "required: SUCCESS"


def test_a_full_scope_base_replay_turns_inherited_drift_into_pre_existing(tmp_path: Path) -> None:
    """The #4749 shape: golden drift red on the PR, vacuously green on the base run, and
    identical when replayed on the base with every path in scope."""
    drift = ["yaml-audit/golden", "yaml-audit/golden: # key(s) changed"]
    pr = {"yaml-audit": _rec(failed=drift, mirrors="pr-required.yml:yaml-audit")}
    base = {"yaml-audit": _rec(mirrors="pr-required.yml:yaml-audit")}
    rc, text = _run(tmp_path / "no_replay", pr, base)
    assert rc == 1 and "new=2" in text
    replay = tmp_path / "with_replay" / "replay" / "lanes"
    replay.mkdir(parents=True)
    (replay / "yaml-audit.json").write_text(json.dumps(_rec(failed=drift)))
    rc, text = _run(tmp_path / "with_replay", pr, base, "--replay-dir", str(replay.parent))
    assert rc == 0 and "new=0 pre-existing=2" in text
    # ...while drift the PR adds on top of the inherited drift is still new
    more = {"yaml-audit": _rec(failed=[*drift, "yaml-audit/golden: CHANGED: arm.yaml@train"])}
    rc, text = _run(tmp_path / "with_replay", more, base, "--replay-dir", str(replay.parent))
    assert rc == 1 and "new: yaml-audit/golden: CHANGED: arm.yaml@train" in text


_DRIFT = ["yaml-audit/golden", "yaml-audit/golden: arm.yaml@train"]


def _replayed(tmp_path: Path, replay: dict | None, failed: list[str], base_failed=()):
    """A run whose ``golden`` step was sent for replay on the base; ``None`` is a killed replay."""
    lanes = tmp_path / "replay" / "lanes"
    lanes.mkdir(parents=True)
    (tmp_path / "pr").mkdir()
    (tmp_path / "pr" / "replay_expected.txt").write_text("yaml-audit\n")
    if replay is not None:
        (lanes / "yaml-audit.json").write_text(json.dumps(replay))
    mirrors = "pr-required.yml:yaml-audit"
    pr = {"yaml-audit": _rec(failed=failed, mirrors=mirrors, replayable=["golden"])}
    base = {"yaml-audit": _rec(failed=base_failed, mirrors=mirrors)}
    return _run(tmp_path, pr, base, "--replay-dir", str(lanes.parent))


@pytest.mark.parametrize(
    "replay",
    [
        None,
        _rec(status="error"),
        _rec(unrunnable=["yaml-audit/golden: not installed"]),
        _rec(failed=["yaml-audit::incomplete:yaml-audit.events.jsonl"]),
    ],
    ids=["killed", "error-record", "step-did-not-run", "pytest-died"],
)
def test_an_unfinished_base_replay_is_incomplete_not_new(tmp_path: Path, replay) -> None:
    """#5186: the replay hit its time limit and all 235 lines were printed as new."""
    rc, text = _replayed(tmp_path, replay, _DRIFT)
    assert rc == 1 and text.splitlines()[0] == "required: FAILURE"
    assert "lane yaml-audit [pr-required.yml:yaml-audit]: INCOMPLETE" in text
    assert "new=0 pre-existing=0" in text and "undecided=2" in text
    assert "the base replay did not finish" in text
    assert "undecided: yaml-audit/golden: arm.yaml@train" in text.splitlines()


def test_a_failure_outside_the_unfinished_replay_is_still_new(tmp_path: Path) -> None:
    other = "yaml-audit/scheduler: exp_1.yaml"
    rc, text = _replayed(tmp_path, None, [*_DRIFT, other])
    assert rc == 1 and "lane yaml-audit [pr-required.yml:yaml-audit]: FAIL " in text
    assert f"new=1 pre-existing=0 unrunnable=0 | new: {other}" in text


def test_a_step_the_base_already_fails_is_decided_without_the_replay(tmp_path: Path) -> None:
    rc, text = _replayed(tmp_path, None, _DRIFT, base_failed=["yaml-audit/golden"])
    assert rc == 1 and f"new: {_DRIFT[1]}" in text and "undecided" not in text


def test_a_replay_that_finished_clean_makes_the_failures_new(tmp_path: Path) -> None:
    rc, text = _replayed(tmp_path, _rec(), _DRIFT)
    assert rc == 1 and "FAIL failed=2 new=2" in text and "undecided" not in text


def test_a_replay_that_finished_red_makes_the_failures_pre_existing(tmp_path: Path) -> None:
    rc, text = _replayed(tmp_path, _rec(failed=_DRIFT), _DRIFT)
    assert rc == 0 and "new=0 pre-existing=2" in text


def test_dropping_the_base_subtraction_turns_a_pre_existing_failure_red() -> None:
    """Mutation: the pre-existing plant above passes only because of the base subtraction."""
    mod = _load()
    pr, base = _rec(failed=["t"]), _rec(failed=["t"])
    assert mod.judge_lane("x", pr, base, False).state == "PASS"
    assert mod.judge_lane("x", pr, None, False).state == "FAIL"
