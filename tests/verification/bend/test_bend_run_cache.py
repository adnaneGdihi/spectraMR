"""The bend run cache misses on every input change, and is off when it is told to be.

A cache is a way for a gate to go silently green, so each input is planted: a stub ``bend``
counts its launches, and a miss is a launch. The last tests run the real toolchain and check
the premise the cache rests on: bend's output names no directory and repeats exactly.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import bend_toolchain
import pytest
from bend_toolchain import BEND_ROOT, cache_key, cache_path, run_bend

REPO = BEND_ROOT.parents[1]
_LANES = (
    "scripts/ci/run_cpu_tests_array.sbatch",
    "scripts/ci/run_all_tests.sbatch",
    "scripts/ci/run_integration_tests.sbatch",
)
#: ``"${WALL_CMD[@]}"`` may wrap the run (the shard's wall limit).
_PYTEST_RUN = re.compile(r'^\s*("\$\{\w+\[@\]\}"\s+)?(python -m )?pytest\s+(?!--version)')
_STUB = """#!/bin/sh
echo run >> "$STUB_COUNTER"
{body}
"""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``$HOME/.bend`` (bin/bend, bend2/base.bend, bendtt/<k>) and a private cache root."""
    root = tmp_path / "home" / ".bend"
    (root / "bin").mkdir(parents=True)
    (root / "bend2").mkdir()
    (root / "bendtt").mkdir()
    (root / "bend2" / "base.bend").write_text("# base v1\n")
    (root / "bendtt" / "k1").write_text("kernel v1\n")
    _stub(root, 'echo "ALL PROOFS CHECK"')
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv(bend_toolchain.CACHE_ENV, raising=False)
    return root


def _stub(home: Path, body: str) -> None:
    binary = home / "bin" / "bend"
    binary.write_text(_STUB.format(body=body))
    binary.chmod(0o755)


@pytest.fixture
def law_set(tmp_path: Path) -> Path:
    d = tmp_path / "set"
    d.mkdir()
    (d / "model.bend").write_text(
        "import Base\nimport ../shared/lib.bend as L\n\ndef f() -> Nat:\n  1\n"
    )
    (d / "LAWS.bend").write_text("import Base\nimport ./model.bend as M\n\nlaw a: M.f() == 1\n")
    (d / "PROOF.bend").write_text("import Base\nimport ./LAWS.bend as Laws\n\ndef Laws.a(): ()\n")
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "lib.bend").write_text("def g() -> Nat:\n  2\n")
    return d


def _env(home: Path, **extra: str) -> dict[str, str]:
    counter = home / "count"
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home.parent),
        "STUB_COUNTER": str(counter),
        **extra,
    }


def _run(
    home: Path, file: Path, *args: str, binary: Path | None = None, **extra: str
) -> subprocess.CompletedProcess[str]:
    bend = str(binary or home / "bin" / "bend")
    return run_bend(bend, file, *args, timeout=20, env=_env(home, **extra))


def _key(home: Path, file: Path) -> str:
    key = cache_key(str(home / "bin" / "bend"), file, (), _env(home))
    assert key is not None
    return key


def _launches(home: Path) -> int:
    counter = home / "count"
    return len(counter.read_text().splitlines()) if counter.exists() else 0


def _cached_files(tmp_path: Path) -> list[Path]:
    root = tmp_path / "cache" / "bend"
    return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []


def test_the_same_inputs_hit(home: Path, law_set: Path) -> None:
    first = _run(home, law_set / "PROOF.bend")
    second = _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 1
    assert (second.returncode, second.stdout, second.stderr) == (
        first.returncode,
        first.stdout,
        first.stderr,
    )


@pytest.mark.parametrize(
    "change",
    ["model.bend", "LAWS.bend", "PROOF.bend", "../shared/lib.bend", "an unimported sibling"],
)
def test_a_changed_input_file_misses(home: Path, law_set: Path, change: str) -> None:
    _run(home, law_set / "PROOF.bend")
    target = law_set / ("extra.bend" if change == "an unimported sibling" else change)
    with target.open("a") as fh:
        fh.write("# changed\n")
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 2


def test_a_different_flag_misses(home: Path, law_set: Path) -> None:
    _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "PROOF.bend", "--verdict")
    _run(home, law_set / "PROOF.bend", "--verdict")
    assert _launches(home) == 2


def test_a_different_entry_file_misses(home: Path, law_set: Path) -> None:
    _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "LAWS.bend")
    assert _launches(home) == 2


@pytest.mark.parametrize("part", ["bin/bend", "bend2/base.bend", "bendtt/k1", "bendtt/k2"])
def test_a_different_toolchain_misses(home: Path, law_set: Path, part: str) -> None:
    _run(home, law_set / "PROOF.bend")
    if part == "bin/bend":
        _stub(home, 'echo "ALL PROOFS CHECK"  # another build')
    else:
        with (home / part).open("a") as fh:
            fh.write("changed\n")
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 2


def test_a_hit_is_served_from_the_entry(home: Path, law_set: Path) -> None:
    """Poison the stored outcome: an enabled cache must return it, so the hit path is real."""
    _run(home, law_set / "PROOF.bend")
    key = _key(home, law_set / "PROOF.bend")
    cache_path(key).write_text('{"returncode": 7, "stdout": "POISON", "stderr": ""}')
    got = _run(home, law_set / "PROOF.bend")
    assert (got.returncode, got.stdout) == (7, "POISON")
    assert _launches(home) == 1


def test_a_disabled_cache_neither_reads_nor_writes(
    home: Path, law_set: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(home, law_set / "PROOF.bend")
    key = _key(home, law_set / "PROOF.bend")
    cache_path(key).write_text('{"returncode": 7, "stdout": "POISON", "stderr": ""}')
    before = {p: p.read_bytes() for p in _cached_files(tmp_path)}
    monkeypatch.setenv(bend_toolchain.CACHE_ENV, "0")
    got = _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "PROOF.bend", "--verdict")
    assert got.stdout.strip() == "ALL PROOFS CHECK"
    assert _launches(home) == 3
    assert {p: p.read_bytes() for p in _cached_files(tmp_path)} == before


def test_an_unknown_switch_value_raises(
    home: Path, law_set: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(bend_toolchain.CACHE_ENV, "off")
    with pytest.raises(ValueError, match="SPECTRAMR_BEND_CACHE"):
        _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 0


def test_a_truncated_entry_is_a_miss(home: Path, law_set: Path) -> None:
    _run(home, law_set / "PROOF.bend")
    key = _key(home, law_set / "PROOF.bend")
    cache_path(key).write_text('{"returncode": 0, "stdout": "ALL PRO')
    got = _run(home, law_set / "PROOF.bend")
    assert got.stdout.strip() == "ALL PROOFS CHECK"
    assert _launches(home) == 2
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 2


@pytest.mark.parametrize(
    "line",
    ["import Lib", "import ./missing.bend as X", "import /abs/elsewhere.bend as X"],
)
def test_an_import_it_cannot_follow_is_not_cached(
    home: Path, law_set: Path, tmp_path: Path, line: str
) -> None:
    with (law_set / "model.bend").open("a") as fh:
        fh.write(f"{line}\n")
    _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 2
    assert not _cached_files(tmp_path)


@pytest.mark.parametrize(
    ("body", "stored"),
    [
        ('echo "SOME PROOFS FAIL"; exit 1', True),
        ('echo "(1, 2)"; exit 0', True),
        ('echo "Parse error" >&2; exit 1', False),
        ("kill -9 $$", False),
    ],
    ids=["failing-verdict", "case-output", "error-without-verdict", "killed-by-signal"],
)
def test_only_a_verdict_is_stored(
    home: Path, law_set: Path, tmp_path: Path, body: str, stored: bool
) -> None:
    _stub(home, body)
    _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == (1 if stored else 2)
    assert bool(_cached_files(tmp_path)) is stored


def test_a_timed_out_run_is_not_stored(home: Path, law_set: Path, tmp_path: Path) -> None:
    _stub(home, "exec sleep 5")
    with pytest.raises(subprocess.TimeoutExpired):
        run_bend(str(home / "bin" / "bend"), law_set / "PROOF.bend", timeout=1, env=_env(home))
    assert not _cached_files(tmp_path)


def test_an_input_edited_while_bend_runs_is_not_stored(home: Path, law_set: Path) -> None:
    """The outcome belongs to the edited inputs, not to the key taken before the run."""
    _stub(home, 'echo "# edited mid-run" >> extra.bend; echo "ALL PROOFS CHECK"')
    (law_set / "extra.bend").write_text("# v1\n")
    _run(home, law_set / "PROOF.bend")
    assert not _cached_files(home.parent.parent)
    (law_set / "extra.bend").write_text("# v1\n")
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 2


def test_a_bendtt_override_is_hashed(home: Path, law_set: Path, tmp_path: Path) -> None:
    kernel = tmp_path / "override" / "bendtt"
    kernel.parent.mkdir()
    kernel.write_text("override v1\n")
    _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "PROOF.bend", BENDTT=str(kernel))
    _run(home, law_set / "PROOF.bend", BENDTT=str(kernel))
    assert _launches(home) == 2
    kernel.write_text("override v2\n")
    _run(home, law_set / "PROOF.bend", BENDTT=str(kernel))
    assert _launches(home) == 3


@pytest.mark.parametrize("var", ["BEND_LIB", "BENDTT"])
def test_a_toolchain_path_it_cannot_hash_is_not_cached(
    home: Path, law_set: Path, tmp_path: Path, var: str
) -> None:
    """``BEND_LIB`` set, or ``BENDTT`` naming no file: bend reads what the key cannot name."""
    _run(home, law_set / "PROOF.bend", **{var: str(tmp_path / "nowhere")})
    _run(home, law_set / "PROOF.bend", **{var: str(tmp_path / "nowhere")})
    assert _launches(home) == 2
    assert not _cached_files(tmp_path)


def test_the_kernel_under_home_is_hashed_for_a_binary_installed_elsewhere(
    home: Path, law_set: Path, tmp_path: Path
) -> None:
    """bend finds its kernel under ``$HOME/.bend``, wherever the binary itself lives."""
    opt = tmp_path / "opt"
    (opt / "bin").mkdir(parents=True)
    _stub(opt, 'echo "ALL PROOFS CHECK"')
    _run(home, law_set / "PROOF.bend", binary=opt / "bin" / "bend")
    with (home / "bendtt" / "k1").open("a") as fh:
        fh.write("rebuilt\n")
    _run(home, law_set / "PROOF.bend", binary=opt / "bin" / "bend")
    assert len((home / "count").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    "line",
    ['def eff(): import "eff.c"\n', "def eff() -> Nat:\n  x = import 'eff.js'\n"],
    ids=["inline-c", "inline-js"],
)
def test_a_foreign_code_import_is_not_cached(
    home: Path, law_set: Path, tmp_path: Path, line: str
) -> None:
    with (law_set / "model.bend").open("a") as fh:
        fh.write(line)
    _run(home, law_set / "PROOF.bend")
    _run(home, law_set / "PROOF.bend")
    assert _launches(home) == 2
    assert not _cached_files(tmp_path)


@pytest.mark.parametrize("lane", _LANES)
def test_the_cluster_lanes_run_uncached(lane: str) -> None:
    """Unconditional: ``sbatch --export=ALL`` would carry a submitting shell's ``=1`` in."""
    lines = (REPO / lane).read_text().splitlines()
    assert "export SPECTRAMR_BEND_CACHE=0" in lines
    first_pytest = next(i for i, ln in enumerate(lines) if _PYTEST_RUN.match(ln))
    assert lines.index("export SPECTRAMR_BEND_CACHE=0") < first_pytest


_MUTATED = ("contribute/loss_reachability", "elem(c, inl) || (folds && r)", "elem(c, inl) || folds")


def _mutated_copy(where: Path) -> Path:
    law_set, old, new = _MUTATED
    where.mkdir(parents=True)
    for src in (BEND_ROOT / law_set).glob("*.bend"):
        shutil.copy(src, where / src.name)
    model = where / "model.bend"
    model.write_text(model.read_text().replace(old, new))
    return where / "PROOF.bend"


@pytest.mark.formal
def test_real_bend_output_names_no_directory_and_repeats(
    bend_bin: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache replays output into another directory: it must not depend on the directory."""
    monkeypatch.setenv(bend_toolchain.CACHE_ENV, "0")
    env = bend_toolchain.bend_env(bend_bin)
    outs = [run_bend(bend_bin, _mutated_copy(tmp_path / d), env=env) for d in ("one", "two/deeper")]
    outs.append(run_bend(bend_bin, tmp_path / "one" / "PROOF.bend", env=env))
    seen = {(p.returncode, p.stdout, p.stderr) for p in outs}
    assert len(seen) == 1, seen
    assert "SOME PROOFS FAIL" in outs[0].stdout + outs[0].stderr
    assert str(tmp_path) not in outs[0].stdout + outs[0].stderr


@pytest.mark.formal
def test_real_bend_hit_equals_a_fresh_run(
    bend_bin: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv(bend_toolchain.CACHE_ENV, "1")
    proof = BEND_ROOT / _MUTATED[0] / "PROOF.bend"
    fresh = run_bend(bend_bin, proof, "--verdict")
    assert list((tmp_path / "cache" / "bend").rglob("*.json")), "a passing verdict was not stored"
    served = run_bend(bend_bin, proof, "--verdict")
    assert (served.returncode, served.stdout, served.stderr) == (
        fresh.returncode,
        fresh.stdout,
        fresh.stderr,
    )
