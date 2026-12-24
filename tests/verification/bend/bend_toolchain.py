"""Where the Bend law sets live, the one place bend is spawned, and the differential harness;
shared by the formal tests, their conftest and ``scripts/bend``.

``run_bend`` caches each run's outcome on disk by content hash: the entry file name, the
arguments, the bytes of every ``.bend`` beside the entry and of every file it imports,
transitively, and the toolchain (the binary, ``Base`` and the proof kernel). Only a run
that exited 0 or printed a proof verdict, with its inputs unchanged after it, is stored. ``SPECTRAMR_BEND_CACHE=0`` disables
it; the cluster test lanes set it.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[3]
BEND_ROOT = REPO / "verification" / "bend"

CACHE_ENV = "SPECTRAMR_BEND_CACHE"
_FORMAT = "bend-run-v1"
_VERDICTS = ("ALL PROOFS CHECK", "SOME PROOFS FAIL")
_IMPORT = re.compile(r"^[ \t]*import[ \t]+(\S+)", re.MULTILINE)
#: A foreign-code import (``import "x.c"``) may sit anywhere and names a file this does not follow.
_FOREIGN = re.compile(r"\bimport\s*[\"']")
_identities: dict[tuple, str] = {}


def find_bend() -> str | None:
    """The ``bend`` on PATH, else the installer's default location, else None."""
    found = shutil.which("bend")
    if found:
        return found
    fallback = Path.home() / ".bend" / "bin" / "bend"
    return str(fallback) if fallback.is_file() else None


def cache_enabled() -> bool:
    value = os.environ.get(CACHE_ENV, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{CACHE_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def cache_dir() -> Path:
    from spectramr.core.env import cache_root

    return cache_root() / "bend"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _kernel_files(env: Mapping[str, str]) -> list[Path] | None:
    """The proof kernel bend will run: ``$BENDTT`` when set, else every build under
    ``$HOME/.bend/bendtt`` (bend picks one by the hash of ``bend2/bendtt.lean``)."""
    if env.get("BENDTT"):
        kernel = Path(env["BENDTT"])
        return [kernel.resolve()] if kernel.is_file() else None
    builds = Path(env.get("HOME") or Path.home()) / ".bend" / "bendtt"
    return sorted(f for f in builds.rglob("*") if f.is_file()) if builds.is_dir() else []


def toolchain_identity(bend_bin: str, env: Mapping[str, str] | None = None) -> str | None:
    """Hash of the binary, ``bend2`` beside it (Base) and the kernel; None when bend would
    read a toolchain file this cannot name (``BEND_LIB`` set, ``BENDTT`` missing)."""
    env = os.environ if env is None else env
    kernel = _kernel_files(env)
    if env.get("BEND_LIB") or kernel is None:
        return None
    binary = Path(bend_bin).resolve()
    base = binary.parent.parent / "bend2"
    files = [binary, *(sorted(f for f in base.rglob("*") if f.is_file()) if base.is_dir() else [])]
    files += kernel
    # Hashing the 90 MB binary costs ~0.75 s, so it is redone only when some file's stat moves.
    memo = tuple(
        (str(f), st.st_size, st.st_mtime_ns, st.st_ino) for f in files for st in [f.stat()]
    )
    if memo not in _identities:
        parts = [(str(f), _sha(f.read_bytes())) for f in files]
        _identities[memo] = _sha(json.dumps(parts).encode())
    return _identities[memo]


def _inputs(entry: Path) -> list[tuple[str, str]] | None:
    """``(path relative to the entry's dir, sha)`` of every file bend may read, or None when
    an import has a shape this cannot follow (the run is then not cached)."""
    root = entry.parent.resolve()
    seen: dict[Path, str] = {}
    todo = [entry.resolve(), *root.glob("*.bend")]
    while todo:
        f = todo.pop().resolve()
        if f in seen:
            continue
        if not f.is_file():
            return None
        data = f.read_bytes()
        seen[f] = _sha(data)
        text = data.decode("utf-8", errors="replace")
        if _FOREIGN.search(text):
            return None
        for name in _IMPORT.findall(text):
            if name == "Base":
                continue
            if not name.startswith(("./", "../")):
                return None
            todo.append(f.parent / name)
    return sorted((os.path.relpath(f, root), h) for f, h in seen.items())


def cache_key(
    bend_bin: str, file: Path, args: tuple[str, ...], env: Mapping[str, str] | None = None
) -> str | None:
    """None when the run must not be cached; ``env`` is the environment bend runs under."""
    identity = toolchain_identity(bend_bin, env)
    inputs = _inputs(file)
    if identity is None or inputs is None:
        return None
    parts = [_FORMAT, identity, file.name, list(args), inputs]
    return _sha(json.dumps(parts).encode())


def cache_path(key: str) -> Path:
    return cache_dir() / key[:2] / f"{key}.json"


def _read(key: str) -> dict | None:
    try:
        hit = json.loads(cache_path(key).read_text())
    except (OSError, ValueError):
        return None
    ok = isinstance(hit, dict) and isinstance(hit.get("returncode"), int)
    ok = ok and isinstance(hit.get("stdout"), str) and isinstance(hit.get("stderr"), str)
    return hit if ok else None


def _write(key: str, proc: subprocess.CompletedProcess[str]) -> None:
    path = cache_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(body, fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cacheable(proc: subprocess.CompletedProcess[str]) -> bool:
    """Exited 0, or exited non-zero after printing a proof verdict; never a signal."""
    if proc.returncode == 0:
        return True
    return proc.returncode > 0 and any(v in proc.stdout + proc.stderr for v in _VERDICTS)


def bend_env(bend_bin: str) -> dict[str, str]:
    env = dict(os.environ, BEND_NO_TELEMETRY="1")
    env["PATH"] = os.pathsep.join([str(Path(bend_bin).parent), env.get("PATH", "")])
    return env


def run_bend(
    bend_bin: str,
    file: Path,
    *args: str,
    timeout: int = 600,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """``bend <file> <args>`` in the file's directory, served from the cache when enabled."""
    argv = [bend_bin, file.name, *args]
    env = env if env is not None else bend_env(bend_bin)
    key = cache_key(bend_bin, file, args, env) if cache_enabled() else None
    hit = _read(key) if key else None
    if hit is not None:
        return subprocess.CompletedProcess(argv, hit["returncode"], hit["stdout"], hit["stderr"])
    proc = subprocess.run(
        argv,
        cwd=file.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    # Rehash after the run: an input edited while bend ran must not be stored under the old key.
    if key and cacheable(proc) and cache_key(bend_bin, file, args, env) == key:
        _write(key, proc)
    return proc


def law_dirs() -> list[Path]:
    """Every directory that holds a law set (a ``LAWS.bend`` beside its ``PROOF.bend``)."""
    return sorted(p.parent for p in BEND_ROOT.rglob("LAWS.bend"))


_TOP = re.compile(r"^(def|law|type|import)\b")
_DEF_NAME = re.compile(r"^def\s+([\w.]+)\s*\(")
_LAW_NAME = re.compile(r"^law\s+(\w+)\s*:")


def _blocks(text: str) -> list[str]:
    """Top-level blocks of a Bend file; leading comments travel with the block below them."""
    blocks: list[list[str]] = []
    pending: list[str] = []
    for line in text.splitlines(keepends=True):
        if _TOP.match(line):
            blocks.append([*pending, line])
            pending = []
        elif not line.strip() or line.startswith("#"):
            (pending if not blocks or line.startswith("#") else blocks[-1]).append(line)
        else:
            blocks[-1].append(line)
    return ["".join(b) for b in blocks]


def _header(block: str) -> str:
    return next(line for line in block.splitlines() if _TOP.match(line))


def proof_dependencies(proof: str, law: str) -> set[str]:
    """Every ``def`` the proof of ``Laws.<law>`` reaches, transitively (names as written)."""
    defs = {}
    for block in _blocks(proof):
        m = _DEF_NAME.match(_header(block))
        if m:
            defs[m.group(1)] = block
    seen: set[str] = set()
    todo = [f"Laws.{law}"]
    while todo:
        name = todo.pop()
        if name in seen or name not in defs:
            continue
        seen.add(name)
        body = defs[name].split("\n", 1)[1] if "\n" in defs[name] else ""
        todo += [d for d in defs if re.search(rf"(?<![\w.]){re.escape(d)}\(", body)]
    return seen


def reduce_to_law(law_dir: Path, law: str, out: Path) -> None:
    """Copy a law set keeping its spec defs, one law, and only that law's proof lemmas."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(law_dir / "model.bend", out / "model.bend")
    laws = [
        b
        for b in _blocks((law_dir / "LAWS.bend").read_text())
        if not (m := _LAW_NAME.match(_header(b))) or m.group(1) == law
    ]
    (out / "LAWS.bend").write_text("".join(laws))
    proof = (law_dir / "PROOF.bend").read_text()
    keep = proof_dependencies(proof, law)
    kept = [
        b for b in _blocks(proof) if not (m := _DEF_NAME.match(_header(b))) or m.group(1) in keep
    ]
    (out / "PROOF.bend").write_text("".join(kept))


# The differential harness, the shared half of every test_bend_<rule>.py: render one
# cases.bend (cases_program), run it once (run_cases), compare with Python (assert_agrees),
# assert route coverage (assert_covers), and plant Python mutants (plant, caught).

TEST_DIR = Path(__file__).resolve().parent


def bend_bool(flag: bool) -> str:
    return "True{}" if flag else "False{}"


def cases_program(
    calls: Iterable[str],
    *,
    defs: str = "",
    returns: str = "List<U32>",
    imports: Sequence[str] = ("./model.bend as M",),
) -> str:
    """A cases.bend whose ``main`` returns ``[calls]``; ``defs`` sit between the imports and it."""
    head = "import Base\n" + "".join(f"import {i}\n" for i in imports) + "\n"
    return head + defs + f"\ndef main() -> {returns}:\n  [" + ", ".join(calls) + "]\n"


def last_line(proc: subprocess.CompletedProcess[str]) -> str:
    """The normal form ``main`` printed (the last stdout line), after asserting exit 0."""
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.stdout.strip().splitlines()[-1]


def run_cases(
    run: Callable[..., subprocess.CompletedProcess[str]],
    work: Path,
    programs: str | Iterable[str],
    *,
    model: Path,
    as_name: str = "model.bend",
    parse: Callable[[str], Any] = json.loads,
) -> Any:
    """Run each program as ``work/cases.bend`` beside a copy of ``model``; parse its output.

    One program returns ``parse(last line)``. An iterable of programs (chunks of one case
    list: one literal past a few thousand calls overflows bend's stack) returns the parsed
    lists concatenated in order.
    """
    shutil.copy(model, work / as_name)
    if isinstance(programs, str):
        (work / "cases.bend").write_text(programs)
        return parse(last_line(run(work / "cases.bend")))
    out: list[Any] = []
    for program in programs:
        out += run_cases(run, work, program, model=model, as_name=as_name, parse=parse)
    return out


def mismatches(
    cases: Iterable[Any], python: Callable[[Any], Any], bend: Iterable[Any]
) -> list[tuple[Any, Any, Any]]:
    """``(case, python, bend)`` for every case on which the two sides differ."""
    rows = zip(cases, bend, strict=True)
    return [(c, p, b) for c, b in rows if (p := python(c)) != b]


def assert_agrees(
    cases: Iterable[Any], python: Callable[[Any], Any], bend: Iterable[Any], *, show: int = 5
) -> None:
    bad = mismatches(cases, python, bend)
    assert not bad, (len(bad), bad[:show])


def assert_covers(seen: Iterable[Any], required: Iterable[Any], what: str = "route") -> None:
    """Every ``required`` outcome occurs in ``seen`` (constitution Article 15)."""
    missing = set(required) - set(seen)
    assert not missing, f"no case reaches {what} {sorted(map(repr, missing))}"


def plant(module: ModuleType, old: str, new: str, name: str) -> Any:
    """``name`` from ``module`` recompiled in a fresh namespace with ``old`` replaced once."""
    src = inspect.getsource(module)
    assert src.count(old) == 1, f"the mutant no longer applies once: {old!r}"
    space = {"__name__": module.__name__, "__package__": module.__package__}
    exec(compile(src.replace(old, new), module.__file__ or module.__name__, "exec"), space)
    return space[name]


def caught(
    fn: Callable[..., Any],
    expected: Iterable[tuple[Any, Any]],
    *,
    errors: tuple[type[BaseException], ...] = (KeyError, ValueError, AssertionError),
    **kw: Any,
) -> bool:
    """Some ``(case, bend)`` pair on which ``fn(case, **kw)`` differs or raises ``errors``."""
    for case, want in expected:
        try:
            if fn(case, **kw) != want:
                return True
        except errors:
            return True
    return False


def model_mutations() -> dict[str, dict[str, tuple[str, str, str]]]:
    """``MODEL`` of every ``<rule>_mutants.py`` beside this file, keyed by its ``LAW_SET``;
    an entry is ``name -> (the law that alone rejects it, old, new)``."""
    if str(TEST_DIR) not in sys.path:
        sys.path.insert(0, str(TEST_DIR))
    out: dict[str, dict[str, tuple[str, str, str]]] = {}
    for path in sorted(TEST_DIR.glob("*_mutants.py")):
        mod = importlib.import_module(path.stem)
        assert mod.LAW_SET not in out, f"{path.name}: {mod.LAW_SET} is planted twice"
        assert mod.MODEL, f"{path.name}: no model mutation"
        out[mod.LAW_SET] = mod.MODEL
    return out
