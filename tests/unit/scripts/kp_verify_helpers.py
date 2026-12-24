"""Fixtures for the ``verify_*`` tests: a stub ``sacct``/``squeue`` on PATH and writers for synthetic out directories."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
KS = REPO / "scripts" / "kspace_filling"
if str(KS) not in sys.path:
    sys.path.insert(0, str(KS))


def load(name: str):
    """The ``scripts/kspace_filling`` module ``name`` (these scripts import each other by bare name)."""
    return importlib.import_module(name)


STUBS = {
    "sacct": 'echo "$*" >> "$KP_STUB/sacct.log"\n'
    '[ -e "$KP_STUB/sacct.fail" ] && { cat "$KP_STUB/sacct.fail" >&2; exit 1; }\n'
    'cat "$KP_STUB/sacct.txt" 2>/dev/null; exit 0\n',
    "squeue": 'echo "$*" >> "$KP_STUB/squeue.log"\ncat "$KP_STUB/squeue.txt" 2>/dev/null; exit 0\n',
}


def install_stubs(tmp: Path, monkeypatch, sacct: str = "", squeue: str = "") -> Path:
    """Put stub ``sacct`` and ``squeue`` first on PATH; ``sacct`` prints ``sacct`` text, ``squeue`` its own."""
    stub, binary = tmp / "stub", tmp / "bin"
    stub.mkdir(exist_ok=True)
    binary.mkdir(exist_ok=True)
    (stub / "sacct.txt").write_text(sacct)
    (stub / "squeue.txt").write_text(squeue)
    for name, body in STUBS.items():
        (binary / name).write_text("#!/bin/bash\n" + body)
        (binary / name).chmod(0o755)
    monkeypatch.setenv("KP_STUB", str(stub))
    monkeypatch.setenv("PATH", f"{binary}{os.pathsep}{os.environ['PATH']}")
    return stub


def sacct_line(jid: str, name: str, state: str, exit_: str = "0:0", node: str = "compute-0") -> str:
    return f"{jid}|{name}|{state}|{exit_}|00:10:00|{node}\n"


def write_jobs(out: Path, rows: list[tuple[str, ...]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.tsv").write_text("".join("\t".join(r) + "\n" for r in rows))


def write_json(path: Path, doc: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


def write_log(out: Path, name: str, jid: str, text: str) -> Path:
    p = out / f"{name}_{jid}.log"
    p.write_text(text)
    return p
