"""Harness for the ``kspace_program.py`` Slurm tests: the printed script run under bash with stub clients.

The stubs log their arguments under ``$KP_STUB``. ``sbatch`` keeps a queue file of ``<id> <comment>`` rows
(``squeue -o '%i %k'`` prints it plus rows of another run and of a campaign), so adoption, duplicates and
the sweep are exercised against what a real queue would show.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "kspace_filling" / "kspace_program.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("kspace_program_harness", SCRIPT)
kp = importlib.util.module_from_spec(SPEC)
sys.modules["kspace_program_harness"] = kp
SPEC.loader.exec_module(kp)

TIMEOUT = "sbatch: error: Batch job submission failed: Socket timed out on send/recv operation"
INVALID = "sbatch: error: Batch job submission failed: Invalid feature specification"
SQUEUE_TIMEOUT = "squeue: error: slurm_load_jobs error: Socket timed out on send/recv operation"
REAL_SLEEP = shutil.which("sleep")
STUBS = {
    "git": r"""
echo "git $*" >> "$KP_STUB/git.log"
case "$*" in
  "rev-parse --abbrev-ref HEAD") echo "${KP_BRANCH:-dev}" ;;
  "rev-parse origin/dev") echo "${KP_ORIGIN:-aaa}" ;;
  "rev-parse HEAD") echo aaa ;;
  "merge-base --is-ancestor"*) exit "${KP_ANCESTOR:-0}" ;;
esac
exit 0
""",
    "spectramr": 'echo "spectramr $*" >> "$KP_STUB/spectramr.log"\n',
    "sbatch": r"""
echo "$*" >> "$KP_STUB/sbatch.log"
n=$(wc -l < "$KP_STUB/sbatch.log")
if [ -s "$KP_STUB/late" ]; then cat "$KP_STUB/late" >> "$KP_STUB/queue"; : > "$KP_STUB/late"; fi
mode=$(sed -n "${n}p" "$KP_STUB/plan"); mode=${mode:-ok}
for a in "$@"; do case "$a" in --comment=*) tag=${a#--comment=} ;; esac; done
case "$mode" in
  ok|cluster|lost) echo "$((1000 + n)) $tag" >> "$KP_STUB/queue" ;;
  late) echo "$((1000 + n)) $tag" >> "$KP_STUB/late" ;;
esac
case "$mode" in
  ok) echo "$((1000 + n))" ;;
  cluster) echo "$((1000 + n));clusterA" ;;
  timeout|lost|late) echo "$KP_TIMEOUT" >&2; exit 1 ;;
  invalid) echo "$KP_INVALID" >&2; exit 1 ;;
  hang) touch "$KP_STUB/hanging"; exec "$REAL_SLEEP" 60 ;;
esac
""",
    "squeue": r"""
echo "$*" >> "$KP_STUB/squeue.log"
n=$(wc -l < "$KP_STUB/squeue.log")
case "$*" in
  *"%i %k"*)
    [ "${KP_SQUEUE_K:-}" = timeout ] && { echo "$KP_SQUEUE_TIMEOUT" >&2; exit 1; }
    cat "$KP_STUB/queue" "$KP_STUB/foreign" 2>/dev/null
    run=$(grep -o -m1 'comment=kp:[0-9.]*' "$KP_STUB/sbatch.log" | head -1 | sed 's/comment=//')
    [ -z "${KP_FOREIGN_EXT:-}" ] || [ -z "$run" ] || echo "999 ${run}1:x"
    exit 0 ;;
esac
case "${KP_SQUEUE:-empty}" in
  pending) echo "4242 $KP_REPO" ;;
  pending_below) echo "4243 $KP_REPO/experiments" ;;
  foreign) printf '4343 /elsewhere\n4344 %s_wt_x\n4345 %s\n' "$KP_REPO" "$(dirname "$KP_REPO")" ;;
  timeout) echo "$KP_SQUEUE_TIMEOUT" >&2; exit 1 ;;
  flaky) if [ "$n" -eq 1 ]; then echo "$KP_SQUEUE_TIMEOUT" >&2; exit 1; fi ;;
esac
""",
    "scancel": r"""
echo "$*" >> "$KP_STUB/scancel.log"
case "${KP_SCANCEL:-ok}" in
  fail) echo "scancel: error: Kill job error on job id $1: Socket oops" >&2; exit 1 ;;
  finished) echo "scancel: error: Kill job error on job id $1: Job/step already completing or completed" >&2; exit 1 ;;
esac
""",
    "sleep": 'echo "$*" >> "$KP_STUB/sleep.log"\n',
    "python3": "exit 1\n",
}
FOREIGN = "555 kp:20200101000000.1:p22\n777 campaign_array\n888 kp:20200101000000.1:x\n"
DISCOVER = ["phase2", "discover"]
P22 = ["phase2", "p22"]
PREFLIGHT = ["preflight"]


@dataclass
class Run:
    code: int
    err: str
    stub: Path
    out: Path

    def log(self, name: str) -> list[str]:
        f = self.stub / f"{name}.log"
        return f.read_text().splitlines() if f.exists() else []

    @property
    def jobs(self) -> list[str]:
        f = self.out / "jobs.tsv"
        return f.read_text().splitlines() if f.exists() else []

    @property
    def slept(self) -> int:
        return sum(int(x) for x in self.log("sleep"))


def prepare(tmp_path: Path, step: list[str], plan: list[str], mutate=None, **env: str):
    """Write the printed script and the stub environment; return ``(script, env, stub dir, out dir)``."""
    stub, out, binary = tmp_path / "stub", tmp_path / "out", tmp_path / "bin"
    for d in (stub, binary, tmp_path / "venv" / "bin"):
        d.mkdir(parents=True, exist_ok=True)
    (tmp_path / "venv" / "bin" / "activate").write_text("")
    (stub / "foreign").write_text(FOREIGN)
    (stub / "plan").write_text("".join(m + "\n" for m in plan))
    for name, body in STUBS.items():
        (binary / name).write_text("#!/bin/bash\n" + body)
        (binary / name).chmod(0o755)
    venv = str(tmp_path / "venv")
    base = [
        "--out",
        str(out),
        "--repo",
        str(REPO),
        "--results-root",
        "res",
        "--venv",
        venv,
        "--dry-run",
    ]
    _, lines = kp.build_script([*base, *step])
    text = "\n".join(lines) + "\n"
    if mutate:
        mutated = mutate(text)
        assert mutated != text, "the mutation did not change the script"
        text = mutated
    out.mkdir(exist_ok=True)
    script = out / "step.sh"
    script.write_text(text)
    full = {
        **os.environ,
        "PATH": f"{binary}:{os.environ['PATH']}",
        "KP_STUB": str(stub),
        "REAL_SLEEP": REAL_SLEEP,
        "KP_TIMEOUT": TIMEOUT,
        "KP_INVALID": INVALID,
        "KP_SQUEUE_TIMEOUT": SQUEUE_TIMEOUT,
        "KP_REPO": str(REPO),
        **env,
    }
    return script, full, stub, out


def run(tmp_path: Path, step: list[str], plan: list[str], mutate=None, **env: str) -> Run:
    script, full, stub, out = prepare(tmp_path, step, plan, mutate, **env)
    r = subprocess.run(
        ["bash", str(script)], env=full, capture_output=True, text=True, timeout=60, check=False
    )
    return Run(r.returncode, r.stderr, stub, out)
