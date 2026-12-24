"""A script that hides the GPUs to run CPU-only must also dictate CPU.

``CUDA_VISIBLE_DEVICES=""`` only hides the devices. Under the accelerated-run contract a heavy
pipeline on a host without an accelerator raises unless the user dictated CPU, and the way to
do that in an environment is ``FORCE_CPU=true``. A lane that exports only the first passes on a
GPU box (where something else un-hides nothing) and fails on the cluster, so it is checked here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
_HIDES = re.compile(r'^\s*export\s+CUDA_VISIBLE_DEVICES=""', re.M)
_FORCES = re.compile(r"\bFORCE_CPU=(?:true|1|yes)\b", re.I)


def scripts_that_hide_gpus_without_forcing_cpu(paths) -> list[str]:
    return [
        str(p)
        for p in paths
        if (text := p.read_text(errors="ignore"))
        and _HIDES.search(text)
        and not _FORCES.search(text)
    ]


def _lane_scripts() -> list[Path]:
    return sorted(
        p
        for root in ("scripts/ci", "scripts/data", "scripts/training", "scripts/preprocessing")
        for pattern in ("*.sbatch", "*.sh")
        for p in (REPO / root).rglob(pattern)
    )


def test_every_cpu_lane_dictates_cpu_not_only_hides_the_gpus() -> None:
    offenders = scripts_that_hide_gpus_without_forcing_cpu(_lane_scripts())
    assert offenders == [], f'export FORCE_CPU=true beside CUDA_VISIBLE_DEVICES="": {offenders}'


def test_the_scan_sees_the_lanes_it_is_meant_to_guard() -> None:
    hiding = [p for p in _lane_scripts() if _HIDES.search(p.read_text(errors="ignore"))]
    assert any(p.name == "run_cpu_tests_array.sbatch" for p in hiding)


@pytest.mark.parametrize(
    ("body", "flagged"),
    [
        ('export CUDA_VISIBLE_DEVICES=""\n', True),
        ('export CUDA_VISIBLE_DEVICES=""\nexport FORCE_CPU=true\n', False),
        ('export CUDA_VISIBLE_DEVICES="" FORCE_CPU=true OMP_NUM_THREADS=4\n', False),
        ('export CUDA_VISIBLE_DEVICES="0,1"\n', False),
        ('# export CUDA_VISIBLE_DEVICES=""\n', False),
        ('export CUDA_VISIBLE_DEVICES=""\nexport FORCE_CPU=false\n', True),
    ],
)
def test_planted_scripts(tmp_path: Path, body: str, flagged: bool) -> None:
    script = tmp_path / "lane.sbatch"
    script.write_text(body)
    assert bool(scripts_that_hide_gpus_without_forcing_cpu([script])) is flagged
