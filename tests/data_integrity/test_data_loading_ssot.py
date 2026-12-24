"""SSOT guard: data loading must route through ``src/data/``.

CLAUDE.md pitfall #11 mandates that any code turning a file (``.h5``,
``.pt``, ``.nii.gz``, ``.npy``, ``.pkl``) into a ``torch.utils.data.Dataset``
or ``DataLoader`` must live under ``src/data/``.

This test pins the current state of forbidden file-load patterns
outside ``src/data/``. The intent:

- **New violations fail the test immediately** (regression guard).
- **Fixing an allowlisted violation also fails** the test (force the
  fixer to update this allowlist, so the documentation stays honest).

Allowlist categories (legitimate, not pipeline data loading):

- Physics helpers loading static config-like artifacts (coil-sensitivity
  maps, sampling patterns) — not Dataset construction.
- Checkpoint service loading model weights (not data).
- CLI utilities + reporting plotters that operate on artifacts after
  training, not during it.
- Docstring examples (we look for the actual call site, but accept
  files whose only hits are in docstrings).

Phase-1 targets (planned removals, currently allowlisted with the
``"phase1_target"`` marker so the test reminds us to remove them when
the eval bypass is plugged):

- ``src/infrastructure/orchestration/campaign_evaluator.py``
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


class Violation(NamedTuple):
    path: str  # repo-relative
    pattern: str  # the matched pattern


# ── Forbidden patterns (data-load primitives) ───────────────────────────────

_PATTERNS = [
    r"\bnib\.load\(",
    r"\bnibabel\.load\(",
    r"\bh5py\.File\(",
    r"\bpickle\.load\(",
    r"\bnp\.load\(",
    # torch.load is mostly checkpoints — covered by checkpoint allowlist
]


# ── Allowlist: file → reason. Entries here intentionally permit the pattern.
# Phase-1 targets are flagged so the fix landing in Phase 1 will trip the test.

_ALLOWLIST: dict[str, str] = {
    # Domain helpers using optional imports.
    "src/spectramr/domain/entities/entities_3d.py": "Sphinx doctest example (>>> nib.load) — not executable code",

    # (Checkpoint service uses pickle.loads on bytes, not pickle.load on a
    # file handle — not matched by the current patterns. No allowlist entry
    # needed.)

    # Reporting plotters operate on already-trained-artifacts (post-hoc).
    "src/spectramr/infrastructure/reporting/cases/loader.py": "reads the per-case .npz a finished run wrote, for report figures",
    "src/spectramr/infrastructure/reporting/pipeline.py": "reads a finished run's q-map .npz for one report figure",
    "src/spectramr/infrastructure/reporting/hub/embedding_assets.py": "reads the validation embedding .npz a finished run wrote, for the run page",

    # CLI tools / utilities — not part of the training pipeline.
    "src/spectramr/tools/cluster_explorer.py": "CLI utility for cluster filesystem inspection",
    "src/spectramr/shared/utils/preprocessing_qc.py": "QC tool — operates on artifacts post-preprocessing",
    "src/spectramr/cli/audit_plan_novel_cli.py": "ad-hoc audit CLI: loads precomputed sample tensors / scores (not training data)",

    # Diagnostic block — loads pre-trained statistical model, not data.
    "src/spectramr/models/blocks/metric_sfc.py": "loads pre-trained SFC metric model parameters",

    # ─── Phase 1 (LANDED) — campaign_evaluator's data sites are now ───
    # routed through src/data/builders/eval_dataset_builder.py. Only the
    # pkl manifest load remains, which is config per Amendment C of the
    # data-layer unification plan.
    "src/spectramr/infrastructure/orchestration/campaign_evaluator.py": "pickle.load on manifest (paths/config, not MRI data — Amendment C)",
}


def _grep_pattern(pattern: str) -> list[Violation]:
    """Use git-grep to find ``pattern`` in ``src/``; return repo-relative hits."""
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "grep",
                "-n",
                "-E",
                pattern,
                "--",
                "src/spectramr/",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("git not available")
    if result.returncode not in (0, 1):  # 1 = no matches; both are fine
        pytest.skip(f"git grep failed: {result.stderr.strip()}")
    hits: list[Violation] = []
    for line in result.stdout.splitlines():
        if not line:
            continue
        path = line.split(":", 1)[0]
        # Filter out anything that lives under src/data/ — that's the SSOT.
        if path.startswith("src/spectramr/data/"):
            continue
        # Filter out tests directory (mirrored grep often misses but be safe).
        if "/tests/" in path or path.startswith("tests/"):
            continue
        hits.append(Violation(path=path, pattern=pattern))
    return hits


# ── Tests ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("pattern", _PATTERNS)
def test_no_unallowlisted_data_loading(pattern: str) -> None:
    """For each forbidden pattern, fail if any unallowlisted file uses it."""
    hits = _grep_pattern(pattern)
    unallowed = [h for h in hits if h.path not in _ALLOWLIST]
    if unallowed:
        msg_lines = [
            f"Forbidden data-load pattern {pattern!r} appears outside "
            f"src/spectramr/data/ in unallowlisted files (CLAUDE.md #11):",
        ]
        for h in unallowed:
            msg_lines.append(f"  - {h.path}")
        msg_lines.append(
            "\nFix options:\n"
            "  (a) route the load through src/data/ (preferred — file becomes\n"
            "      a Dataset), OR\n"
            "  (b) if the file is legitimately a physics/IO/CLI helper, add\n"
            "      it to _ALLOWLIST in this test with a reason."
        )
        pytest.fail("\n".join(msg_lines))


def test_allowlist_entries_are_still_relevant() -> None:
    """Every allowlist entry must still match at least one forbidden pattern.

    When a Phase-1 (or later) refactor removes a load from an
    allowlisted file, this test trips — forcing the fixer to delete
    the stale allowlist entry. Keeps the allowlist honest.
    """
    all_hits: set[str] = set()
    for pat in _PATTERNS:
        for h in _grep_pattern(pat):
            all_hits.add(h.path)
    stale: list[str] = []
    for entry, reason in _ALLOWLIST.items():
        if entry not in all_hits:
            stale.append(f"  - {entry}  (reason: {reason})")
    if stale:
        pytest.fail(
            "Stale _ALLOWLIST entries — these files no longer match any "
            "forbidden pattern. Remove them from _ALLOWLIST:\n"
            + "\n".join(stale)
        )


def test_no_phase_target_waivers_remain() -> None:
    """Both planned removals landed, so no ``phase*_target`` waiver may come back.

    ``campaign_evaluator`` routes its data sites through ``eval_dataset_builder``
    and ``pipelines/infer.py`` no longer matches a forbidden pattern.
    """
    targets = [e for e, reason in _ALLOWLIST.items() if "_target" in reason]
    assert not targets, f"phase-target waivers reintroduced: {targets}"
