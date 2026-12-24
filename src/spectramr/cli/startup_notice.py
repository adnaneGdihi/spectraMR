"""The one-line stderr notice that a heavy verb is about to import PyTorch."""

import os
import sys

# Subcommands whose first action imports PyTorch + the model registry
# (transitively monai / torchio) — tens of seconds on a cold process. Light
# verbs (``doctor``, ``campaign``, ``regulatory``, ``launch``) stay quiet because
# they don't pull the heavy graph. Names match the ``dest="command"`` subparser
# strings registered in ``build_parser``.
HEAVY_STARTUP_COMMANDS = frozenset(
    {
        "train",
        "sanity_check",
        "ablation",
        "infer",
        "experiment",
        "train-distributed",
        "predict",
        "benchmark",
        "bench",
        "export",
        "list-features",
        "audit",
        "hpo",
        "report",
        "meta-evaluate",
        "profile",
        "verify-run",
        "model-card",
        "checkpoint-op",
    }
)


def emit_startup_notice(command: str | None) -> bool:
    """Make the (unavoidable) first heavy import legible instead of a silent hang.

    The first ``train`` / ``audit`` / … in a fresh process must import PyTorch
    and the model registry; cold, that is tens of seconds during which the
    terminal looks frozen — the "after the import line it waits for a whole
    minute" report. We print ONE concise line to STDERR (never stdout, so
    ``audit --json | jq`` stays parseable) just before dispatch, so the wait is
    explained rather than mysterious.

    Quiet by design when the verb is lightweight, or when the batch-mode flags
    ``SPECTRAMR_QUIET`` / ``SPECTRAMR_SUPPRESS_CLINICAL_WARNING`` are set (the same
    switch that silences the clinical banner also silences this). Returns whether
    the notice was emitted so the gating is unit-testable.

    Also quiet on a non-zero rank. This is a bare ``print``, not a log record,
    so the root-logger clamp in ``quiet_secondary_ranks`` cannot reach it -- it
    needs its own gate, or a 4-GPU launch prints the same "importing PyTorch"
    line four times before anything else happens.
    """
    if command not in HEAVY_STARTUP_COMMANDS:
        return False
    if os.environ.get("SPECTRAMR_QUIET") or os.environ.get("SPECTRAMR_SUPPRESS_CLINICAL_WARNING"):
        return False
    from spectramr.core import env as _env

    if _env.is_secondary_rank():
        return False
    print(
        f"⏳ spectramr {command}: importing PyTorch + model registry "
        f"(first call in a fresh process is slow, ~30-60 s)...",
        file=sys.stderr,
        flush=True,
    )
    return True
