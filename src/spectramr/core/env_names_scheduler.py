"""Env-var names of the scheduler and container identity (site-specific).

A section of the registry in :mod:`spectramr.core.env_names`, which re-exports
every name below and lists them in its ``__all__``.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# 9. Scheduler / container identity (site-specific — change these to move host)
# ─────────────────────────────────────────────────────────────────────────────
#
# (Section 8 in `.env.example` is the sim2rank tooling, which lives entirely
# under ``scripts/`` and so has no constant here — the numbering is kept in
# step with that file rather than made contiguous.)
# Read by ``infrastructure.execution.backends``, which carries the container
# image names as module-level defaults (``spectramr:v6.1``, ``spectramr.sif``).
# The Slurm account and mail address carry NO default -- both are site-specific,
# so there is no value this tree could ship that is correct anywhere but one
# cluster; an unresolved account is raised on at render time rather than
# guessed. ``infrastructure.orchestration.slurm_backend``, the second submitter
# that used to hardcode both and read no environment variable at all, now
# delegates to the same ``ResourceSpec`` resolver (#1146).
#
# Still open: ``#SBATCH`` directives written literally in ``*.sbatch`` files are
# parsed by Slurm rather than the shell, so no variable ever reaches them
# (#1145). Those files are internal and are not part of the public tree.

#: Slurm ``--account``. No default: an allocation name is site-specific, so
#: ``SlurmBackend.render_directives`` raises when this is unset rather than
#: emitting an ``--account`` line that sbatch rejects for an unrelated-looking
#: reason.
SPECTRAMR_SLURM_ACCOUNT = "SPECTRAMR_SLURM_ACCOUNT"
#: Slurm ``--partition``. No default — when unset, ``backends.py`` omits the
#: flag entirely and the cluster's own default partition applies.
SPECTRAMR_SLURM_PARTITION = "SPECTRAMR_SLURM_PARTITION"
#: Docker image tag for the container execution backend.
SPECTRAMR_DOCKER_IMAGE = "SPECTRAMR_DOCKER_IMAGE"
#: Slurm ``--mail-user`` for campaign-generated job scripts. No default -- when
#: unset the ``#SBATCH --mail-user`` line is omitted entirely and Slurm applies
#: its own policy, which is the correct behaviour for anyone who is not this
#: site's original author.
SPECTRAMR_SLURM_MAIL_USER = "SPECTRAMR_SLURM_MAIL_USER"
#: Apptainer/Singularity ``.sif`` image for the container execution backend.
SPECTRAMR_APPTAINER_SIF = "SPECTRAMR_APPTAINER_SIF"


__all__ = [
    "SPECTRAMR_APPTAINER_SIF",
    "SPECTRAMR_DOCKER_IMAGE",
    "SPECTRAMR_SLURM_ACCOUNT",
    "SPECTRAMR_SLURM_MAIL_USER",
    "SPECTRAMR_SLURM_PARTITION",
]
