"""IDENTITY_PATHS, results_relative, identity agree."""

from pathlib import PurePath

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult

#: The config paths that decide WHERE one arm's artifacts land. Every one is
#: read on a production path -- ``bootstrap.py`` resolves the log sink and the
#: metrics directory, and ``training.output_dir`` is read at hundreds of sites --
#: which is what makes a disagreement between them a defect a run can act on.
#:
#: Checkpoints are not a member: they always land in ``<training.output_dir>/
#: checkpoints``, so they cannot disagree with it (#2842).
#:
#: ``logging.identity.experiment`` looks like a sixth member and deliberately
#: is not one. Nothing under ``src/`` consumes it: the only two mentions are a
#: ``renames.py`` row and an entry in
#: ``paired_arms_diff_paths.DEFAULT_DIFF_PATHS``, which is the allow-list of
#: paths two paired arms may legitimately DIFFER on. Comparing a path that is
#: written against a label that is never read would report a disagreement no run
#: can act on. It is missing from ``KNOWN_UNCONSUMED`` only because that ledger
#: matches a key's LEAF token and ``experiment`` is spelled all over ``src/``
#: (#1925); the unread knob itself is filed separately, not enforced here.
#:
#: This tuple is the single owner (non-negotiable 17).
#: ``scripts/ci/check_identity_paths_unique.py`` imports it rather than keeping a
#: second copy, so the corpus-wide gate and the per-config check below can never
#: drift about what counts as an identity path.
IDENTITY_PATHS: tuple[str, ...] = (
    "training.output_dir",
    "logging.sinks.dir",
    "loss_logging.output_dir",
    "loss_logging.csv_path",
    "metrics.output_dir",
)


#: The results-root convention :meth:`check_output_dir_convention` enforces on
#: ``training.output_dir``. ``cli/profile_paths.CONVENTION_PARTS`` already
#: derives its copy from this module rather than becoming a second owner.
RESULTS_PREFIX = "experiments/results/"


def results_relative(path: str) -> str:
    """``path`` from its ``experiments/results/`` segment on, else ``path`` unchanged.

    The campaign orchestrator resolves its base dir, so a run it launches carries an
    absolute ``<root>/experiments/results/...`` that is on-convention all the same.
    """
    pure = PurePath(path)
    if not pure.is_absolute():
        return path
    anchor = tuple(RESULTS_PREFIX.strip("/").split("/"))
    for i in range(len(pure.parts) - len(anchor) + 1):
        if pure.parts[i : i + len(anchor)] == anchor:
            return "/".join(pure.parts[i:])
    return path


class IdentityPathHealthChecks:
    """IDENTITY_PATHS, results_relative, identity agree."""

    def check_identity_paths_agree(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Every identity path under ``experiments/results/`` names ONE experiment.

        :meth:`check_output_dir_convention` is a *prefix* test: it accepts
        ``experiments/results/<anything>`` and never asks whether ``<anything>``
        is this arm's own name. That blind spot is not hypothetical. It is
        recorded next door in :class:`spectramr.cli.profile_paths.ProfilePaths`,
        where a profiling run wrote checkpoints, metrics and provenance on top
        of the very arm it was measuring, and "the child's own config-health run
        reported the injected path as on-convention", leaving a profiling run
        and a real run indistinguishable after the fact.

        This is deliberately a SIBLING check rather than a fourth clause inside
        that one (non-negotiable 17): the prefix rule and the agreement rule
        fail for different reasons, quote different keys, and want different
        fix hints.

        **What it can and cannot see.** A single config is all this checker may
        read -- ``__init__`` takes no ``config_path`` by design -- so the
        question it can answer is *internal* consistency: an arm whose
        ``training.output_dir`` says ``foo`` while its checkpoints, logs and
        metrics say ``bar`` splits its own artifacts across two trees. It cannot
        see that two DIFFERENT arms name the same tree; that needs corpus
        knowledge and is owned by ``scripts/ci/check_identity_paths_unique.py``.

        **Scope.** Only values under ``experiments/results/`` are compared. A
        path left CWD-relative is a different defect with its own issue, and
        folding it in would fire on much of the corpus and get this check
        baselined and ignored.

        Severity is ``warning``: the arm trains, so this is not fatal, but
        ``audit`` is ``--strict`` and warnings exit 2 (non-negotiable 4).
        """
        check_name = "identity_paths_agree"
        by_segment: dict[str, list[str]] = {}
        for dotted in IDENTITY_PATHS:
            value = self._attr_path_get(config, tuple(dotted.split(".")))
            if value is None:
                continue
            text = results_relative(str(value).strip())
            if not text.startswith(RESULTS_PREFIX):
                continue
            rest = text[len(RESULTS_PREFIX) :].strip("/")
            if not rest:
                continue
            by_segment.setdefault(rest.split("/")[0], []).append(dotted)

        if len(by_segment) < 2:
            named = next(iter(by_segment), None)
            return HealthCheckResult(
                True,
                check_name,
                (
                    f"every identity path under {RESULTS_PREFIX} names '{named}'."
                    if named is not None
                    else f"no identity path points under {RESULTS_PREFIX}."
                ),
                "info",
            )

        rendered = "; ".join(
            f"'{segment}' <- {', '.join(sorted(keys))}"
            for segment, keys in sorted(by_segment.items())
        )
        return HealthCheckResult(
            False,
            check_name,
            (
                f"this arm's identity paths name {len(by_segment)} different "
                f"experiments, so its artifacts split across {len(by_segment)} "
                f"trees under {RESULTS_PREFIX}: {rendered}. Whichever segment is "
                f"wrong, part of this run lands in another arm's directory, "
                f"where nothing distinguishes it from that arm's own outputs "
                f"afterwards."
            ),
            "warning",
            category="identity_paths_disagree",
            yaml_keys=sorted(key for keys in by_segment.values() for key in keys),
            fix_hint=(
                f"Point every listed key at the same "
                f"{RESULTS_PREFIX}<experiment_name>. If the split is deliberate, "
                f"add a tests/ regression saying so -- no reader can tell it "
                f"from a copy-paste that kept the template's name."
            ),
        )
