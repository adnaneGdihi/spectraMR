"""Required axes, spatial rank."""

from spectramr.config.settings import TrainingSettings
from spectramr.domain.workflows.declaration import declared_regime, declared_spatial_rank
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class WorkflowAxisHealthChecks:
    """Required axes, spatial rank."""

    def check_workflow_required_axes(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject a regime whose required axes the data cannot expose.

        The machine-readable form of pitfall #19 ("hypothesis untestable on
        this data"): ``mri_functional`` needs a ``TEMPORAL`` axis, but
        ``dataset_type: image`` exposes none — that arm can never test its
        hypothesis. The check fires only when the ``dataset_type``'s axis
        exposure is *known*; an arm that neither declares nor is annotated is
        skipped, never guessed.

        Axes are resolved DECLARED-first: ``data.bart.bart_dim_map`` is a
        per-arm, schema-validated statement of what the acquisition carries, and
        it outranks the per-type annotation in
        ``spectramr.data.axis_exposure``. That ordering is what made the
        rule reach ``bart_kspace`` at all -- its axes differ between arms, so it
        has no table row and every one of its arms used to skip.
        """
        name = declared_regime(config)
        if name is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_required_axes",
                message="No workflow declared; required-axes check skipped.",
                severity="info",
            )

        from spectramr.data.axis_exposure import (
            declared_axes_for,
            resolve_axes_for,
        )
        from spectramr.domain.workflows import WORKFLOW_PROFILES

        profile = WORKFLOW_PROFILES.get(name)
        required = profile.required_axes if profile else frozenset()
        if not required:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_required_axes",
                message=f"Regime {name.value!r} requires no non-spatial axes.",
                severity="info",
            )

        data_cfg = getattr(config, "data", None)
        dataset_type = getattr(data_cfg, "dataset_type", None)
        # A per-arm DECLARATION outranks the per-type annotation. ``bart_dim_map``
        # is validated by BartConfigSchema and describes THIS arm's acquisition;
        # DATASET_TYPE_AXES generalises over a whole corpus. ``bart_kspace`` has no
        # row in that table and cannot be given one — its arms disagree about which
        # axes they carry — so before this composition every bart arm SKIPPED,
        # which is why the rule never saw the one fact it exists to consume.
        # One resolver, shared with the batch contract (``TrainingBatch.axes``).
        # The composition used to be inlined right here; a second hand-written
        # copy is how the audit and the tensor start disagreeing about the same
        # arm. ``declared_axes_for`` is still called separately, but only to
        # NAME the route in the message -- it does not decide the answer.
        exposed = resolve_axes_for(data_cfg)
        declared = declared_axes_for(data_cfg)
        source = (
            "declared in data.bart.bart_dim_map"
            if declared is not None
            else f"annotated for dataset_type={dataset_type!r}"
        )
        if exposed is None:
            # Unannotated dataset_type and no per-arm declaration — cannot vouch
            # for its axes, so skip.
            return HealthCheckResult(
                passed=True,
                check_name="workflow_required_axes",
                message=(
                    f"dataset_type={dataset_type!r} has no declared axis "
                    "exposure; required-axes check skipped."
                ),
                severity="info",
            )

        # ANY of the required axes satisfies the regime, which is what this
        # check's own error message has always said ("expose none of them").
        # It computed ``required - exposed`` -- an all-of test -- and the two
        # agreed only because every profile declared 0 or 1 axis. That stopped
        # being true when ``mri_quantitative`` came to mean "echo OR flip_angle"
        # (#1020). See WorkflowProfile.required_axes.
        if not (required & exposed):
            missing_names = sorted(a.value for a in required)
            return HealthCheckResult(
                passed=False,
                check_name="workflow_required_axes",
                message=(
                    f"Regime {name.value!r} requires axes {missing_names} but "
                    f"the axes {source} expose none of them — the arm's "
                    "hypothesis is untestable on this data (pitfall #19)."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.regime", "data.dataset_type"],
                fix_hint=(
                    f"Use a dataset_type that exposes {missing_names} (e.g. a "
                    "temporal/multi-echo/spectral dataset), declare the axis in "
                    "data.bart.bart_dim_map if this is a BART acquisition that "
                    "really carries it, or pick a regime whose required axes "
                    "this data provides."
                ),
            )

        return HealthCheckResult(
            passed=True,
            check_name="workflow_required_axes",
            message=(
                # Name what SATISFIED the requirement, not the whole required
                # set: under any-of semantics those differ, and printing the set
                # would tell a B1+ arm it declares an echo axis it does not have.
                f"The axes {source} include "
                f"{sorted(a.value for a in (required & exposed))}, which "
                f"satisfies {name.value!r} (needs any of "
                f"{sorted(a.value for a in required)})."
            ),
            severity="info",
        )

    def check_workflow_spatial_rank(self, config: TrainingSettings) -> HealthCheckResult:
        """Reconcile three statements of spatial rank, in order of cost.

        ``mri_functional`` is a rank-3 regime (3-D volume over time); declaring
        it on ``dataset_type: 2d`` is incoherent.

        There are three sources, not two, since ``workflow.spatial_rank`` became
        declarable: the regime's ``spatial_ranks``, the rank the ``dataset_type``
        provides, and the rank the author *claims*. They are checked in that
        order, and the order matters — the declared-vs-profile comparison needs
        neither the dataset nor its annotation, so it must happen **before** the
        "unannotated ``dataset_type`` → skip" branch. Putting it after would let
        an unannotated dataset swallow an outright contradiction (``regime:
        mri_functional`` + ``spatial_rank: 2``), which is precisely the shape of
        error a declared field exists to catch.

        Declared-vs-dataset is the most interesting of the three: an arm
        claiming rank 3 while feeding 2-D slices is a claim the run will quietly
        fail to honour.
        """
        name = declared_regime(config)
        if name is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_spatial_rank",
                message="No workflow declared; spatial-rank check skipped.",
                severity="info",
            )

        from spectramr.data.dataset_type_domains import spatial_rank_for
        from spectramr.domain.workflows import WORKFLOW_PROFILES

        profile = WORKFLOW_PROFILES.get(name)
        ranks = profile.spatial_ranks if profile else frozenset()
        declared = declared_spatial_rank(config)

        if declared is not None and ranks and declared not in ranks:
            return HealthCheckResult(
                passed=False,
                check_name="workflow_spatial_rank",
                message=(
                    f"workflow.spatial_rank={declared} is not one of "
                    f"{name.value!r}'s spatial ranks {sorted(ranks)}."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.regime", "workflow.spatial_rank"],
                fix_hint=(
                    f"Declare a rank in {sorted(ranks)}, pick a regime that "
                    "accepts this rank, or omit spatial_rank and let the "
                    "dataset determine it."
                ),
            )

        if not ranks:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_spatial_rank",
                message=f"Regime {name.value!r} declares no spatial-rank constraint.",
                severity="info",
            )

        data_cfg = getattr(config, "data", None)
        dataset_type = getattr(data_cfg, "dataset_type", None)
        rank = spatial_rank_for(dataset_type)
        if rank is None:
            return HealthCheckResult(
                passed=True,
                check_name="workflow_spatial_rank",
                message=(
                    f"dataset_type={dataset_type!r} has no declared spatial "
                    "rank; spatial-rank check skipped."
                    + (
                        f" workflow.spatial_rank={declared} satisfies "
                        f"{name.value!r} ranks {sorted(ranks)}."
                        if declared is not None
                        else ""
                    )
                ),
                severity="info",
            )

        if declared is not None and declared != rank:
            return HealthCheckResult(
                passed=False,
                check_name="workflow_spatial_rank",
                message=(
                    f"Arm declares workflow.spatial_rank={declared}, but "
                    f"dataset_type={dataset_type!r} provides rank {rank}. The "
                    "data cannot honour the claim."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.spatial_rank", "data.dataset_type"],
                fix_hint=(
                    f"Use a dataset_type of rank {declared}, or declare "
                    f"spatial_rank: {rank} to match the data."
                ),
            )

        if rank not in ranks:
            return HealthCheckResult(
                passed=False,
                check_name="workflow_spatial_rank",
                message=(
                    f"Regime {name.value!r} requires spatial rank in "
                    f"{sorted(ranks)} but dataset_type={dataset_type!r} provides "
                    f"rank {rank}."
                ),
                severity="error",
                category="workflow",
                yaml_keys=["workflow.regime", "data.dataset_type"],
                fix_hint=(
                    f"Use a dataset_type of rank {sorted(ranks)}, or pick a "
                    "regime that accepts this data's rank."
                ),
            )

        return HealthCheckResult(
            passed=True,
            check_name="workflow_spatial_rank",
            message=(
                f"dataset_type={dataset_type!r} (rank {rank}) satisfies "
                f"{name.value!r} ranks {sorted(ranks)}."
            ),
            severity="info",
        )
