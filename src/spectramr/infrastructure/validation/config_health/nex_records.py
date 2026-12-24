"""M4Raw NEX target mode, slice records queue."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult

#: The ONE ``data.target_mode`` that complex-averages phase-incoherent M4Raw
#: repetitions and so cancels signal. Named positively, because the alternative
#: -- an allowlist of the acceptable modes -- is a second owner of the schema's
#: ``target_mode`` vocabulary and drifts from it in silence: this module listed
#: ``("phase_aligned_mean", "rep_pair")`` when ``r2r`` joined the Literal, and an
#: r2r arm was consequently told it "declares data.target_mode: complex_mean
#: explicitly", naming a value it does not declare. Every other member is
#: coherent by construction -- ``phase_aligned_mean`` aligns before averaging,
#: ``rep_pair`` takes one already-aligned partner repetition, and ``r2r`` never
#: crosses repetitions at all -- so a mode added to the Literal is coherent
#: unless it is this one.
_INCOHERENT_NEX_TARGET_MODE = "complex_mean"


#: The dataset routes whose builder reads ``data.target_mode``. ``m4raw_triplet``
#: is not one: its builder hard-wires the registered trees' averaging.
_NEX_TARGET_MODE_ROUTES = frozenset({"m4raw"})


#: Routes whose builder fixes the target, and the ``target_mode`` the schema requires
#: them to declare (``DataConfigSchema._triplet_route_serves_phase_aligned_mean``).
#: Declaring that value states the route's fact; it is not an unread knob.
_PINNED_TARGET_MODE = {"m4raw_triplet": "phase_aligned_mean"}


class NexRecordHealthChecks:
    """M4Raw NEX target mode, slice records queue."""

    def check_m4raw_nex_target_mode_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """An ``m4raw`` arm must declare ``data.target_mode`` explicitly.

        M4Raw stores several **phase-incoherent** repetitions per anatomy, and
        the schema default ``complex_mean`` plain-averages them in complex
        k-space, which cancels signal: the "high-SNR" reference ends up below a
        single repetition, with scrambled phase (``.claude/rules/data.md``).
        The default is right for every other dataset, so it cannot be flipped;
        instead an ``m4raw`` arm that says nothing is an **error** (plan
        decision 15, scoped to the ``m4raw`` route by decision 17). An explicit
        ``complex_mean`` is a deliberate legacy comparison and stays advisory.

        Only ``model_fields_set`` separates a default nobody chose from an
        affirmative choice, since both resolve to ``complex_mean``. The
        complementary leg warns on ``target_mode`` declared on a route that
        never reads it (``m4raw_triplet``, ``kspace``; #1870), so the rule never
        demands the key where it would be inert. The vocabulary has one owner,
        the schema Literal: this check names only ``_INCOHERENT_NEX_TARGET_MODE``.
        """
        check_name = "m4raw_nex_target_mode_declared"
        data = getattr(config, "data", None)
        dataset_type = getattr(data, "dataset_type", None)
        if (
            data is not None
            and "target_mode" in data.model_fields_set
            and dataset_type not in _NEX_TARGET_MODE_ROUTES
            and _PINNED_TARGET_MODE.get(dataset_type) != data.target_mode
        ):
            # The complementary leg (#1870): only the NEX routes read target_mode.
            return HealthCheckResult(
                passed=False,
                check_name=check_name,
                message=(
                    f"data.target_mode: {data.target_mode} is declared on "
                    f"dataset_type={dataset_type!r}, which never reads it; only "
                    f"{sorted(_NEX_TARGET_MODE_ROUTES)} build a NEX target, so the "
                    "arm asserts a reference it does not train against."
                ),
                severity="warning",
                category="data",
                yaml_keys=["data.target_mode", "data.dataset_type"],
                fix_hint=(
                    "Delete data.target_mode, or move the arm to dataset_type: m4raw "
                    "if it really wants the NEX-averaged reference."
                ),
            )
        if data is None or dataset_type != "m4raw":
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message="n/a: not an m4raw arm (NEX averaging is m4raw-only).",
                severity="info",
                category="data",
            )

        declared = "target_mode" in data.model_fields_set
        mode = data.target_mode
        if declared and mode != _INCOHERENT_NEX_TARGET_MODE:
            # Phrased as "anything but complex_mean" on purpose -- see
            # ``_INCOHERENT_NEX_TARGET_MODE`` for why an allowlist here is a
            # second owner of the schema Literal, and for the r2r arm it
            # mislabelled while it was one.
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message=f"data.target_mode: {mode} (coherent NEX target).",
                severity="info",
                category="data",
                yaml_keys=["data.target_mode"],
            )

        detail = (
            # ``mode``, never a literal name -- printing a constant here is how
            # an r2r arm came to be told it had declared complex_mean. With the
            # guard above admitting every mode but ``complex_mean`` this branch
            # can no longer be reached by anything else, so the f-string is
            # insurance against that guard being narrowed again rather than a
            # difference any test can observe today (measured: swapping it back
            # for the constant turns nothing red).
            f"declares data.target_mode: {mode} explicitly"
            if declared
            else ("does not declare data.target_mode, so it takes the schema default complex_mean")
        )
        return HealthCheckResult(
            passed=False,
            check_name=check_name,
            message=(
                f"m4raw arm {detail}. Complex-averaging phase-incoherent "
                f"repetitions cancels signal: the NEX target ends up with LOWER "
                f"SNR than one repetition and corrupted phase, so validation "
                f"PSNR/SSIM grade against a degraded reference."
            ),
            severity="info" if declared else "error",
            category="data",
            yaml_keys=["data.target_mode"],
            fix_hint=(
                "Set data.target_mode: phase_aligned_mean. Use complex_mean only "
                "for a deliberate legacy comparison, and say so in the arm's "
                "metadata -- see .claude/rules/data.md 'M4Raw handling'."
            ),
        )

    def check_slice_level_records_queue_shape(self, config: TrainingSettings) -> HealthCheckResult:
        """``data.slice_level_records`` needs a depth-1 patch and one sample per record.

        The slice-level M4Raw route (#1757) indexes one record per (group,
        slice) and yields a depth-1 subject per record. Two config facts then
        decide whether the queue serves every slice exactly once per epoch:

        * ``sampling.patch_size`` depth must be 1. A deeper patch cannot be
          drawn from a depth-1 subject: at build time the queue's patch filter
          drops every record and the zero-batch guard raises. This reports the
          same failure before any data is opened.
        * ``samples_per_volume`` must be 1 unless the train sampler is ``full``
          (the no-queue bypass, where the knob is unread). ``tio.Queue`` draws
          that many patches from EVERY record per epoch; with a full-slice
          patch on M4Raw's 256 x 256 matrix they are identical copies of one
          slice, and a smaller patch is a k-space crop rather than an
          augmentation (``docs/troubleshooting.rst``). Either way the epoch
          double-samples.

        The effective values come from ``TorchIOQueueConfig.from_training_config``,
        the resolver the data pipeline director itself calls, so this check and
        the build cannot disagree about the ``samples_per_volume`` an arm that
        sets only the legacy ``sampling.*`` fields ends up with (non-negotiable
        17: one owner per resolved value).
        """
        check_name = "slice_level_records_queue_shape"
        data = getattr(config, "data", None)
        if data is None or getattr(data, "dataset_type", None) != "m4raw":
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message="n/a: not an m4raw arm (slice_level_records is m4raw-only).",
                severity="info",
                category="data",
            )
        if not data.slice_level_records:
            return HealthCheckResult(
                passed=True,
                check_name=check_name,
                message="n/a: data.slice_level_records is off (one record per group).",
                severity="info",
                category="data",
            )

        from spectramr.data.builders.queue_config import TorchIOQueueConfig

        try:
            queue = TorchIOQueueConfig.from_training_config(data)
        except Exception as exc:  # a resolver that refuses the config is the finding
            return HealthCheckResult(
                passed=False,
                check_name=check_name,
                message=(
                    "data.slice_level_records is on but the queue configuration could "
                    f"not be resolved: {type(exc).__name__}: {exc}"
                ),
                severity="error",
                category="data",
                yaml_keys=["data.slice_level_records", "data.sampling"],
                fix_hint="Fix the sampling/loader block the error names.",
            )

        patch = tuple(queue.patch_size)
        depth = int(patch[2]) if len(patch) >= 3 else 1
        problems: list[str] = []
        yaml_keys = ["data.slice_level_records"]
        if depth != 1:
            problems.append(
                f"sampling.patch_size={list(patch)} has depth {depth}; a slice record is a "
                "depth-1 subject, so the queue's patch filter would drop every record"
            )
            yaml_keys.append("data.sampling.patch_size")
        if queue.sampler_type == "full":
            spv_note = "train sampler 'full' bypasses the queue (samples_per_volume unread)"
        elif queue.samples_per_volume != 1:
            problems.append(
                f"samples_per_volume={queue.samples_per_volume} draws that many patches of "
                "the SAME slice per epoch (identical copies under a full-slice patch, "
                "k-space crops under a smaller one); a slice record serves one sample"
            )
            yaml_keys.extend(
                ["data.modes.train.sampler.samples_per_volume", "data.sampling.samples_per_volume"]
            )
            spv_note = ""
        else:
            spv_note = "samples_per_volume=1"

        if problems:
            return HealthCheckResult(
                passed=False,
                check_name=check_name,
                message="data.slice_level_records=true but " + "; ".join(problems) + ".",
                severity="error",
                category="data",
                yaml_keys=yaml_keys,
                fix_hint=(
                    "Give sampling.patch_size a depth of 1 and set "
                    "data.modes.train.sampler.samples_per_volume: 1 (or sampler type "
                    "'full'); an epoch then visits every slice once. Or drop "
                    "data.slice_level_records to keep the per-group index."
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name=check_name,
            message=(
                f"slice-level records: patch depth 1, {spv_note}; every slice is served "
                "once per epoch."
            ),
            severity="info",
            category="data",
            yaml_keys=yaml_keys,
        )
