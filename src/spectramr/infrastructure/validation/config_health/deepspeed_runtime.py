"""ZeRO ranks, ZenFlow accumulation."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class DeepSpeedRuntimeHealthChecks:
    """ZeRO ranks, ZenFlow accumulation."""

    def check_deepspeed_zero_stage_has_ranks_to_shard(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """ZeRO partitions ACROSS RANKS. At world size 1 it partitions nothing.

        The sibling check above asks whether the *stage* owns the state the arm
        wants offloaded. This asks the other half of the same question: whether
        there is anyone to shard it to. Every ZeRO stage divides state by world
        size, so at one rank stage 1/2/3 all reduce to plain single-process
        training -- while still paying for it. The engine builds the reduction
        buckets regardless (``reduce_bucket_size`` and ``allgather_bucket_size``
        default to 500 MB each), installs the gradient hooks, and runs the
        partitioning bookkeeping. Single-rank ZeRO is therefore not merely
        neutral: it is measurably worse than ``zero_stage: 0``, and it reports
        itself in the logs as sharding (``[DeepSpeed] engine initialised:
        zero_stage=2``) while sharding across exactly one process.

        **Advisory, never a gate, and the polarity is the whole design.** The
        resolved ``num_devices`` is almost never a declaration: it defaults to 1,
        and ``pipelines/distributed.py`` OVERWRITES both
        it and ``num_nodes`` from ``LOCAL_WORLD_SIZE`` on any ``train-distributed``
        launch, because those are observed facts about the **launch** rather than
        user intent. A warning here would therefore fire on every launcher-driven
        DeepSpeed arm in the corpus -- including ones that shard perfectly well at
        run time -- and no config edit could silence it, since the knob the
        warning pointed at is the one the launcher discards. Reading a defaulted
        value as a declaration is exactly the substitution the no-silent-default
        rule forbids, so this returns ``passed=True`` at ``info`` severity and
        contributes to neither ``report.passed`` nor ``report.warnings``.

        Two corrections to that reasoning, both from #1275. First, ``LOCAL_WORLD_SIZE``
        is what ``torchrun --nproc_per_node`` was *given*; it is not the size of the
        scheduler's grant, and the gap between the two is the whole of #1274 (a
        ``--gpus=4`` allocation running one rank reaches this check reporting a
        world size of 1 and is right to). Second, the "defaulted, not declared"
        rationale is a statement about the *audit* path: by the time ``train.py``
        runs this check the value has already been overwritten, so there it is a
        measured launch fact. The polarity still holds -- a measured 1 is not a
        config error either, and there is no YAML edit that answers it -- but it
        holds for a different reason on each surface.

        Visible without gating: the finding branch sets ``always_report``, so
        ``log_summary`` emits it on the train path. Without it the message existed
        only for ``audit``, which renders passing results; ``log_summary`` skips
        them, and the incident this check was written for printed
        ``Config Health: 141/141 checks passed`` and not one word of the diagnosis.

        What it is good for is the path where the declaration IS the world size:
        ``launch_distributed`` runs the arm inline when ``num_devices == 1 and
        num_nodes == 1`` (``infrastructure/distributed/launcher.py``), so a
        campaign-launched arm at this topology really does get inert ZeRO.

        The guidance lives in the message rather than ``fix_hint`` because
        ``__rich__`` renders a hint only on a non-passing result; on a passing
        one it would reach ``--json`` and nothing else.
        """
        check_name = "deepspeed_zero_stage_has_ranks_to_shard"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        if strategy != "deepspeed":
            return HealthCheckResult(
                True,
                check_name,
                f"strategy={strategy!r} is not deepspeed; n/a.",
                "info",
            )
        ds = getattr(parallel, "deepspeed", None)
        stage = getattr(ds, "zero_stage", 0) if ds else 0
        if stage == 0:
            return HealthCheckResult(
                True,
                check_name,
                "zero_stage=0 partitions nothing by design; n/a.",
                "info",
            )

        num_devices = getattr(parallel, "num_devices", 1) or 1
        num_nodes = getattr(parallel, "num_nodes", 1) or 1
        declared_world = num_devices * num_nodes
        if declared_world > 1:
            return HealthCheckResult(
                True,
                check_name,
                f"zero_stage={stage} has {declared_world} declared rank(s) "
                f"({num_devices} device(s) x {num_nodes} node(s)) to partition "
                "across.",
                "info",
            )

        return HealthCheckResult(
            True,
            check_name,
            f"zero_stage={stage} at a DECLARED world size of 1 "
            f"({num_devices} device(s) x {num_nodes} node(s)) partitions nothing: "
            "ZeRO divides optimizer state, gradients and parameters across ranks, "
            "so at one rank every stage reduces to single-process training while "
            "still building the reduction buckets and gradient hooks. Advisory "
            "only, because `train-distributed` overwrites num_devices from the "
            "launch (LOCAL_WORLD_SIZE -- what torchrun --nproc_per_node was "
            "given, NOT the size of the scheduler's grant) -- launched under "
            "torchrun with >=2 ranks this arm shards normally, and nothing here "
            "needs changing. It matters on the campaign path, where "
            "`launch_distributed` runs a 1x1 arm inline and the declaration IS "
            "the world size: there, launch with >=2 ranks or set zero_stage: 0 "
            "to say single-rank on purpose.",
            "info",
            category="deepspeed_zero_stage_inert_at_single_rank",
            yaml_keys=[
                "parallel.deepspeed.zero_stage",
                "parallel.num_devices",
                "parallel.num_nodes",
            ],
            fix_hint=(
                "Launch with >=2 ranks (sbatch --gpus=<type>:N -> torchrun), or "
                "declare zero_stage: 0 for a deliberate single-rank run."
            ),
            # The one branch that states a finding rather than an n/a. Its three
            # siblings above stay unflagged: "not deepspeed", "zero_stage=0" and
            # "has N ranks to partition across" are confirmations, and emitting
            # those is how an advisory channel becomes noise nobody reads.
            always_report=True,
        )

    def check_zenflow_accumulation_conflict(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """ZenFlow OVERWRITES ``gradient_accumulation_steps``. Error on a conflict.

        ``configure_zenflow`` ends with::

            engine._config.gradient_accumulation_steps = engine.update_interval

        So an arm declaring ``optimization.gradient.accumulation_steps: 4`` and a
        ZenFlow ``update_interval: 16`` trains at an effective batch **4x larger
        than its config states**, while every artifact -- provenance, the
        run banner, ``effective_batch_size`` -- reports 4. That is a successful
        run of a different experiment, which is precisely the failure the
        no-``config_path`` design exists to prevent; it would be perverse to
        close that door and leave this one open.

        An error, not a warning: nothing downstream can detect the substitution,
        and two arms differing only in ``update_interval`` are not comparable
        even though their declared batch sizes match.
        """
        check_name = "zenflow_accumulation_conflict"
        parallel = getattr(config, "parallel", None)
        strategy = getattr(parallel, "strategy", "none") if parallel else "none"
        ds = getattr(parallel, "deepspeed", None) if parallel else None
        zf = getattr(ds, "zenflow", None)
        if strategy != "deepspeed" or zf is None or not zf.enabled:
            return HealthCheckResult(True, check_name, "ZenFlow not enabled; n/a.", "info")

        declared = getattr(
            getattr(getattr(config, "optimization", None), "gradient", None),
            "accumulation_steps",
            1,
        )
        declared = int(declared or 1)
        update_interval = zf.update_interval

        if not isinstance(update_interval, int):
            # "auto" -> engine.update_interval = 0 -> accumulation becomes 0.
            if declared > 1:
                return HealthCheckResult(
                    False,
                    check_name,
                    f"ZenFlow update_interval='auto' makes DeepSpeed set "
                    f"gradient_accumulation_steps from its own scheduler, "
                    f"discarding the declared value of {declared}. The run's "
                    "effective batch size will not be the one this config states.",
                    "error",
                    category="zenflow_overwrites_accumulation",
                    yaml_keys=[
                        "optimization.gradient.accumulation_steps",
                        "parallel.deepspeed.zenflow.update_interval",
                    ],
                    fix_hint=(
                        "Set optimization.gradient.accumulation_steps: 1, or pin "
                        "zenflow.update_interval to the integer you want."
                    ),
                )
            return HealthCheckResult(
                True,
                check_name,
                "ZenFlow owns the accumulation schedule and no conflicting value is declared.",
                "info",
            )

        if update_interval != declared:
            return HealthCheckResult(
                False,
                check_name,
                f"optimization.gradient.accumulation_steps={declared} but ZenFlow "
                f"update_interval={update_interval} REPLACES it at engine setup. "
                f"The run would accumulate over {update_interval} micro-batches "
                f"while every artifact reports {declared}.",
                "error",
                category="zenflow_overwrites_accumulation",
                yaml_keys=[
                    "optimization.gradient.accumulation_steps",
                    "parallel.deepspeed.zenflow.update_interval",
                ],
                fix_hint=(
                    f"Make the two agree: set "
                    f"optimization.gradient.accumulation_steps: {update_interval}."
                ),
            )
        return HealthCheckResult(
            True,
            check_name,
            f"gradient_accumulation_steps and ZenFlow update_interval agree ({declared}).",
            "info",
        )
