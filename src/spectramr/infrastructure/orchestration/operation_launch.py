"""The launch block and success epilogue of a sequential job script, per verb (SPEC-LIFECYCLE-001 X3)."""

import shlex

OPERATION_VERB = "checkpoint-op run"


def _check_verb(verb: str) -> None:
    if verb not in ("train", OPERATION_VERB):
        raise ValueError(f"unknown job verb {verb!r}; expected 'train' or {OPERATION_VERB!r}")


def launch_block(
    verb: str,
    *,
    config_path: str,
    nodes: int,
    resume_flag: str,
    output_override: str,
    extra_overrides: str,
    injection_lines: str,
    run_dir: str = "",
    source_vars: tuple[str, ...] = (),
) -> str:
    """The text that sets ``TRAIN_CMD``.

    ``infrastructure/`` may not import ``cli/``, which owns ``build_launch_argv``, so an operation's
    command is spelled as text. An operation writes under ``run_dir`` (its own arm directory, where
    a later ``checkpoint_from`` looks) and takes each injected checkpoint as a ``--source``.
    Host-side, once per arm.
    """
    _check_verb(verb)
    if verb == OPERATION_VERB:
        base = f"python -m spectramr.cli {verb} {shlex.quote(config_path)} --run-dir {shlex.quote(run_dir)}"
        # The double-quoted tail expands the resolved path now; `\"` keeps it one word under `eval`.
        sources = "".join(f' --source \\"${{{var}}}\\"' for var in source_vars)
        return f'{injection_lines}TRAIN_CMD={shlex.quote(base)}"{sources}"'
    return f"""# ── Training ──
# Note: training.output_dir is overridden to redirect all outputs
# (checkpoints, metrics CSVs) into the campaign directory tree.
# v6.2 PR-14: when the per-arm parallel block requests >1 GPU, dispatch
# through torchrun so FSDP / DDP land on every rank. Single-GPU path is
# unchanged.
#
# The multi-rank verb is `train-distributed`, NOT `train`: `train` never calls
# `setup_distributed`, so no process group exists and every group-requiring
# strategy raises out of `_require_process_group` during `adopt` -- at Stage B,
# after the model and the data are already built. `launcher.py` fixed the same
# defect in its own emitter; this was the copy that kept it (#2228).
NUM_GPUS=${{GPUS_PER_NODE}}
NUM_NODES={nodes}
# The first link follows the arm's own setting. Every REQUEUED link (a wall-clock yield, or a
# node failure) must continue the run that link started, but tolerate an empty directory: the
# strict `auto` spelling raises when there is no checkpoint, which is the wall-clock chain's
# `if-present` spelling the error message itself names.
RESUME_ARG="{resume_flag}"
if [[ "${{SLURM_RESTART_COUNT:-0}}" -gt 0 ]]; then
    RESUME_ARG=" --resume if-present"
fi
# A process-group backend (ddp, fsdp, deepspeed) needs torchrun and `train-distributed` even at
# ONE rank: `train` never creates the group, so the arm builds its model and data and only then
# refuses at Stage B. The answer comes from the same two functions the array path uses (the
# arm's declared parallel.strategy, then the strategy registry), not from the GPU count.
NEEDS_GROUP="$(python -c 'import sys; from spectramr.cli.manifest_dispatch import read_parallel_strategy, requires_process_group; print(int(requires_process_group(read_parallel_strategy(sys.argv[1]))))' "{config_path}")" || {{
    echo "FATAL: could not read parallel.strategy from {config_path}; refusing to guess the launch verb." >&2
    exit 3
}}
{injection_lines}if [[ "${{NUM_GPUS}}" -gt 1 || "${{NUM_NODES}}" -gt 1 || "${{NEEDS_GROUP}}" -eq 1 ]]; then
    # Rendezvous on the first allocated node, keyed by the job id: a fixed port
    # on the node's own name made two jobs on one node join the same c10d group,
    # and gave every node of a multi-node job a different endpoint.
    MASTER_ADDR="$(scontrol show hostnames "${{SLURM_JOB_NODELIST:-localhost}}" | head -n1)"
    MASTER_PORT="$(( 20000 + (${{SLURM_JOB_ID:-0}} % 20000) ))"
    # One torchrun per node: a batch script runs on the first node only, so
    # nodes > 1 needs srun to put a launcher on each of them.
    LAUNCH=""
    [[ "${{NUM_NODES}}" -gt 1 ]] && LAUNCH="srun --kill-on-bad-exit=1 --ntasks=${{NUM_NODES}} --ntasks-per-node=1 "
    TRAIN_CMD="${{LAUNCH}}torchrun --nproc_per_node=${{NUM_GPUS}} --nnodes=${{NUM_NODES}} --rdzv_id=${{SLURM_JOB_ID:-spectramr}} --rdzv_backend=c10d --rdzv_endpoint=${{MASTER_ADDR}}:${{MASTER_PORT}} -m spectramr.cli train-distributed --config \\"{config_path}\\"${{RESUME_ARG}}{output_override}{extra_overrides}"
else
    TRAIN_CMD="python -m spectramr.cli train --config \\"{config_path}\\"${{RESUME_ARG}}{output_override}{extra_overrides}"
fi"""


def epilogue(
    verb: str, *, experiment_name: str, output_dir: str, test_manifest: str | None
) -> str:
    """The success/failure report and auto-inference, which only a train job has."""
    _check_verb(verb)
    if verb == OPERATION_VERB:
        return ""
    return f"""if [[ ${{TRAIN_EXIT_CODE}} -eq 0 ]]; then
    echo ""
    echo "✅ Training completed: {experiment_name}"

    # ── Automated Inference ──
    # Python chooses the checkpoint, with the same rule campaign evaluation uses; a bash
    # glob here was a second owner and picked the deleted writer's files by mtime (#2853).
    # With nothing to evaluate the resolver says so on stderr and inference is skipped.
    CHECKPOINT="$(python -m spectramr.cli.resolve_checkpoint "{output_dir}/checkpoints")" || CHECKPOINT=""

    # Use campaign test manifest if available, fall back to experiment-local
    MANIFEST=""
    if [[ -f "{test_manifest or ""}" ]]; then
        MANIFEST="{test_manifest or ""}"
    elif [[ -f "{output_dir}/test_split_manifest.txt" ]]; then
        MANIFEST="{output_dir}/test_split_manifest.txt"
    fi

    if [[ -n "${{CHECKPOINT}}" && -f "${{CHECKPOINT}}" && -n "${{MANIFEST}}" ]]; then
        INFER_OUT="{output_dir}/inference_test_split"
        mkdir -p "${{INFER_OUT}}"
        python -m spectramr.cli predict \\
            --model "${{CHECKPOINT}}" \\
            --input "${{MANIFEST}}" \\
            --output "${{INFER_OUT}}"
        echo "Inference results: ${{INFER_OUT}}"
    else
        echo "Skipping auto-inference (checkpoint=${{CHECKPOINT:-missing}}, manifest=${{MANIFEST:-missing}})"
    fi
else
    echo ""
    echo "❌ Training failed: {experiment_name} (exit ${{TRAIN_EXIT_CODE}})"
fi

"""
