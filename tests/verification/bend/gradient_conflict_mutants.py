"""Planted Python mutants for test_bend_gradient_conflict_admissibility: (old, new) source edits.

Each edit applies once to infrastructure/training/gradient_conflict_admissibility.py; one per
route of the decision table, and one per config key the adapter reads.
"""

from __future__ import annotations

_WORLD = "if world_size < 1:"
_MULTI = "if module_compile and world_size > 1"
_DDP = '_refuse("ddp_static_graph") if static_graph else _ADMIT'
_DS = 'return _refuse("deepspeed_backward_hooks")'
_ADMIT_LINE = "_ADMIT = Admission(admitted=True, reason=None, writer_rank=WRITER_RANK)"
_FSDP_CALL = "return _fsdp(fsdp_sharding, fsdp_cpu_offload, module_compile, fsdp_fp16)"
_MODES = '_FSDP_ADMITTED = ("full_shard", "shard_grad_op", "no_shard")'

DECISION: dict[str, tuple[str, str]] = {
    "world_size_unchecked": (_WORLD, "if world_size < 0:"),
    "strategy_before_world_size": (
        _WORLD,
        'if strategy == "dp":\n        return _refuse("dp")\n    ' + _WORLD,
    ),
    "tensor_ignored": ('("tensor_parallel", tensor_parallel),', ""),
    "pipeline_ignored": ('("pipeline_parallel", pipeline_parallel),', ""),
    "context_ignored": ('("context_parallel", context_parallel),', ""),
    "axis_threshold_off_by_one": ("if size > 1:", "if size >= 1:"),
    "axis_order_swapped": (
        '("tensor_parallel", tensor_parallel),\n        ("pipeline_parallel", pipeline_parallel),',
        '("pipeline_parallel", pipeline_parallel),\n        ("tensor_parallel", tensor_parallel),',
    ),
    "spatial_ignored": ("if spatial_parallel:", "if False:"),
    "sync_batch_norm_ignored": ("if sync_batch_norm:", "if False:"),
    "compile_multi_rank_ignored": (_MULTI, "if False and world_size > 1"),
    "compile_refuses_one_rank": (_MULTI, "if module_compile and world_size >= 1"),
    "compile_deepspeed_unchecked": ('strategy in ("ddp", "deepspeed"):', 'strategy in ("ddp",):'),
    "none_multi_rank_admitted": (
        '_ADMIT if world_size == 1 else _refuse("none_multi_rank")',
        "_ADMIT",
    ),
    "dp_admitted": ('return _refuse("dp")', "return _ADMIT"),
    "static_graph_admitted": (_DDP, "_ADMIT"),
    "ddp_refused": (_DDP, '_refuse("ddp_static_graph")'),
    "fsdp_hybrid_shard_admitted": (
        _MODES,
        _MODES.replace('"no_shard")', '"no_shard", "hybrid_shard")'),
    ),
    "fsdp_no_shard_refused": (_MODES, '_FSDP_ADMITTED = ("full_shard", "shard_grad_op")'),
    "fsdp_sharding_missing_defaults": (
        'return _refuse("fsdp_sharding_missing")',
        'sharding = "full_shard"',
    ),
    "fsdp_sharding_unknown_admitted": (
        "if sharding not in _FSDP_ADMITTED:",
        'if sharding == "hybrid_shard":',
    ),
    "fsdp_cpu_offload_ignored": ('("fsdp_cpu_offload", cpu_offload),', ""),
    "fsdp_compile_ignored": ('("fsdp_compile", compile_),', ""),
    "fsdp_fp16_ignored": ('("fsdp_fp16", fp16),', ""),
    "fsdp_switch_order_swapped": (
        '("fsdp_cpu_offload", cpu_offload),\n        ("fsdp_compile", compile_),',
        '("fsdp_compile", compile_),\n        ("fsdp_cpu_offload", cpu_offload),',
    ),
    "fsdp_compile_only_multi_rank": (
        _FSDP_CALL,
        _FSDP_CALL.replace("module_compile,", "module_compile and world_size > 1,"),
    ),
    "fsdp_refused_multi_rank": (
        _FSDP_CALL,
        'return _refuse("dp") if world_size > 1 else _fsdp(fsdp_sharding, fsdp_cpu_offload, '
        "module_compile, fsdp_fp16)",
    ),
    "fsdp_switch_read_under_dp": (
        'return _refuse("dp")',
        'return _refuse("fsdp_fp16" if fsdp_fp16 else "dp")',
    ),
    "deepspeed_admitted": (_DS, "return _ADMIT"),
    "deepspeed_admitted_single_process": (
        _DS,
        'return _ADMIT if world_size == 1 else _refuse("deepspeed_backward_hooks")',
    ),
    "deepspeed_refusal_before_compile": (
        _MULTI,
        'if strategy == "deepspeed":\n        ' + _DS + "\n    " + _MULTI,
    ),
    "static_graph_read_off_ddp": (
        _DS,
        'return _refuse("ddp_static_graph" if static_graph else "deepspeed_backward_hooks")',
    ),
    "unknown_strategy_admitted": ('return _refuse("unknown_strategy")', "return _ADMIT"),
    "writer_not_rank_zero": (
        _ADMIT_LINE,
        _ADMIT_LINE.replace("writer_rank=WRITER_RANK", "writer_rank=1"),
    ),
    "admitted_with_a_reason": (
        _ADMIT_LINE,
        _ADMIT_LINE.replace("reason=None", 'reason="admitted"'),
    ),
}

ADAPTER: dict[str, tuple[str, str]] = {
    "spatial_threshold": (
        "spatial_parallel=mesh.spatial > 1",
        "spatial_parallel=mesh.spatial >= 1",
    ),
    "module_compile_unread": (
        "module_compile=config.optimization.compile.enabled",
        "module_compile=False",
    ),
    "sync_batch_norm_unread": ("sync_batch_norm=parallel.sync_batch_norm", "sync_batch_norm=False"),
    "static_graph_unread": ("static_graph=parallel.static_graph", "static_graph=False"),
    "tensor_unread": ("tensor_parallel=mesh.tensor", "tensor_parallel=1"),
    "fsdp_sharding_unread": (
        "fsdp_sharding=fsdp.sharding_strategy if",
        'fsdp_sharding="full_shard" if',
    ),
    "fsdp_cpu_offload_unread": ("fsdp is not None and fsdp.cpu_offload", "False"),
    "fsdp_fp16_misread": (
        'resolve_fsdp_precision(fsdp, precision) == "fp16"',
        'resolve_fsdp_precision(fsdp, precision) == "bf16"',
    ),
}

LAW_SET = "wire/gradient_conflict_admissibility"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "world_size_unchecked": (
        "admitted_iff_parity_tested",
        "    case WZero{}:\n      refuse(WorldSize{})",
        "    case WZero{}:\n      gated(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, True{})",
    ),
    "tensor_ignored": (
        "tensor_parallel_refuses",
        "when(tp, refuse(TensorParallel{}), ",
        "when(False{}, refuse(TensorParallel{}), ",
    ),
    "pipeline_ignored": (
        "pipeline_parallel_refuses",
        "when(pp, refuse(PipelineParallel{}), ",
        "when(False{}, refuse(PipelineParallel{}), ",
    ),
    "context_ignored": (
        "context_parallel_refuses",
        "when(cp, refuse(ContextParallel{}), ",
        "when(False{}, refuse(ContextParallel{}), ",
    ),
    "spatial_ignored": (
        "spatial_parallel_refuses",
        "when(sp, refuse(SpatialParallel{}), ",
        "when(False{}, refuse(SpatialParallel{}), ",
    ),
    "axis_order_swapped": (
        "reason_is_first_match",
        "when(tp, refuse(TensorParallel{}), when(pp, refuse(PipelineParallel{}), ",
        "when(pp, refuse(PipelineParallel{}), when(tp, refuse(TensorParallel{}), ",
    ),
    "sync_batch_norm_ignored": (
        "sync_batch_norm_refuses",
        "when(sbn, refuse(SyncBatchNorm{}), ",
        "when(False{}, refuse(SyncBatchNorm{}), ",
    ),
    "compile_multi_rank_ignored_ddp": (
        "compile_multi_rank_refuses_ddp",
        "compiled(mc, single, when(sg, refuse(DdpStaticGraph{}), admit()))",
        "when(sg, refuse(DdpStaticGraph{}), admit())",
    ),
    "deepspeed_refusal_before_compile": (
        "reason_is_first_match",
        "compiled(mc, single, refuse(DsBackwardHooks{}))",
        "refuse(DsBackwardHooks{})",
    ),
    "compile_refuses_one_rank": (
        "module_compile_read_only_where_it_refuses",
        "when(Bool.and(Bool.not(single), mc), ",
        "when(mc, ",
    ),
    "none_multi_rank_admitted": (
        "multi_rank_admits_only_ddp_or_fsdp",
        "when(single, admit(), refuse(NoneMultiRank{}))",
        "admit()",
    ),
    "single_process_refused": (
        "admitted_iff_parity_tested",
        "when(single, admit(), refuse(NoneMultiRank{}))",
        "refuse(NoneMultiRank{})",
    ),
    "dp_admitted": (
        "dp_refuses",
        "refuse(DpReplicas{})",
        "admit()",
    ),
    "static_graph_admitted": (
        "static_graph_refuses_ddp",
        "when(sg, refuse(DdpStaticGraph{}), admit())",
        "admit()",
    ),
    "ddp_refused": (
        "admitted_iff_parity_tested",
        "when(sg, refuse(DdpStaticGraph{}), admit())",
        "refuse(DdpStaticGraph{})",
    ),
    "fsdp_hybrid_shard_admitted": (
        "fsdp_hybrid_shard_refuses",
        "refuse(FsdpHybridShard{})",
        "fsdp_switches(co, mc, fp)",
    ),
    "fsdp_sharding_missing_defaults": (
        "fsdp_sharding_missing_refuses",
        "refuse(FsdpShardingMissing{})",
        "fsdp_switches(co, mc, fp)",
    ),
    "fsdp_sharding_unknown_admitted": (
        "admitted_iff_parity_tested",
        "refuse(FsdpShardingUnknown{})",
        "fsdp_switches(co, mc, fp)",
    ),
    "fsdp_no_shard_refused": (
        "fsdp_no_shard_decides_as_full_shard",
        "    case ShNo{}:\n      fsdp_switches(co, mc, fp)",
        "    case ShNo{}:\n      refuse(FsdpHybridShard{})",
    ),
    "fsdp_shard_grad_op_skips_switches": (
        "fsdp_shard_grad_op_decides_as_full_shard",
        "    case ShGradOp{}:\n      fsdp_switches(co, mc, fp)",
        "    case ShGradOp{}:\n      admit()",
    ),
    "fsdp_cpu_offload_ignored": (
        "fsdp_cpu_offload_refuses",
        "when(co, refuse(FsdpCpuOffload{}), ",
        "when(False{}, refuse(FsdpCpuOffload{}), ",
    ),
    "fsdp_compile_ignored": (
        "module_compile_refuses_fsdp",
        "when(mc, refuse(FsdpCompile{}), ",
        "when(False{}, refuse(FsdpCompile{}), ",
    ),
    "fsdp_compile_only_multi_rank": (
        "module_compile_refuses_fsdp",
        "    case StFsdp{}:\n      by_shard(sh, co, mc, fp)",
        "    case StFsdp{}:\n      by_shard(sh, co, Bool.and(Bool.not(single), mc), fp)",
    ),
    "fsdp_fp16_ignored": (
        "fsdp_fp16_refuses",
        "when(fp, refuse(FsdpFp16{}), ",
        "when(False{}, refuse(FsdpFp16{}), ",
    ),
    "fsdp_switch_order_swapped": (
        "reason_is_first_match",
        "when(co, refuse(FsdpCpuOffload{}), when(mc, refuse(FsdpCompile{}), ",
        "when(mc, refuse(FsdpCompile{}), when(co, refuse(FsdpCpuOffload{}), ",
    ),
    "fsdp_sharding_after_switches": (
        "reason_is_first_match",
        "    case ShHybrid{}:\n      refuse(FsdpHybridShard{})",
        "    case ShHybrid{}:\n      when(co, refuse(FsdpCpuOffload{}), refuse(FsdpHybridShard{}))",
    ),
    "fsdp_refused_multi_rank": (
        "admitted_iff_parity_tested",
        "    case StFsdp{}:\n      by_shard(sh, co, mc, fp)",
        "    case StFsdp{}:\n      when(single, by_shard(sh, co, mc, fp), refuse(FsdpShardingUnknown{}))",
    ),
    "deepspeed_admitted": (
        "deepspeed_never_admitted",
        "compiled(mc, single, refuse(DsBackwardHooks{}))",
        "compiled(mc, single, admit())",
    ),
    "deepspeed_admitted_single_process": (
        "deepspeed_never_admitted",
        "compiled(mc, single, refuse(DsBackwardHooks{}))",
        "compiled(mc, single, when(single, admit(), refuse(DsBackwardHooks{})))",
    ),
    "deepspeed_admitted_multi_rank": (
        "multi_rank_admits_only_ddp_or_fsdp",
        "compiled(mc, single, refuse(DsBackwardHooks{}))",
        "compiled(mc, single, when(single, refuse(DsBackwardHooks{}), admit()))",
    ),
    "unknown_strategy_admitted": (
        "unknown_strategy_refuses",
        "refuse(UnknownStrategy{})",
        "admit()",
    ),
    "unknown_strategy_falls_to_ddp": (
        "unknown_strategy_refuses",
        "    case StOther{}:\n      refuse(UnknownStrategy{})",
        "    case StOther{}:\n      when(sg, refuse(DdpStaticGraph{}), admit())",
    ),
    "fsdp_switch_read_under_dp": (
        "fsdp_settings_read_only_under_fsdp",
        "    case StDp{}:\n      refuse(DpReplicas{})",
        "    case StDp{}:\n      when(fp, refuse(FsdpFp16{}), refuse(DpReplicas{}))",
    ),
    "fsdp_sharding_read_under_deepspeed": (
        "fsdp_settings_read_only_under_fsdp",
        "compiled(mc, single, refuse(DsBackwardHooks{}))",
        "compiled(mc, single, by_shard(sh, True{}, False{}, False{}))",
    ),
    "static_graph_read_off_ddp": (
        "static_graph_read_only_under_ddp",
        "compiled(mc, single, refuse(DsBackwardHooks{}))",
        "compiled(mc, single, when(sg, refuse(DdpStaticGraph{}), refuse(DsBackwardHooks{})))",
    ),
    "module_compile_read_off_replicated": (
        "module_compile_read_only_where_it_refuses",
        "    case StNone{}:\n      when(single, admit(), refuse(NoneMultiRank{}))",
        "    case StNone{}:\n      when(mc, refuse(CompileMultiRank{}), when(single, admit(), refuse(NoneMultiRank{})))",
    ),
    "writer_not_rank_zero": (
        "writer_is_rank_zero",
        "Adm{True{}, Clear{}, 0}",
        "Adm{True{}, Clear{}, 1}",
    ),
    "admitted_with_a_reason": (
        "reason_clear_iff_admissible",
        "Adm{True{}, Clear{}, 0}",
        "Adm{True{}, DpReplicas{}, 0}",
    ),
    "refused_without_a_reason": (
        "reason_clear_iff_admissible",
        "Adm{False{}, w, 0}",
        "Adm{False{}, Clear{}, 0}",
    ),
}
