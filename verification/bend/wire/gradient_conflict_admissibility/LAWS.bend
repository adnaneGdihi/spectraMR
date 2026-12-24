import Base
import ./model.bend as M

# Intent: the loss-term gradient-conflict recorder runs only where its extra
# autograd.grad calls were measured not to disturb training (#4046), with every rank
# measuring its own share: one process under 'none'; DDP without static_graph; or FSDP2
# in full_shard, shard_grad_op or no_shard mode without cpu_offload, module compile or
# fp16. It never runs with a tensor, pipeline, context or spatial axis above 1, with
# SyncBatchNorm, or with a compiled module on a multi-rank ddp or deepspeed launch, since
# the extra backwards would run collectives the other ranks do not. DeepSpeed is refused
# at every ZeRO stage and world size, because autograd.grad fires the engine's backward
# hooks (owner decision 2026-11-21). Every other shape refuses with its own reason and
# none falls back to a default (non-negotiable 3). An admitted run carries no reason and
# a refused run always does. A setting is read only under the strategy it configures.
# Owned by a human.
#
# Scope: proved of `gradient_conflict_admissibility`
# (infrastructure/training/gradient_conflict_admissibility.py), with `model_is_spec`
# equating the model to `spec_admissible`, `spec_why` and writer rank 0 on every input.
# tests/verification/bend/test_bend_gradient_conflict_admissibility.py compares the
# Python with the model on every schema strategy plus an unknown name, fsdp sharding in
# {None, the four FSDP2 modes, an unknown name}, each model-parallel size in {1, 2} and
# world size in {0, 1, 2, 4}, crossed with the boolean switches in layered products, and
# maps each refusal text back to its `REASONS` key, which must equal the model's reasons;
# it also runs the adapter `gradient_conflict_admission`, with the production
# `resolve_fsdp_precision`, on namespace stand-ins for the config. Not covered: the
# integer thresholds are checked only on those values; the adapter's blanking of fsdp
# settings off fsdp is not observable in the verdict; `fsdp_sharding_missing` and
# `fsdp_sharding_unknown` are reachable only by calling the decision directly, since the
# schema's sharding_strategy is a closed Literal with a default; that every rank consults the verdict before
# measuring, and that the adapter reads the right config keys, are not Bend laws.

def ok_of(a: M.Adm) -> Bool:
  match a:
    case M.Adm{+o, +w, +r}:
      o

def why_of(a: M.Adm) -> M.Why:
  match a:
    case M.Adm{+o, +w, +r}:
      w

def writer_of(a: M.Adm) -> U32:
  match a:
    case M.Adm{+o, +w, +r}:
      r

def is_clear(w: M.Why) -> Bool:
  match w:
    case M.Clear{}:
      True{}
    case M.WorldSize{}:
      False{}
    case M.TensorParallel{}:
      False{}
    case M.PipelineParallel{}:
      False{}
    case M.ContextParallel{}:
      False{}
    case M.SpatialParallel{}:
      False{}
    case M.SyncBatchNorm{}:
      False{}
    case M.CompileMultiRank{}:
      False{}
    case M.NoneMultiRank{}:
      False{}
    case M.DpReplicas{}:
      False{}
    case M.DdpStaticGraph{}:
      False{}
    case M.FsdpShardingMissing{}:
      False{}
    case M.FsdpHybridShard{}:
      False{}
    case M.FsdpShardingUnknown{}:
      False{}
    case M.FsdpCpuOffload{}:
      False{}
    case M.FsdpCompile{}:
      False{}
    case M.FsdpFp16{}:
      False{}
    case M.DsBackwardHooks{}:
      False{}
    case M.UnknownStrategy{}:
      False{}

# Strategies that may run the recorder on more than one rank.
def multi_rank_strategy(s: M.Strat) -> Bool:
  match s:
    case M.StNone{}:
      False{}
    case M.StDp{}:
      False{}
    case M.StDdp{}:
      True{}
    case M.StFsdp{}:
      True{}
    case M.StDeepspeed{}:
      False{}
    case M.StOther{}:
      False{}

# The FSDP2 modes with a parity test.
def shard_tested(sh: M.Shard) -> Bool:
  match sh:
    case M.ShMissing{}:
      False{}
    case M.ShFull{}:
      True{}
    case M.ShGradOp{}:
      True{}
    case M.ShNo{}:
      True{}
    case M.ShHybrid{}:
      False{}
    case M.ShOther{}:
      False{}

def multi_compiled(+mc: Bool, +single: Bool) -> Bool:
  Bool.and(Bool.not(single), mc)

# The shapes with a parity test (#4046), given whether the launch is one process.
def parity_tested(s: M.Strat, +sg: Bool, +mc: Bool, +sh: M.Shard, +co: Bool, +fp: Bool, +single: Bool) -> Bool:
  match s:
    case M.StNone{}:
      single
    case M.StDp{}:
      False{}
    case M.StDdp{}:
      Bool.and(Bool.not(multi_compiled(mc, single)), Bool.not(sg))
    case M.StFsdp{}:
      Bool.and(shard_tested(sh), Bool.not(Bool.or(co, Bool.or(mc, fp))))
    case M.StDeepspeed{}:
      False{}
    case M.StOther{}:
      False{}

def no_collective_axis(+tp: Bool, +pp: Bool, +cp: Bool, +sp: Bool, +sbn: Bool) -> Bool:
  Bool.not(Bool.or(tp, Bool.or(pp, Bool.or(cp, Bool.or(sp, sbn)))))

# Admitted exactly when no axis or SyncBatchNorm runs a collective and the shape has a
# parity test.
def spec_admissible(+s: M.Strat, +sg: Bool, +sbn: Bool, +mc: Bool, +sh: M.Shard, +co: Bool, +fp: Bool, +tp: Bool, +pp: Bool, +cp: Bool, +sp: Bool, w: M.World) -> Bool:
  match w:
    case M.WZero{}:
      False{}
    case M.WOne{}:
      Bool.and(no_collective_axis(tp, pp, cp, sp, sbn), parity_tested(s, sg, mc, sh, co, fp, True{}))
    case M.WMany{}:
      Bool.and(no_collective_axis(tp, pp, cp, sp, sbn), parity_tested(s, sg, mc, sh, co, fp, False{}))

def first(b: Bool, +x: M.Why, +y: M.Why) -> M.Why:
  match b:
    case True{}:
      x
    case False{}:
      y

def shard_why(sh: M.Shard, +co: Bool, +mc: Bool, +fp: Bool) -> M.Why:
  match sh:
    case M.ShMissing{}:
      M.FsdpShardingMissing{}
    case M.ShFull{}:
      first(co, M.FsdpCpuOffload{}, first(mc, M.FsdpCompile{}, first(fp, M.FsdpFp16{}, M.Clear{})))
    case M.ShGradOp{}:
      first(co, M.FsdpCpuOffload{}, first(mc, M.FsdpCompile{}, first(fp, M.FsdpFp16{}, M.Clear{})))
    case M.ShNo{}:
      first(co, M.FsdpCpuOffload{}, first(mc, M.FsdpCompile{}, first(fp, M.FsdpFp16{}, M.Clear{})))
    case M.ShHybrid{}:
      M.FsdpHybridShard{}
    case M.ShOther{}:
      M.FsdpShardingUnknown{}

def strategy_why(s: M.Strat, +sg: Bool, +mc: Bool, +sh: M.Shard, +co: Bool, +fp: Bool, +single: Bool) -> M.Why:
  match s:
    case M.StNone{}:
      first(single, M.Clear{}, M.NoneMultiRank{})
    case M.StDp{}:
      M.DpReplicas{}
    case M.StDdp{}:
      first(multi_compiled(mc, single), M.CompileMultiRank{}, first(sg, M.DdpStaticGraph{}, M.Clear{}))
    case M.StFsdp{}:
      shard_why(sh, co, mc, fp)
    case M.StDeepspeed{}:
      first(multi_compiled(mc, single), M.CompileMultiRank{}, M.DsBackwardHooks{})
    case M.StOther{}:
      M.UnknownStrategy{}

def gate_why(+tp: Bool, +pp: Bool, +cp: Bool, +sp: Bool, +sbn: Bool, +rest: M.Why) -> M.Why:
  first(tp, M.TensorParallel{}, first(pp, M.PipelineParallel{}, first(cp, M.ContextParallel{}, first(sp, M.SpatialParallel{}, first(sbn, M.SyncBatchNorm{}, rest)))))

# The reason is that of the first check that fails, in the order world size; tensor,
# pipeline, context, spatial; SyncBatchNorm; multi-rank compile; the strategy; and under
# fsdp the sharding mode, then cpu_offload, compile, fp16.
def spec_why(+s: M.Strat, +sg: Bool, +sbn: Bool, +mc: Bool, +sh: M.Shard, +co: Bool, +fp: Bool, +tp: Bool, +pp: Bool, +cp: Bool, +sp: Bool, w: M.World) -> M.Why:
  match w:
    case M.WZero{}:
      M.WorldSize{}
    case M.WOne{}:
      gate_why(tp, pp, cp, sp, sbn, strategy_why(s, sg, mc, sh, co, fp, True{}))
    case M.WMany{}:
      gate_why(tp, pp, cp, sp, sbn, strategy_why(s, sg, mc, sh, co, fp, False{}))

def static_seen(s: M.Strat, +sg: Bool) -> Bool:
  match s:
    case M.StNone{}:
      False{}
    case M.StDp{}:
      False{}
    case M.StDdp{}:
      sg
    case M.StFsdp{}:
      False{}
    case M.StDeepspeed{}:
      False{}
    case M.StOther{}:
      False{}

def shard_seen(s: M.Strat, +sh: M.Shard) -> M.Shard:
  match s:
    case M.StNone{}:
      M.ShMissing{}
    case M.StDp{}:
      M.ShMissing{}
    case M.StDdp{}:
      M.ShMissing{}
    case M.StFsdp{}:
      sh
    case M.StDeepspeed{}:
      M.ShMissing{}
    case M.StOther{}:
      M.ShMissing{}

def fsdp_seen(s: M.Strat, +b: Bool) -> Bool:
  match s:
    case M.StNone{}:
      False{}
    case M.StDp{}:
      False{}
    case M.StDdp{}:
      False{}
    case M.StFsdp{}:
      b
    case M.StDeepspeed{}:
      False{}
    case M.StOther{}:
      False{}

def many(w: M.World, +b: Bool) -> Bool:
  match w:
    case M.WZero{}:
      False{}
    case M.WOne{}:
      False{}
    case M.WMany{}:
      b

# Module compile is read on a multi-rank ddp or deepspeed launch, and by fsdp always.
def compile_seen(s: M.Strat, +w: M.World, +mc: Bool) -> Bool:
  match s:
    case M.StNone{}:
      False{}
    case M.StDp{}:
      False{}
    case M.StDdp{}:
      many(w, mc)
    case M.StFsdp{}:
      mc
    case M.StDeepspeed{}:
      many(w, mc)
    case M.StOther{}:
      False{}

# Admitted exactly on the parity-tested shapes: safety and liveness in one.
law admitted_iff_parity_tested:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == spec_admissible(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) : Bool}

# The reason is None exactly when the shape is admissible: admitted carries no
# reason and a refusal always carries one.
law reason_clear_iff_admissible:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {is_clear(why_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w))) == spec_admissible(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) : Bool}

# A refusal names the first check that fails, in the declared order.
law reason_is_first_match:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {why_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == spec_why(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) : M.Why}

# The writer rank is 0 on every verdict.
law writer_is_rank_zero:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {writer_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == 0 : U32}

# A model-parallel axis above 1 refuses under every strategy and world size.
law tensor_parallel_refuses:
  for w: M.World
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(s, sg, sbn, mc, sh, co, fp, True{}, pp, cp, sp, w)) == False{} : Bool}

law pipeline_parallel_refuses:
  for w: M.World
  for tp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, True{}, cp, sp, w)) == False{} : Bool}

law context_parallel_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, True{}, sp, w)) == False{} : Bool}

law spatial_parallel_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, True{}, w)) == False{} : Bool}

# SyncBatchNorm all-reduces in backward, under every strategy.
law sync_batch_norm_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(s, sg, True{}, mc, sh, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

# A compiled module under a multi-rank ddp launch refuses.
law compile_multi_rank_refuses_ddp:
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StDdp{}, sg, sbn, True{}, sh, co, fp, tp, pp, cp, sp, M.WMany{})) == False{} : Bool}

# A compiled module refuses fsdp at every world size.
law module_compile_refuses_fsdp:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StFsdp{}, sg, sbn, True{}, sh, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

# More than one rank is admitted only under ddp or fsdp.
law multi_rank_admits_only_ddp_or_fsdp:
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {Bool.and(ok_of(M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, M.WMany{})), Bool.not(multi_rank_strategy(s))) == False{} : Bool}

# DDP's static_graph reorders the delayed all-reduce onto the recorder's grad (#4046).
law static_graph_refuses_ddp:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  {ok_of(M.decide(M.StDdp{}, True{}, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

# FSDP refuses hybrid_shard, a missing mode, cpu_offload and fp16.
law fsdp_hybrid_shard_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StFsdp{}, sg, sbn, mc, M.ShHybrid{}, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

law fsdp_sharding_missing_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StFsdp{}, sg, sbn, mc, M.ShMissing{}, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

law fsdp_cpu_offload_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StFsdp{}, sg, sbn, mc, sh, True{}, fp, tp, pp, cp, sp, w)) == False{} : Bool}

law fsdp_fp16_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for sg: Bool
  {ok_of(M.decide(M.StFsdp{}, sg, sbn, mc, sh, co, True{}, tp, pp, cp, sp, w)) == False{} : Bool}

# The three tested FSDP2 modes decide alike on otherwise equal inputs.
law fsdp_shard_grad_op_decides_as_full_shard:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {M.decide(s, sg, sbn, mc, M.ShGradOp{}, co, fp, tp, pp, cp, sp, w) == M.decide(s, sg, sbn, mc, M.ShFull{}, co, fp, tp, pp, cp, sp, w) : M.Adm}

law fsdp_no_shard_decides_as_full_shard:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {M.decide(s, sg, sbn, mc, M.ShNo{}, co, fp, tp, pp, cp, sp, w) == M.decide(s, sg, sbn, mc, M.ShFull{}, co, fp, tp, pp, cp, sp, w) : M.Adm}

# autograd.grad fires DeepSpeed's engine backward hooks: refused at every stage and size.
law deepspeed_never_admitted:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StDeepspeed{}, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

law dp_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StDp{}, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

# No default: a strategy outside the schema refuses.
law unknown_strategy_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {ok_of(M.decide(M.StOther{}, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w)) == False{} : Bool}

# The sharding mode, cpu_offload and fp16 are read only under fsdp: elsewhere any
# value decides as None and off do.
law fsdp_settings_read_only_under_fsdp:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) == M.decide(s, sg, sbn, mc, shard_seen(s, sh), fsdp_seen(s, co), fsdp_seen(s, fp), tp, pp, cp, sp, w) : M.Adm}

# static_graph is read only under ddp: elsewhere true decides as false does.
law static_graph_read_only_under_ddp:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) == M.decide(s, static_seen(s, sg), sbn, mc, sh, co, fp, tp, pp, cp, sp, w) : M.Adm}

# Module compile is read only by fsdp and by a multi-rank ddp or deepspeed launch.
law module_compile_read_only_where_it_refuses:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) == M.decide(s, sg, sbn, compile_seen(s, w, mc), sh, co, fp, tp, pp, cp, sp, w) : M.Adm}

# The model is the policy, on every input.
law model_is_spec:
  for w: M.World
  for tp: Bool
  for pp: Bool
  for cp: Bool
  for sp: Bool
  for sbn: Bool
  for s: M.Strat
  for sh: M.Shard
  for co: Bool
  for mc: Bool
  for fp: Bool
  for sg: Bool
  {M.decide(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w) == M.Adm{spec_admissible(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w), spec_why(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, w), 0} : M.Adm}
