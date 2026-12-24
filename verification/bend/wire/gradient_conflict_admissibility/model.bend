import Base

# infrastructure.training.gradient_conflict_admissibility.gradient_conflict_admissibility
# as a decision. Python supplies the classified inputs: the strategy name (StOther for a
# name outside none/dp/ddp/fsdp/deepspeed), the FSDP sharding mode (ShMissing for None,
# ShOther outside the four FSDP2 modes), the boolean switches as given, whether each
# model-parallel size exceeds 1, and the world size as below one, one, or more. Checks
# run in the Python order: world size; tensor, pipeline, context, spatial;
# sync_batch_norm; module compile under a multi-rank ddp or deepspeed launch; then the
# strategy, and under fsdp the sharding mode before cpu_offload, compile and fp16.

type Strat is Data:
  StNone{}
  StDp{}
  StDdp{}
  StFsdp{}
  StDeepspeed{}
  StOther{}

type Shard is Data:
  ShMissing{}
  ShFull{}
  ShGradOp{}
  ShNo{}
  ShHybrid{}
  ShOther{}

type World is Data:
  WZero{}
  WOne{}
  WMany{}

# One constructor per REASONS key; Clear stands for reason None.
type Why is Data:
  Clear{}
  WorldSize{}
  TensorParallel{}
  PipelineParallel{}
  ContextParallel{}
  SpatialParallel{}
  SyncBatchNorm{}
  CompileMultiRank{}
  NoneMultiRank{}
  DpReplicas{}
  DdpStaticGraph{}
  FsdpShardingMissing{}
  FsdpHybridShard{}
  FsdpShardingUnknown{}
  FsdpCpuOffload{}
  FsdpCompile{}
  FsdpFp16{}
  DsBackwardHooks{}
  UnknownStrategy{}

type Adm is Data:
  Adm{ok: Bool, why: Why, writer: U32}

def admit() -> Adm:
  Adm{True{}, Clear{}, 0}

def refuse(+w: Why) -> Adm:
  Adm{False{}, w, 0}

def when(b: Bool, +x: Adm, +y: Adm) -> Adm:
  match b:
    case True{}:
      x
    case False{}:
      y

def fsdp_switches(co: Bool, +mc: Bool, +fp: Bool) -> Adm:
  when(co, refuse(FsdpCpuOffload{}), when(mc, refuse(FsdpCompile{}), when(fp, refuse(FsdpFp16{}), admit())))

def by_shard(sh: Shard, +co: Bool, +mc: Bool, +fp: Bool) -> Adm:
  match sh:
    case ShMissing{}:
      refuse(FsdpShardingMissing{})
    case ShFull{}:
      fsdp_switches(co, mc, fp)
    case ShGradOp{}:
      fsdp_switches(co, mc, fp)
    case ShNo{}:
      fsdp_switches(co, mc, fp)
    case ShHybrid{}:
      refuse(FsdpHybridShard{})
    case ShOther{}:
      refuse(FsdpShardingUnknown{})

# Module compile refuses a multi-rank launch of ddp or deepspeed here; fsdp reads it itself.
def compiled(+mc: Bool, +single: Bool, +rest: Adm) -> Adm:
  when(Bool.and(Bool.not(single), mc), refuse(CompileMultiRank{}), rest)

def by_strategy(s: Strat, +sg: Bool, +mc: Bool, +sh: Shard, +co: Bool, +fp: Bool, +single: Bool) -> Adm:
  match s:
    case StNone{}:
      when(single, admit(), refuse(NoneMultiRank{}))
    case StDp{}:
      refuse(DpReplicas{})
    case StDdp{}:
      compiled(mc, single, when(sg, refuse(DdpStaticGraph{}), admit()))
    case StFsdp{}:
      by_shard(sh, co, mc, fp)
    case StDeepspeed{}:
      compiled(mc, single, refuse(DsBackwardHooks{}))
    case StOther{}:
      refuse(UnknownStrategy{})

def gated(+s: Strat, +sg: Bool, sbn: Bool, +mc: Bool, +sh: Shard, +co: Bool, +fp: Bool, tp: Bool, +pp: Bool, +cp: Bool, +sp: Bool, +single: Bool) -> Adm:
  when(tp, refuse(TensorParallel{}), when(pp, refuse(PipelineParallel{}), when(cp, refuse(ContextParallel{}), when(sp, refuse(SpatialParallel{}), when(sbn, refuse(SyncBatchNorm{}), by_strategy(s, sg, mc, sh, co, fp, single))))))

def decide(+s: Strat, +sg: Bool, +sbn: Bool, +mc: Bool, +sh: Shard, +co: Bool, +fp: Bool, +tp: Bool, +pp: Bool, +cp: Bool, +sp: Bool, w: World) -> Adm:
  match w:
    case WZero{}:
      refuse(WorldSize{})
    case WOne{}:
      gated(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, True{})
    case WMany{}:
      gated(s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, False{})
