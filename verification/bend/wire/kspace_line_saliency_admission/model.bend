import Base

# infrastructure.training.kspace_line_saliency_admission: the launch table
# `kspace_line_saliency_admissibility` (`decide`) and the batch table
# `kspace_line_saliency_batch_admissibility` (`batch`), as decisions.
#
# Python supplies the classified inputs: the world size as below one, one or more; the
# forward kind (FwdOther outside FORWARD_KINDS); phase_encode_axis as None, -1, -2 or other
# (a bool counts as other); mask_line_dim as None, -1 or -2; every other fact as given.
# Rows run in the Python order. The batch verdict is three-valued: both probes run,
# drop-one only (the addone_reference_mismatch row, admitted with a key), or refused.

type World is Data:
  WZero{}
  WOne{}
  WMany{}

type Fwd is Data:
  Undeclared{}
  Single{}
  Sampler{}
  FwdOther{}

type Axis is Data:
  ANone{}
  AM1{}
  AM2{}
  AxisOther{}

type LineDim is Data:
  LNone{}
  LM1{}
  LM2{}

# One constructor per launch REASONS key; Clear stands for reason None.
type Why is Data:
  Clear{}
  WorldSize{}
  SanityCheck{}
  NoTestSet{}
  TestPassInfer{}
  MultiRank{}
  ForwardUnknown{}
  StrategyUndeclared{}
  SamplerSeamAbsent{}
  Ensemble{}
  FullCoilReference{}
  CascadeRungOffLadder{}
  InputNotKspace{}
  AxisUndeclared{}
  AxisInvalid{}
  MaskDirectionUndeclared{}
  MaskNotOnPeAxis{}
  Multislice{}
  Adapters{}
  RecorruptedInference{}
  CoilManifoldProjection{}
  Compile{}

type Adm is Data:
  Adm{ok: Bool, why: Why}

def admit() -> Adm:
  Adm{True{}, Clear{}}

def refuse(+w: Why) -> Adm:
  Adm{False{}, w}

def when(b: Bool, +x: Adm, +y: Adm) -> Adm:
  match b:
    case True{}:
      x
    case False{}:
      y

# Rows 11-15: anything between the loader and the scorer that changes per copy.
def tail(ms: Bool, +ad: Bool, +rec: Bool, +cmp: Bool, +comp: Bool) -> Adm:
  when(ms, refuse(Multislice{}), when(ad, refuse(Adapters{}), when(rec, refuse(RecorruptedInference{}), when(cmp, refuse(CoilManifoldProjection{}), when(comp, refuse(Compile{}), admit())))))

def line_on(line: LineDim, +want_m1: Bool, +rest: Adm) -> Adm:
  match line:
    case LNone{}:
      refuse(MaskDirectionUndeclared{})
    case LM1{}:
      when(want_m1, rest, refuse(MaskNotOnPeAxis{}))
    case LM2{}:
      when(want_m1, refuse(MaskNotOnPeAxis{}), rest)

# Rows 8-15.
def measured(ks: Bool, +axis: Axis, +line: LineDim, +ms: Bool, +ad: Bool, +rec: Bool, +cmp: Bool, +comp: Bool) -> Adm:
  match ks:
    case False{}:
      refuse(InputNotKspace{})
    case True{}:
      match axis:
        case ANone{}:
          refuse(AxisUndeclared{})
        case AM1{}:
          line_on(line, True{}, tail(ms, ad, rec, cmp, comp))
        case AM2{}:
          line_on(line, False{}, tail(ms, ad, rec, cmp, comp))
        case AxisOther{}:
          refuse(AxisInvalid{})

# Rows 6-7: the forward kind, and the four sampler rows only under a sampler.
def by_forward(fwd: Fwd, +seam: Bool, +ens: Bool, +fcr: Bool, +rung: Bool, +rest: Adm) -> Adm:
  match fwd:
    case Undeclared{}:
      refuse(StrategyUndeclared{})
    case Single{}:
      rest
    case Sampler{}:
      when(seam, when(ens, refuse(Ensemble{}), when(fcr, refuse(FullCoilReference{}), when(rung, rest, refuse(CascadeRungOffLadder{})))), refuse(SamplerSeamAbsent{}))
    case FwdOther{}:
      refuse(ForwardUnknown{})

def decide(w: World, +sanity: Bool, +test: Bool, +tpi: Bool, +vo: Bool, +fwd: Fwd, +seam: Bool, +ens: Bool, +fcr: Bool, +rung: Bool, +ks: Bool, +axis: Axis, +line: LineDim, +ms: Bool, +ad: Bool, +rec: Bool, +cmp: Bool, +comp: Bool) -> Adm:
  match w:
    case WZero{}:
      refuse(WorldSize{})
    case WOne{}:
      when(sanity, refuse(SanityCheck{}), when(test, when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), by_forward(fwd, seam, ens, fcr, rung, measured(ks, axis, line, ms, ad, rec, cmp, comp))), refuse(NoTestSet{})))
    case WMany{}:
      when(sanity, refuse(SanityCheck{}), when(test, when(Bool.and(tpi, Bool.not(vo)), refuse(TestPassInfer{}), refuse(MultiRank{})), refuse(NoTestSet{})))

# The batch table. BWhy has one constructor per batch REASONS key.
type BWhy is Data:
  MaskAbsent{}
  FullKspaceAbsent{}
  LayoutMismatch{}
  NotALineMask{}
  RungUnusable{}
  Nondeterministic{}

type BAdm is Data:
  Both{}
  DropOnly{}
  BRefused{why: BWhy}

def bwhen(b: Bool, +x: BAdm, +y: BAdm) -> BAdm:
  match b:
    case True{}:
      x
    case False{}:
      y

def batch(mp: Bool, +fp: Bool, +lay: Bool, +lm: Bool, +ru: Bool, +det: Bool, +ref: Bool) -> BAdm:
  bwhen(mp, bwhen(fp, bwhen(lay, bwhen(lm, bwhen(ru, bwhen(det, bwhen(ref, Both{}, DropOnly{}), BRefused{Nondeterministic{}}), BRefused{RungUnusable{}}), BRefused{NotALineMask{}}), BRefused{LayoutMismatch{}}), BRefused{FullKspaceAbsent{}}), BRefused{MaskAbsent{}})
