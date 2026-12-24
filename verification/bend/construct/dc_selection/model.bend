import Base

# infrastructure/physics/dc_plan.dc_plan_from_kwargs as a decision: resolve_effective_dc on the
# resolved kwargs (the schema default applies only when dc_method is absent), then dc_layer_plan.
# Python supplies the classified inputs (noise-sigma source, declared method and live default, log state,
# guard radius, target width, wiener_learnable_beta, off-grid forward). Each refusal is its own constructor.

type Method is Data:
  Hard{}
  Soft{}
  NoiseAdjusted{}
  Adaptive{}
  KanAdaptive{}
  NoiseAdaptive{}
  WienerGain{}
  TargetAware{}
  Guard{}
  NufftSample{}
  Unknown{}

type Decl is Data:
  Declared{m: Method}
  Undeclared{}
  NoDc{}

type Log is Data:
  Linear{}
  Logged{}
  LogUnset{}

type Src is Data:
  Estimate{}
  Committed{}
  Whitened{}
  BadSrc{}

type WBeta is Data:
  WbAbsent{}
  WbBool{}
  WbBad{}

type Basis is Data:
  NoBasis{}
  CommittedBasis{}
  IdentityBasis{}

type Plan is Data:
  Builds{m: Method, b: Basis}
  ByBackbone{}
  Off{}
  BadSource{}
  BadMethod{}
  NeedsLogState{}
  NotHard{}
  GuardNoSigma{}
  GuardNoRadius{}
  GuardLogged{}
  NoTarget{}
  BetaNotBool{}
  BetaUnread{}
  OffGridOnGrid{}
  GridOnOffGrid{}

def when(b: Bool, +x: Plan, +y: Plan) -> Plan:
  match b:
    case True{}:
      x
    case False{}:
      y

def src_known(s: Src) -> Bool:
  match s:
    case Estimate{}:
      True{}
    case Committed{}:
      True{}
    case Whitened{}:
      True{}
    case BadSrc{}:
      False{}

def supplies(s: Src) -> Bool:
  match s:
    case Estimate{}:
      False{}
    case Committed{}:
      True{}
    case Whitened{}:
      True{}
    case BadSrc{}:
      False{}

def guard_basis(s: Src) -> Basis:
  match s:
    case Estimate{}:
      NoBasis{}
    case Committed{}:
      CommittedBasis{}
    case Whitened{}:
      IdentityBasis{}
    case BadSrc{}:
      NoBasis{}

def unset(lg: Log) -> Bool:
  match lg:
    case Linear{}:
      False{}
    case Logged{}:
      False{}
    case LogUnset{}:
      True{}

def logged(lg: Log) -> Bool:
  match lg:
    case Linear{}:
      False{}
    case Logged{}:
      True{}
    case LogUnset{}:
      False{}

# VALID_DC_METHODS membership, and LINEAR_DOMAIN_DC_METHODS (every valid method but hard).
def known(m: Method) -> Bool:
  match m:
    case Unknown{}:
      False{}
    case Hard{}:
      True{}
    case Soft{}:
      True{}
    case NoiseAdjusted{}:
      True{}
    case Adaptive{}:
      True{}
    case KanAdaptive{}:
      True{}
    case NoiseAdaptive{}:
      True{}
    case WienerGain{}:
      True{}
    case TargetAware{}:
      True{}
    case Guard{}:
      True{}
    case NufftSample{}:
      True{}

def blends(m: Method) -> Bool:
  match m:
    case Unknown{}:
      False{}
    case Hard{}:
      False{}
    case Soft{}:
      True{}
    case NoiseAdjusted{}:
      True{}
    case Adaptive{}:
      True{}
    case KanAdaptive{}:
      True{}
    case NoiseAdaptive{}:
      True{}
    case WienerGain{}:
      True{}
    case TargetAware{}:
      True{}
    case Guard{}:
      True{}
    case NufftSample{}:
      True{}

def is_hard(m: Method) -> Bool:
  match m:
    case Hard{}:
      True{}
    case Soft{}:
      False{}
    case NoiseAdjusted{}:
      False{}
    case Adaptive{}:
      False{}
    case KanAdaptive{}:
      False{}
    case NoiseAdaptive{}:
      False{}
    case WienerGain{}:
      False{}
    case TargetAware{}:
      False{}
    case Guard{}:
      False{}
    case Unknown{}:
      False{}
    case NufftSample{}:
      False{}

def is_wiener(m: Method) -> Bool:
  match m:
    case WienerGain{}:
      True{}
    case Hard{}:
      False{}
    case Soft{}:
      False{}
    case NoiseAdjusted{}:
      False{}
    case Adaptive{}:
      False{}
    case KanAdaptive{}:
      False{}
    case NoiseAdaptive{}:
      False{}
    case TargetAware{}:
      False{}
    case Guard{}:
      False{}
    case Unknown{}:
      False{}
    case NufftSample{}:
      False{}

def build(m: Method, +s: Src, +lg: Log, +rad: Bool, +tgt: Bool) -> Plan:
  match m:
    case Guard{}:
      when(supplies(s), when(rad, when(logged(lg), GuardLogged{}, Builds{Guard{}, guard_basis(s)}), GuardNoRadius{}), GuardNoSigma{})
    case TargetAware{}:
      when(tgt, Builds{TargetAware{}, NoBasis{}}, NoTarget{})
    case Hard{}:
      Builds{Hard{}, NoBasis{}}
    case Soft{}:
      Builds{Soft{}, NoBasis{}}
    case NoiseAdjusted{}:
      Builds{NoiseAdjusted{}, NoBasis{}}
    case Adaptive{}:
      Builds{Adaptive{}, NoBasis{}}
    case KanAdaptive{}:
      Builds{KanAdaptive{}, NoBasis{}}
    case NoiseAdaptive{}:
      Builds{NoiseAdaptive{}, NoBasis{}}
    case WienerGain{}:
      Builds{WienerGain{}, NoBasis{}}
    case NufftSample{}:
      Builds{NufftSample{}, NoBasis{}}
    case Unknown{}:
      BadMethod{}

# wiener_learnable_beta is read only by wiener_gain, and only as a bool.
def knob(wb: WBeta, +m: Method, +s: Src, +lg: Log, +rad: Bool, +tgt: Bool) -> Plan:
  match wb:
    case WbAbsent{}:
      build(m, s, lg, rad, tgt)
    case WbBool{}:
      when(is_wiener(m), build(m, s, lg, rad, tgt), BetaUnread{})
    case WbBad{}:
      BetaNotBool{}

# VALID_DC_METHODS and OFF_GRID_DC_METHODS partition the methods: each runs on one kind of process only.
def off_grid_method(m: Method) -> Bool:
  match m:
    case NufftSample{}:
      True{}
    case Hard{}:
      False{}
    case Soft{}:
      False{}
    case NoiseAdjusted{}:
      False{}
    case Adaptive{}:
      False{}
    case KanAdaptive{}:
      False{}
    case NoiseAdaptive{}:
      False{}
    case WienerGain{}:
      False{}
    case TargetAware{}:
      False{}
    case Guard{}:
      False{}
    case Unknown{}:
      False{}

def partitioned(m: Method, +og: Bool, +p: Plan) -> Plan:
  when(off_grid_method(m), when(og, p, OffGridOnGrid{}), when(og, GridOnOffGrid{}, p))

def chosen(+m: Method, +own: Bool, +lg: Log, +s: Src, +rad: Bool, +tgt: Bool, +wb: WBeta, +og: Bool) -> Plan:
  when(known(m), when(Bool.and(blends(m), unset(lg)), NeedsLogState{}, partitioned(m, og, when(own, when(is_hard(m), ByBackbone{}, NotHard{}), knob(wb, m, s, lg, rad, tgt)))), BadMethod{})

def resolve(d: Decl, +dflt: Method, +own: Bool, +lg: Log, +s: Src, +rad: Bool, +tgt: Bool, +wb: WBeta, +og: Bool) -> Plan:
  match d:
    case Declared{+m}:
      chosen(m, own, lg, s, rad, tgt, wb, og)
    case Undeclared{}:
      chosen(dflt, own, lg, s, rad, tgt, wb, og)
    case NoDc{}:
      Off{}

def plan(+s: Src, +on: Bool, +d: Decl, +dflt: Method, +own: Bool, +lg: Log, +rad: Bool, +tgt: Bool, +wb: WBeta, +og: Bool) -> Plan:
  when(src_known(s), when(on, resolve(d, dflt, own, lg, s, rad, tgt, wb, og), Off{}), BadSource{})
