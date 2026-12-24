import Base

type Mode is Data:
  Additive{}
  AdditiveNormalized{}
  ReplaceFreeze{}
  ReplaceFreezeDc{}
  ReplaceFreezeDcT0{}
  RevealRefineDc{}
  SingleCallDc{}
  SupportOrderedDc{}
  UnknownMode{}

type Loop is Data:
  LAdditive{}
  LAdditiveNormalized{}
  LReplaceFreeze{}
  LReplaceFreezeDc{}
  LRevealRefine{}
  LSingleCall{}
  LSupportOrdered{}
  NoLoop{}
  CannotFreeze{}

type Thr is Data:
  ThrAbsent{}
  ThrNotNumber{}
  ThrOutOfRange{}
  ThrUnreachable{}
  ThrReachable{}

type Freeze is Data:
  NoThreshold{}
  Armed{}
  FUnread{}
  FNotNumber{}
  FOutOfRange{}
  FUnreachable{}

type Run is Data:
  Runs{l: Loop}
  Refused{f: Freeze}

type Writer is Data:
  WHard{}
  WSoft{}
  WNoiseAdjusted{}
  WAdaptive{}
  WKanAdaptive{}
  WTargetAware{}
  WNoiseAdaptive{}
  WWienerGain{}
  WWhitenedGuard{}
  WUnconstrained{}
  WNone{}
  WUnknown{}

type Bound is Data:
  Unbounded{}
  MaxCeilMeasured{}
  NoBound{}

type Inv is Data:
  ObservedPinned{}
  GuardDisc{}
  WienerGainInv{}
  MeasuredCeiling{}
  ObservedDiscrepancy{}
  NoInvariant{}

type Op is Data:
  DataConsistency{}
  DecayEnvelope{}
  Projection{}
  FittedTrust{}
  StepNoise{}
  UnknownOp{}

type Place is Data:
  Train{}
  InferenceOnly{}
  Undeclared{}

# A mode's own loop, its frozen call's loop, FREEZABLE_ and TERMINAL_OVERWRITE_ membership.
type MF is Data:
  MF{own: Loop, frozen: Loop, f: Bool, t0: Bool}

def facts(m: Mode) -> MF:
  match m:
    case Additive{}:
      MF{LAdditive{}, CannotFreeze{}, False{}, False{}}
    case AdditiveNormalized{}:
      MF{LAdditiveNormalized{}, CannotFreeze{}, False{}, False{}}
    case ReplaceFreeze{}:
      MF{LReplaceFreeze{}, CannotFreeze{}, False{}, False{}}
    case ReplaceFreezeDc{}:
      MF{LReplaceFreezeDc{}, CannotFreeze{}, False{}, False{}}
    case ReplaceFreezeDcT0{}:
      MF{LReplaceFreezeDc{}, LReplaceFreezeDc{}, True{}, True{}}
    case RevealRefineDc{}:
      MF{LRevealRefine{}, LReplaceFreezeDc{}, True{}, False{}}
    case SingleCallDc{}:
      MF{LSingleCall{}, CannotFreeze{}, False{}, False{}}
    case SupportOrderedDc{}:
      MF{LSupportOrdered{}, LReplaceFreezeDc{}, True{}, False{}}
    case UnknownMode{}:
      MF{NoLoop{}, NoLoop{}, False{}, False{}}

def own_of(x: MF) -> Loop:
  match x:
    case MF{+own, +frozen, +f, +t0}:
      own

def frozen_of(x: MF) -> Loop:
  match x:
    case MF{+own, +frozen, +f, +t0}:
      frozen

def freezable_of(x: MF) -> Bool:
  match x:
    case MF{+own, +frozen, +f, +t0}:
      f

def t0_of(x: MF) -> Bool:
  match x:
    case MF{+own, +frozen, +f, +t0}:
      t0

def loop(m: Mode, frozen: Bool) -> Loop:
  match frozen:
    case False{}:
      own_of(facts(m))
    case True{}:
      frozen_of(facts(m))

def gate(b: Bool, +f: Freeze) -> Freeze:
  match b:
    case True{}:
      f
    case False{}:
      FUnread{}

def freeze(m: Mode, t: Thr) -> Freeze:
  match t:
    case ThrAbsent{}:
      NoThreshold{}
    case ThrNotNumber{}:
      gate(freezable_of(facts(m)), FNotNumber{})
    case ThrOutOfRange{}:
      gate(freezable_of(facts(m)), FOutOfRange{})
    case ThrUnreachable{}:
      gate(freezable_of(facts(m)), FUnreachable{})
    case ThrReachable{}:
      gate(freezable_of(facts(m)), Armed{})

def dispatch(f: Freeze, m: Mode, reaches: Bool) -> Run:
  match f:
    case NoThreshold{}:
      Runs{loop(m, False{})}
    case Armed{}:
      Runs{loop(m, reaches)}
    case FUnread{}:
      Refused{FUnread{}}
    case FNotNumber{}:
      Refused{FNotNumber{}}
    case FOutOfRange{}:
      Refused{FOutOfRange{}}
    case FUnreachable{}:
      Refused{FUnreachable{}}

def run(+m: Mode, t: Thr, reaches: Bool) -> Run:
  dispatch(freeze(m, t), m, reaches)

def both(a: Bool, +b: Bool) -> Bool:
  match a:
    case False{}:
      False{}
    case True{}:
      b

def flip(a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

def terminal_overwrite(m: Mode, frozen: Bool, last: Bool) -> Bool:
  both(t0_of(facts(m)), both(flip(frozen), last))

def inert(hard: Bool, per_step: Bool, reveals: Bool, m: Mode, frozen: Bool, last: Bool) -> Bool:
  match hard:
    case False{}:
      False{}
    case True{}:
      match per_step:
        case False{}:
          False{}
        case True{}:
          match reveals:
            case True{}:
              False{}
            case False{}:
              flip(terminal_overwrite(m, frozen, last))

# A writer's measured_bin_bound and integrity invariant.
type WF is Data:
  WF{b: Bound, i: Inv}

def wfacts(w: Writer) -> WF:
  match w:
    case WHard{}:
      WF{Unbounded{}, ObservedPinned{}}
    case WWhitenedGuard{}:
      WF{Unbounded{}, GuardDisc{}}
    case WSoft{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WNoiseAdjusted{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WAdaptive{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WKanAdaptive{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WTargetAware{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WNoiseAdaptive{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WWienerGain{}:
      WF{MaxCeilMeasured{}, WienerGainInv{}}
    case WUnconstrained{}:
      WF{MaxCeilMeasured{}, MeasuredCeiling{}}
    case WNone{}:
      WF{NoBound{}, NoInvariant{}}
    case WUnknown{}:
      WF{NoBound{}, NoInvariant{}}

def bound_of(x: WF) -> Bound:
  match x:
    case WF{+b, +i}:
      b

def inv_of(x: WF) -> Inv:
  match x:
    case WF{+b, +i}:
      i

def ceiling(w: Writer) -> Bound:
  bound_of(wfacts(w))

def discrepancy(i: Inv) -> Inv:
  match i:
    case NoInvariant{}:
      NoInvariant{}
    case ObservedPinned{}:
      ObservedDiscrepancy{}
    case GuardDisc{}:
      ObservedDiscrepancy{}
    case WienerGainInv{}:
      ObservedDiscrepancy{}
    case MeasuredCeiling{}:
      ObservedDiscrepancy{}
    case ObservedDiscrepancy{}:
      ObservedDiscrepancy{}

def trusted(+i: Inv, fitted: Bool) -> Inv:
  match fitted:
    case True{}:
      discrepancy(i)
    case False{}:
      i

def invariant(w: Writer, fitted: Bool) -> Inv:
  trusted(inv_of(wfacts(w)), fitted)

def placement(o: Op) -> Place:
  match o:
    case DataConsistency{}:
      Train{}
    case DecayEnvelope{}:
      Train{}
    case Projection{}:
      Train{}
    case FittedTrust{}:
      Train{}
    case StepNoise{}:
      InferenceOnly{}
    case UnknownOp{}:
      Undeclared{}

def refuses_place(p: Place) -> Bool:
  match p:
    case Train{}:
      False{}
    case InferenceOnly{}:
      True{}
    case Undeclared{}:
      True{}

def refuses(o: Op) -> Bool:
  refuses_place(placement(o))
