import Base

# infrastructure.training.sampler_sweep_admission.sampler_sweep_admission, with the grid
# rows of config.schemas.sampler_sweep.sweep_grid_refusal, as a decision.
#
# Abstraction: a grid is a tuple of at most three values, each one of five classes that
# stand for the floats the differential test draws: NonFin (nan, inf, -inf), Half (0.5),
# One (1.0), OneHalf (1.5) and Two (2.0). The non-finite stand-ins share a class because
# the non_finite row precedes every row that compares values. max_nfe is None, 1 or
# 2; step_consumer is classified as present or absent. Python supplies the classified
# axis (AxOther for a name outside nfe/cfg) and the boolean facts as given. Rows run in
# the Python order: the seven grid rows, then the test set, the calibration owner, the
# axis-specific facts (cfg: field guidance, trained null path; nfe: step consumer,
# max_nfe), and determinism.

type Axis is Data:
  Nfe{}
  Cfg{}
  AxOther{}

type Val is Data:
  NonFin{}
  Half{}
  One{}
  OneHalf{}
  Two{}

type Grid is Data:
  G0{}
  G1{a: Val}
  G2{a: Val, b: Val}
  G3{a: Val, b: Val, c: Val}

type Horizon is Data:
  HNone{}
  H1{}
  H2{}

# One constructor per REASONS key; Clear stands for reason None.
type Why is Data:
  Clear{}
  UnknownAxis{}
  EmptyGrid{}
  NonFinite{}
  BelowOne{}
  Duplicate{}
  NotIncreasing{}
  NfeNotInteger{}
  NoTestSet{}
  CalibrationOwnsTest{}
  CfgNotFieldGuided{}
  CfgNullPathUntrained{}
  NoStepParameter{}
  NfeAboveHorizon{}
  Nondeterministic{}

type Adm is Data:
  Adm{ok: Bool, why: Why}

def rank(v: Val) -> U32:
  match v:
    case NonFin{}:
      0
    case Half{}:
      1
    case One{}:
      2
    case OneHalf{}:
      3
    case Two{}:
      4

def finite(v: Val) -> Bool:
  match v:
    case NonFin{}:
      False{}
    case Half{}:
      True{}
    case One{}:
      True{}
    case OneHalf{}:
      True{}
    case Two{}:
      True{}

def below_one(v: Val) -> Bool:
  match v:
    case NonFin{}:
      False{}
    case Half{}:
      True{}
    case One{}:
      False{}
    case OneHalf{}:
      False{}
    case Two{}:
      False{}

def integral(v: Val) -> Bool:
  match v:
    case NonFin{}:
      False{}
    case Half{}:
      False{}
    case One{}:
      True{}
    case OneHalf{}:
      False{}
    case Two{}:
      True{}

# value > horizon, for the finite classes the horizon check can meet.
def above(h: Horizon, v: Val) -> Bool:
  match h:
    case HNone{}:
      False{}
    case H1{}:
      U32.is_lt(2, rank(v))
    case H2{}:
      U32.is_lt(4, rank(v))

def same(a: Val, b: Val) -> Bool:
  U32.is_eq(rank(a), rank(b))

def not_after(a: Val, b: Val) -> Bool:
  Bool.not(U32.is_lt(rank(a), rank(b)))

def or3(x: Bool, +y: Bool, +z: Bool) -> Bool:
  Bool.or(x, Bool.or(y, z))

def pick(b: Bool, +x: Why, +y: Why) -> Why:
  match b:
    case True{}:
      x
    case False{}:
      y

# The value rows after emptiness: non-finite, below one, duplicate, not increasing, then
# integrality under nfe. Each flag is "any value (or pair) violates".
def rows(+nf: Bool, +lo: Bool, +dup: Bool, +dec: Bool, +nonint: Bool) -> Why:
  pick(nf, NonFinite{}, pick(lo, BelowOne{}, pick(dup, Duplicate{}, pick(dec, NotIncreasing{}, pick(nonint, NfeNotInteger{}, Clear{})))))

def grid_rows(g: Grid, +nfe: Bool) -> Why:
  match g:
    case G0{}:
      EmptyGrid{}
    case G1{+a}:
      rows(Bool.not(finite(a)), below_one(a), False{}, False{}, Bool.and(nfe, Bool.not(integral(a))))
    case G2{+a, +b}:
      rows(Bool.or(Bool.not(finite(a)), Bool.not(finite(b))), Bool.or(below_one(a), below_one(b)), same(a, b), not_after(a, b), Bool.and(nfe, Bool.not(Bool.and(integral(a), integral(b)))))
    case G3{+a, +b, +c}:
      rows(or3(Bool.not(finite(a)), Bool.not(finite(b)), Bool.not(finite(c))), or3(below_one(a), below_one(b), below_one(c)), or3(same(a, b), same(a, c), same(b, c)), Bool.or(not_after(a, b), not_after(b, c)), Bool.and(nfe, Bool.not(Bool.and(integral(a), Bool.and(integral(b), integral(c))))))

def grid_refusal(ax: Axis, +g: Grid) -> Why:
  match ax:
    case Nfe{}:
      grid_rows(g, True{})
    case Cfg{}:
      grid_rows(g, False{})
    case AxOther{}:
      UnknownAxis{}

# max(values) > max_nfe, as "some value exceeds it".
def exceeds(+h: Horizon, g: Grid) -> Bool:
  match g:
    case G0{}:
      False{}
    case G1{+a}:
      above(h, a)
    case G2{+a, +b}:
      Bool.or(above(h, a), above(h, b))
    case G3{+a, +b, +c}:
      or3(above(h, a), above(h, b), above(h, c))

def refuse(+w: Why) -> Adm:
  Adm{False{}, w}

def when(b: Bool, +x: Adm, +y: Adm) -> Adm:
  match b:
    case True{}:
      x
    case False{}:
      y

def by_axis(ax: Axis, +g: Grid, +fg: Bool, +gt: Bool, +sc: Bool, +h: Horizon, +det: Bool) -> Adm:
  match ax:
    case Cfg{}:
      when(fg, when(gt, when(det, Adm{True{}, Clear{}}, refuse(Nondeterministic{})), refuse(CfgNullPathUntrained{})), refuse(CfgNotFieldGuided{}))
    case Nfe{}:
      when(sc, when(exceeds(h, g), refuse(NfeAboveHorizon{}), when(det, Adm{True{}, Clear{}}, refuse(Nondeterministic{}))), refuse(NoStepParameter{}))
    case AxOther{}:
      refuse(UnknownAxis{})

def after_grid(w: Why, +ax: Axis, +g: Grid, +test: Bool, +cal: Bool, +fg: Bool, +gt: Bool, +sc: Bool, +h: Horizon, +det: Bool) -> Adm:
  match w:
    case Clear{}:
      when(test, when(cal, refuse(CalibrationOwnsTest{}), by_axis(ax, g, fg, gt, sc, h, det)), refuse(NoTestSet{}))
    case UnknownAxis{}:
      refuse(UnknownAxis{})
    case EmptyGrid{}:
      refuse(EmptyGrid{})
    case NonFinite{}:
      refuse(NonFinite{})
    case BelowOne{}:
      refuse(BelowOne{})
    case Duplicate{}:
      refuse(Duplicate{})
    case NotIncreasing{}:
      refuse(NotIncreasing{})
    case NfeNotInteger{}:
      refuse(NfeNotInteger{})
    case NoTestSet{}:
      refuse(NoTestSet{})
    case CalibrationOwnsTest{}:
      refuse(CalibrationOwnsTest{})
    case CfgNotFieldGuided{}:
      refuse(CfgNotFieldGuided{})
    case CfgNullPathUntrained{}:
      refuse(CfgNullPathUntrained{})
    case NoStepParameter{}:
      refuse(NoStepParameter{})
    case NfeAboveHorizon{}:
      refuse(NfeAboveHorizon{})
    case Nondeterministic{}:
      refuse(Nondeterministic{})

def decide(+ax: Axis, +g: Grid, +test: Bool, +cal: Bool, +fg: Bool, +gt: Bool, +sc: Bool, +h: Horizon, +det: Bool) -> Adm:
  after_grid(grid_refusal(ax, g), ax, g, test, cal, fg, gt, sc, h, det)
