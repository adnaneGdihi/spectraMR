import Base
import ./model.bend as M

# Intent: a declared `validation.sampling.sweep` runs only when every point measures what
# the sweep claims to vary, on the held-out test set (owner directive, sampler-sweep
# programme, 2026-11-21). The grid is a non-empty, finite, strictly increasing list of
# values at least 1, integers under nfe. The arm declares a test set that a metric pass
# scores (not a calibration certificate). A cfg sweep needs the field-guided sampler with
# a trained null-field path; an nfe sweep needs a sampler that takes a step count and no
# value beyond the diffusion horizon where it is known. Every point must draw the same
# noise, so a nondeterministic sampler refuses. Any other shape refuses at launch with
# its own reason; nothing falls back to a default (non-negotiable 3). A fact is read only
# under the axis it concerns. Owned by a human.
#
# Scope: proved of `sampler_sweep_admission`
# (infrastructure/training/sampler_sweep_admission.py) and its grid rows
# `sweep_grid_refusal` (config/schemas/sampler_sweep.py), with `model_is_spec` equating
# the model to `spec_admissible` and `spec_why` on every input of the abstraction stated
# in model.bend: grids of at most three values over five value classes (non-finite, 0.5,
# 1, 1.5, 2), num_timesteps in {None, 1, 2}. tests/verification/bend/
# test_bend_sampler_sweep_admission.py compares the Python with the model on every such
# grid (nan, inf and -inf standing for the non-finite class) under nfe, cfg and an unknown
# axis, crossed with the facts, and maps each refusal to its `REASONS` key, which must
# equal the model's reasons; it also runs the adapter `sweep_admission_from_run` on
# namespace stand-ins for the config and the strategy's `sampler_sweep_facts`. Not
# covered: grids longer than three or values outside the five classes; that the strategy
# publishes true facts about its sampler; that the launch refuses on the verdict.

def ok_of(a: M.Adm) -> Bool:
  match a:
    case M.Adm{+o, +w}:
      o

def why_of(a: M.Adm) -> M.Why:
  match a:
    case M.Adm{+o, +w}:
      w

def is_clear(w: M.Why) -> Bool:
  match w:
    case M.Clear{}:
      True{}
    case M.UnknownAxis{}:
      False{}
    case M.EmptyGrid{}:
      False{}
    case M.NonFinite{}:
      False{}
    case M.BelowOne{}:
      False{}
    case M.Duplicate{}:
      False{}
    case M.NotIncreasing{}:
      False{}
    case M.NfeNotInteger{}:
      False{}
    case M.NoTestSet{}:
      False{}
    case M.CalibrationOwnsTest{}:
      False{}
    case M.CfgNotFieldGuided{}:
      False{}
    case M.CfgNullPathUntrained{}:
      False{}
    case M.NoStepParameter{}:
      False{}
    case M.NfeAboveHorizon{}:
      False{}
    case M.Nondeterministic{}:
      False{}

# The value classes in numeric order (the non-finite class compares as nothing).
def pos(v: M.Val) -> Nat:
  match v:
    case M.NonFin{}:
      0n
    case M.Half{}:
      1n
    case M.One{}:
      2n
    case M.OneHalf{}:
      3n
    case M.Two{}:
      4n

def less(a: M.Val, b: M.Val) -> Bool:
  Nat.is_lt(pos(a), pos(b))

def eq(a: M.Val, b: M.Val) -> Bool:
  Nat.is_eq(pos(a), pos(b))

def fin(v: M.Val) -> Bool:
  Bool.not(Nat.is_eq(pos(v), 0n))

def ge1(v: M.Val) -> Bool:
  Nat.is_lt(1n, pos(v))

def whole(v: M.Val) -> Bool:
  match v:
    case M.NonFin{}:
      False{}
    case M.Half{}:
      False{}
    case M.One{}:
      True{}
    case M.OneHalf{}:
      False{}
    case M.Two{}:
      True{}

def ok_val(+v: M.Val) -> Bool:
  Bool.and(fin(v), ge1(v))

# A grid an admitted sweep may run: non-empty, finite, >= 1, strictly increasing.
def increasing_grid(g: M.Grid) -> Bool:
  match g:
    case M.G0{}:
      False{}
    case M.G1{+a}:
      ok_val(a)
    case M.G2{+a, +b}:
      Bool.and(ok_val(a), Bool.and(ok_val(b), less(a, b)))
    case M.G3{+a, +b, +c}:
      Bool.and(ok_val(a), Bool.and(ok_val(b), Bool.and(ok_val(c), Bool.and(less(a, b), less(b, c)))))

def all_whole(g: M.Grid) -> Bool:
  match g:
    case M.G0{}:
      True{}
    case M.G1{+a}:
      whole(a)
    case M.G2{+a, +b}:
      Bool.and(whole(a), whole(b))
    case M.G3{+a, +b, +c}:
      Bool.and(whole(a), Bool.and(whole(b), whole(c)))

def spec_grid_valid(ax: M.Axis, +g: M.Grid) -> Bool:
  match ax:
    case M.Nfe{}:
      Bool.and(increasing_grid(g), all_whole(g))
    case M.Cfg{}:
      increasing_grid(g)
    case M.AxOther{}:
      False{}

def past(h: M.Horizon, +v: M.Val) -> Bool:
  match h:
    case M.HNone{}:
      False{}
    case M.H1{}:
      Nat.is_lt(2n, pos(v))
    case M.H2{}:
      Nat.is_lt(4n, pos(v))

# max(values) exceeds the horizon.
def spec_exceeds(+h: M.Horizon, g: M.Grid) -> Bool:
  match g:
    case M.G0{}:
      False{}
    case M.G1{+a}:
      past(h, a)
    case M.G2{+a, +b}:
      Bool.or(past(h, a), past(h, b))
    case M.G3{+a, +b, +c}:
      Bool.or(past(h, a), Bool.or(past(h, b), past(h, c)))

def axis_facts(ax: M.Axis, +g: M.Grid, +fg: Bool, +gt: Bool, +sc: Bool, +h: M.Horizon) -> Bool:
  match ax:
    case M.Nfe{}:
      Bool.and(sc, Bool.not(spec_exceeds(h, g)))
    case M.Cfg{}:
      Bool.and(fg, gt)
    case M.AxOther{}:
      False{}

# Admitted exactly when the grid is valid, a test set is declared and scored by a metric
# pass, the axis facts hold and the sampler is deterministic.
def spec_admissible(+ax: M.Axis, +g: M.Grid, +test: Bool, +cal: Bool, +fg: Bool, +gt: Bool, +sc: Bool, +h: M.Horizon, +det: Bool) -> Bool:
  Bool.and(spec_grid_valid(ax, g), Bool.and(test, Bool.and(Bool.not(cal), Bool.and(axis_facts(ax, g, fg, gt, sc, h), det))))

def first(b: Bool, +x: M.Why, +y: M.Why) -> M.Why:
  match b:
    case True{}:
      x
    case False{}:
      y

def chain(+nf: Bool, +lo: Bool, +dup: Bool, +dec: Bool, +nonint: Bool, +rest: M.Why) -> M.Why:
  first(nf, M.NonFinite{}, first(lo, M.BelowOne{}, first(dup, M.Duplicate{}, first(dec, M.NotIncreasing{}, first(nonint, M.NfeNotInteger{}, rest)))))

def nf(+v: M.Val) -> Bool:
  Bool.not(fin(v))

def lo(+v: M.Val) -> Bool:
  Bool.not(ge1(v))

def run_why(nfe: Bool, +g: M.Grid, +test: Bool, +cal: Bool, +fg: Bool, +gt: Bool, +sc: Bool, +h: M.Horizon, +det: Bool) -> M.Why:
  match nfe:
    case True{}:
      first(Bool.not(test), M.NoTestSet{}, first(cal, M.CalibrationOwnsTest{}, first(Bool.not(sc), M.NoStepParameter{}, first(spec_exceeds(h, g), M.NfeAboveHorizon{}, first(Bool.not(det), M.Nondeterministic{}, M.Clear{})))))
    case False{}:
      first(Bool.not(test), M.NoTestSet{}, first(cal, M.CalibrationOwnsTest{}, first(Bool.not(fg), M.CfgNotFieldGuided{}, first(Bool.not(gt), M.CfgNullPathUntrained{}, first(Bool.not(det), M.Nondeterministic{}, M.Clear{})))))

def grid_why(g: M.Grid, +nfe: Bool, +test: Bool, +cal: Bool, +fg: Bool, +gt: Bool, +sc: Bool, +h: M.Horizon, +det: Bool) -> M.Why:
  match g:
    case M.G0{}:
      M.EmptyGrid{}
    case M.G1{+a}:
      chain(nf(a), lo(a), False{}, False{}, Bool.and(nfe, Bool.not(whole(a))), run_why(nfe, M.G1{a}, test, cal, fg, gt, sc, h, det))
    case M.G2{+a, +b}:
      chain(Bool.or(nf(a), nf(b)), Bool.or(lo(a), lo(b)), eq(a, b), Bool.not(less(a, b)), Bool.and(nfe, Bool.not(Bool.and(whole(a), whole(b)))), run_why(nfe, M.G2{a, b}, test, cal, fg, gt, sc, h, det))
    case M.G3{+a, +b, +c}:
      chain(Bool.or(nf(a), Bool.or(nf(b), nf(c))), Bool.or(lo(a), Bool.or(lo(b), lo(c))), Bool.or(eq(a, b), Bool.or(eq(a, c), eq(b, c))), Bool.or(Bool.not(less(a, b)), Bool.not(less(b, c))), Bool.and(nfe, Bool.not(Bool.and(whole(a), Bool.and(whole(b), whole(c))))), run_why(nfe, M.G3{a, b, c}, test, cal, fg, gt, sc, h, det))

# The reason of the first row that fails: the grid rows in the order axis, empty,
# non-finite, below one, duplicate, not increasing, nfe integrality; then no test set,
# calibration, the axis facts, and determinism.
def spec_why(ax: M.Axis, +g: M.Grid, +test: Bool, +cal: Bool, +fg: Bool, +gt: Bool, +sc: Bool, +h: M.Horizon, +det: Bool) -> M.Why:
  match ax:
    case M.Nfe{}:
      grid_why(g, True{}, test, cal, fg, gt, sc, h, det)
    case M.Cfg{}:
      grid_why(g, False{}, test, cal, fg, gt, sc, h, det)
    case M.AxOther{}:
      M.UnknownAxis{}

# Admitted exactly when the spec admits: safety and liveness in one.
law admitted_iff_spec:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(ax, g, test, cal, fg, gt, sc, h, det)) == spec_admissible(ax, g, test, cal, fg, gt, sc, h, det) : Bool}

# The reason is None exactly when the sweep is admissible.
law reason_clear_iff_admissible:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {is_clear(why_of(M.decide(ax, g, test, cal, fg, gt, sc, h, det))) == spec_admissible(ax, g, test, cal, fg, gt, sc, h, det) : Bool}

# A refusal names the first row that fails, in the documented order.
law reason_is_first_match:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {why_of(M.decide(ax, g, test, cal, fg, gt, sc, h, det)) == spec_why(ax, g, test, cal, fg, gt, sc, h, det) : M.Why}

# An admitted grid is non-empty, finite, at least 1 and strictly increasing (so free of
# repeats).
law admitted_grid_is_valid:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {Bool.and(ok_of(M.decide(ax, g, test, cal, fg, gt, sc, h, det)), Bool.not(increasing_grid(g))) == False{} : Bool}

# An axis outside nfe and cfg refuses.
law unknown_axis_refuses:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(M.AxOther{}, g, test, cal, fg, gt, sc, h, det)) == False{} : Bool}

# No admission without a declared test set.
law no_test_set_refuses:
  for ax: M.Axis
  for g: M.Grid
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(ax, g, False{}, cal, fg, gt, sc, h, det)) == False{} : Bool}

# A strategy that scores the test split with its calibration certificate refuses.
law calibration_owns_test_refuses:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(ax, g, test, True{}, fg, gt, sc, h, det)) == False{} : Bool}

# A cfg sweep needs the field-guided sampler and a trained null-field path.
law cfg_needs_field_guidance:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(M.Cfg{}, g, test, cal, False{}, gt, sc, h, det)) == False{} : Bool}

law cfg_needs_trained_null_path:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(M.Cfg{}, g, test, cal, fg, False{}, sc, h, det)) == False{} : Bool}

# An nfe sweep needs a sampler that takes a step count.
law nfe_needs_step_consumer:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for h: M.Horizon
  for det: Bool
  {ok_of(M.decide(M.Nfe{}, g, test, cal, fg, gt, False{}, h, det)) == False{} : Bool}

# An admitted nfe sweep never exceeds a known diffusion horizon.
law nfe_within_horizon:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {Bool.and(ok_of(M.decide(M.Nfe{}, g, test, cal, fg, gt, sc, h, det)), spec_exceeds(h, g)) == False{} : Bool}

# An admitted nfe sweep holds integers only.
law nfe_values_integral:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {Bool.and(ok_of(M.decide(M.Nfe{}, g, test, cal, fg, gt, sc, h, det)), Bool.not(all_whole(g))) == False{} : Bool}

# A sampler that draws unseeded noise refuses.
law nondeterministic_refuses:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  {ok_of(M.decide(ax, g, test, cal, fg, gt, sc, h, False{})) == False{} : Bool}

# field_guided and guidance_trained do not change an nfe verdict.
law nfe_ignores_guidance:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {M.decide(M.Nfe{}, g, test, cal, fg, gt, sc, h, det) == M.decide(M.Nfe{}, g, test, cal, False{}, False{}, sc, h, det) : M.Adm}

# step_consumer and num_timesteps do not change a cfg verdict.
law cfg_ignores_steps:
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {M.decide(M.Cfg{}, g, test, cal, fg, gt, sc, h, det) == M.decide(M.Cfg{}, g, test, cal, fg, gt, False{}, M.HNone{}, det) : M.Adm}

# The model is the policy, on every input.
law model_is_spec:
  for ax: M.Axis
  for g: M.Grid
  for test: Bool
  for cal: Bool
  for fg: Bool
  for gt: Bool
  for sc: Bool
  for h: M.Horizon
  for det: Bool
  {M.decide(ax, g, test, cal, fg, gt, sc, h, det) == M.Adm{spec_admissible(ax, g, test, cal, fg, gt, sc, h, det), spec_why(ax, g, test, cal, fg, gt, sc, h, det)} : M.Adm}
