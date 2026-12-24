import Base
import ./model.bend as M

# Intent, stated independently of model.bend. A k-space cold-diffusion arm trains the
# acceleration ladder its YAML declares, over the lines the scan actually acquired
# (constitution Article 1, adopted 2026-11-20: a run does what its YAML declares). A rung's
# budget is counted over the acquired support, never over lines that hold nothing (#2160,
# as cited by acquired_line_budget.py); a 2-D grid family counts acquired bins the same
# way. Denser rungs keep at least as many lines as sparser ones, distinct declared rungs
# keep distinct counts, and the rungs nest (the forward process x_t = x0 * M_t with nested
# masks, docs/explanation/kspace_reverse_processes.md). A rung keeps only acquired lines,
# exactly its budget of them, and the whole ACS core when its budget covers it; a ladder
# whose top rung keeps the core alone is a pure low-pass and is refused (#1069). The
# training draw stays inside the declared horizon: t = 0 is trained exactly when it is a
# rung the sampler uses (#535), a range with no timestep at or above the floor is refused
# rather than drawn (non-negotiable 3), the curriculum cap never exceeds T and never falls
# as the declared ramp advances, and on the cohort ladders each timestep maps to one rung,
# in order, exactly when the ladder has one rung per timestep. The P6 sprint brief these
# laws were first drafted against (plans/kspace-m4raw-laws-for-signoff.md, cited by
# e26b563360) is not in the repository; the citations above are what can be found.
# Owned by a human.
#
# Scope: proved of the decision models of `acquired_budget`, `budget_lines` and
# `core_budget_defect` (src/spectramr/models/diffusion/acquired_line_budget.py),
# `KSpaceUndersamplingProcess.acquired_support` (models/diffusion/kspace_process/
# process_budget.py), `min_meaningful_timestep` (kspace_process/ladder_declared.py),
# `_curriculum_timestep_cap` and `sample_timesteps` (infrastructure/training/strategies/
# diffusion/timesteps.py) and the step schedule's rung index (infrastructure/physics/
# sampling/schedule.py), given their inputs. The differential supplies from live code each
# ladder's full-support `kept` counts, strictness and core size from the built process, the
# ranked (acquired, core) flags per line, and each mask family's support kind. Not covered:
# how the ranking itself is built (rank_lines, rank_bins); dynamic per-sample masks
# (dynamic_lines); trajectory (radial, spiral) families, which have no acquired support
# here; the rung-index law beyond the five cohort sizes 24, 28, 29, 31 and 35; tensor
# arithmetic, devices and dtypes.

# --- Arithmetic the spec uses (definitions, not intent) ---

def spec_min(a: Nat, b: Nat) -> Nat:
  match a b:
    case 0n _:
      0n
    case 1n+p 0n:
      0n
    case 1n+p 1n+q:
      1n+spec_min(p, q)

def spec_max(a: Nat, b: Nat) -> Nat:
  match a b:
    case 0n _:
      b
    case 1n+p 0n:
      1n+p
    case 1n+p 1n+q:
      1n+spec_max(p, q)

def spec_imp(a: Bool, b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      True{}

# torch.round, half to even, of quotient q with remainder m over n: the cascade the budget
# must reproduce at full support rounds this way.
def spec_half_even(gt: Bool, eq: Bool, +q: U32) -> U32:
  match gt:
    case True{}:
      (q + 1 : U32)
    case False{}:
      match eq:
        case True{}:
          (q + U32.mod(q, 2) : U32)
        case False{}:
          q

def spec_split(+q: U32, +m: U32, +n: U32) -> Nat:
  U32.to_nat(spec_half_even(U32.is_gt((2 * m : U32), n), U32.is_eq((2 * m : U32), n), q))

# A rung's share of the acquired lines: kept * a / n, rounded.
def spec_round(+k: U32, +a: U32, +n: U32) -> Nat:
  spec_split(U32.div((k * a : U32), n), U32.mod((k * a : U32), n), n)

# --- The budget ---

# Whether `kept` drops from this rung to the next sparser one: a distinct declared rung.
def spec_drops(+k: U32, +rest: +List<U32>) -> Bool:
  match rest:
    case Nil{}:
      False{}
    case Con{+k1, +t}:
      U32.is_lt(k1, k)

# On a strict ladder a distinct rung keeps at least one line more than the next sparser one.
def spec_lift(+s: Bool, +r: Nat, +d: Bool, +b: Nat) -> Nat:
  match s:
    case True{}:
      match d:
        case True{}:
          spec_max(r, 1n+b)
        case False{}:
          spec_max(r, b)
    case False{}:
      r

def spec_onto(+s: Bool, +r: Nat, +d: Bool, +bs: +List<Nat>) -> +List<Nat>:
  match bs:
    case Nil{}:
      [r]
    case Con{+b, +t}:
      spec_lift(s, r, d, b) <> (b <> t)

# The budget per rung, densest first: each rung's share of the acquired lines, lifted.
def spec_budget(+s: Bool, +ks: +List<U32>, +a: U32, +n: U32) -> +List<Nat>:
  match ks:
    case Nil{}:
      []
    case Con{+k, +rest}:
      spec_onto(s, spec_round(k, a, n), spec_drops(k, rest), spec_budget(s, rest, a, n))

def spec_first(+bs: +List<Nat>) -> Nat:
  match bs:
    case Nil{}:
      0n
    case Con{+b, _}:
      b

def spec_last(+bs: +List<Nat>) -> Nat:
  match bs:
    case Nil{}:
      0n
    case Con{+b, +t}:
      match t:
        case Nil{}:
          b
        case Con{_, _}:
          spec_last(t)

# Each rung keeps at least what the next sparser rung keeps.
def spec_non_increasing(+bs: +List<Nat>) -> Bool:
  match bs:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match t:
        case Nil{}:
          Bool.and(Nat.is_le(0n, h), True{})
        case Con{+b, +u}:
          Bool.and(Nat.is_le(b, h), spec_non_increasing(b <> u))

# Wherever `kept` drops, the denser rung keeps strictly more than the next sparser one.
def spec_strict(+ks: +List<U32>, +bs: +List<Nat>) -> Bool:
  match ks:
    case Nil{}:
      True{}
    case Con{+k, +rest}:
      match bs:
        case Nil{}:
          True{}
        case Con{+x, +t}:
          match t:
            case Nil{}:
              True{}
            case Con{+b, +u}:
              Bool.and(spec_imp(spec_drops(k, rest), Nat.is_le(1n+b, x)), spec_strict(rest, b <> u))

# --- The ranked selection ---

# Every kept line is an acquired line.
def spec_acquired(+ls: +List<M.Line>, +ks: +List<Bool>) -> Bool:
  match ls:
    case Nil{}:
      True{}
    case Con{+l, +rest}:
      match l:
        case M.Line{acq, _}:
          match ks:
            case Nil{}:
              True{}
            case Con{+k, +kt}:
              Bool.and(spec_imp(k, acq), spec_acquired(rest, kt))

# No line is a core line.
def spec_no_core(+ls: +List<M.Line>) -> Bool:
  match ls:
    case Nil{}:
      True{}
    case Con{+l, +t}:
      match l:
        case M.Line{_, core}:
          match core:
            case True{}:
              False{}
            case False{}:
              spec_no_core(t)

# The ranking puts the core first: every core line is acquired, and no core line follows
# an acquired line outside the core.
def spec_core_ranks_first(+ls: +List<M.Line>) -> Bool:
  match ls:
    case Nil{}:
      True{}
    case Con{+l, +rest}:
      match l:
        case M.Line{acq, core}:
          match acq:
            case True{}:
              match core:
                case True{}:
                  spec_core_ranks_first(rest)
                case False{}:
                  spec_no_core(rest)
            case False{}:
              match core:
                case True{}:
                  False{}
                case False{}:
                  spec_core_ranks_first(rest)

# The budget covers the core: b is at least the number of core lines.
def spec_covers_core(+ls: +List<M.Line>, +b: Nat) -> Bool:
  match ls:
    case Nil{}:
      True{}
    case Con{+l, +rest}:
      match l:
        case M.Line{_, core}:
          match core:
            case True{}:
              match b:
                case 0n:
                  False{}
                case 1n+p:
                  spec_covers_core(rest, p)
            case False{}:
              spec_covers_core(rest, b)

# Every core line is kept.
def spec_core_kept(+ls: +List<M.Line>, +ks: +List<Bool>) -> Bool:
  match ls:
    case Nil{}:
      True{}
    case Con{+l, +rest}:
      match l:
        case M.Line{_, core}:
          match core:
            case True{}:
              match ks:
                case Nil{}:
                  True{}
                case Con{+k, +kt}:
                  Bool.and(k, spec_core_kept(rest, kt))
            case False{}:
              match ks:
                case Nil{}:
                  True{}
                case Con{_, +kt}:
                  spec_core_kept(rest, kt)

# Every line kept by the first selection is kept by the second.
def spec_nested(+xs: +List<Bool>, +ys: +List<Bool>) -> Bool:
  match xs:
    case Nil{}:
      True{}
    case Con{+x, +xt}:
      match ys:
        case Nil{}:
          True{}
        case Con{+y, +yt}:
          Bool.and(spec_imp(x, y), spec_nested(xt, yt))

def spec_kept_count(+ks: +List<Bool>) -> Nat:
  match ks:
    case Nil{}:
      0n
    case Con{+k, +t}:
      match k:
        case True{}:
          1n+spec_kept_count(t)
        case False{}:
          spec_kept_count(t)

# min(b, the number of acquired lines): what a rung with budget b keeps.
def spec_keeps(+ls: +List<M.Line>, +b: Nat) -> Nat:
  match ls:
    case Nil{}:
      0n
    case Con{+l, +rest}:
      match l:
        case M.Line{acq, _}:
          match acq:
            case False{}:
              spec_keeps(rest, b)
            case True{}:
              match b:
                case 0n:
                  spec_keeps(rest, 0n)
                case 1n+p:
                  1n+spec_keeps(rest, p)

# --- The schedule's rung index on the cohort ladders ---

# The rung counts of the cohort ladders (35, 31, 29, 24 line rungs; 28 grid rungs).
type S is Data:
  S24{}
  S28{}
  S29{}
  S31{}
  S35{}

def spec_size(s: S) -> U32:
  match s:
    case S24{}:
      24
    case S28{}:
      28
    case S29{}:
      29
    case S31{}:
      31
    case S35{}:
      35

def spec_indices(n: Nat, +k: U32, +tt: U32, +t: U32) -> +List<U32>:
  match n:
    case 0n:
      []
    case 1n+m:
      M.rung_index(t, k, tt) <> spec_indices(m, k, tt, (t + 1 : U32))

def spec_upto(n: Nat, +r: U32) -> +List<U32>:
  match n:
    case 0n:
      []
    case 1n+m:
      r <> spec_upto(m, (r + 1 : U32))

def spec_same(+xs: +List<U32>, +ys: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      match ys:
        case Nil{}:
          True{}
        case Con{_, _}:
          False{}
    case Con{+x, +xt}:
      match ys:
        case Nil{}:
          False{}
        case Con{+y, +yt}:
          Bool.and(U32.is_eq(x, y), spec_same(xt, yt))

# Timestep t of T uses rung t of K, in order, for every t: one rung per timestep.
def spec_one_rung_each(+k: U32, +tt: U32) -> Bool:
  spec_same(spec_indices(U32.to_nat(tt), k, tt, 0), spec_upto(U32.to_nat(k), 0))

# --- Laws ---

# Refinement: the budget model is the budget the intent describes.
law model_is_spec:
  for +strict: Bool
  for +ks: +List<U32>
  for +a: U32
  for +n: U32
  {M.budget(strict, ks, a, n) == spec_budget(strict, ks, a, n) : +List<Nat>}

# t = 0 is trained exactly when the identity rung is trained or the densest rung undersamples (#535).
law floor_is_zero_iff_identity_or_undersampled:
  for +u: Bool
  {[Nat.is_eq(M.t_low(True{}, u), 0n), Nat.is_eq(M.t_low(False{}, u), 0n)] == [True{}, u] : List<Bool>}

# A draw range is refused exactly when no timestep lies at or above the floor (non-negotiable 3).
law range_refused_iff_empty:
  for +tl: Nat
  for +c: Nat
  for +tt: Nat
  {M.admitted(tl, M.high(tl, c, tt)) == Nat.is_le(1n+tl, tt) : Bool}

# The curriculum cap leaves room above the floor and never exceeds the declared horizon T.
law cap_within_floor_and_horizon:
  for +tl: Nat
  for +tt: Nat
  for +raw: Nat
  {[Nat.is_le(spec_min(tt, 2n+tl), M.cap(tl, tt, raw)), Nat.is_le(M.cap(tl, tt, raw), tt)] == [True{}, True{}] : List<Bool>}

# Every draw, with or without the curriculum, stays below the declared horizon T.
law draws_stay_below_the_horizon:
  for +tl: Nat
  for +tt: Nat
  for +raw: Nat
  {[Nat.is_le(M.high(tl, tt, tt), tt), Nat.is_le(M.high(tl, M.cap(tl, tt, raw), tt), tt)] == [True{}, True{}] : List<Bool>}

# The cap never falls as the declared ramp advances.
law cap_is_monotone:
  for +tl: Nat
  for +tt: Nat
  for +r1: Nat
  for +r2: Nat
  for h: {Nat.is_le(r1, r2) == True{} : Bool}
  {Nat.is_le(M.cap(tl, tt, r1), M.cap(tl, tt, r2)) == True{} : Bool}

# A line family counts acquired lines and a grid family acquired bins, never the full grid (#2160).
law budget_counts_over_the_acquired_support:
  {[M.support(M.LineFamily{}), M.support(M.GridFamily{})] == [M.Lines{}, M.Bins{}] : List<M.Support>}

# A denser rung keeps at least as many acquired lines as a sparser one.
law budget_non_increasing:
  for +ks: +List<U32>
  for +a: U32
  for +n: U32
  {spec_non_increasing(M.budget(True{}, ks, a, n)) == True{} : Bool}

# Distinct declared rungs keep distinct counts, so no two declared accelerations collapse.
law distinct_rungs_strictly_decrease:
  for +ks: +List<U32>
  for +a: U32
  for +n: U32
  {spec_strict(ks, M.budget(True{}, ks, a, n)) == True{} : Bool}

# A ladder is admitted exactly when its top rung keeps a line beyond the core (#1069) and its densest rung fits the scan.
law admitted_ladder_holds_core_and_fits:
  for +strict: Bool
  for +c: Nat
  for +ks: +List<U32>
  for +a: U32
  for +n: U32
  {M.admits(strict, c, ks, a, n) == Bool.and(Nat.is_le(1n+c, spec_last(spec_budget(strict, ks, a, n))), Nat.is_le(spec_first(spec_budget(strict, ks, a, n)), U32.to_nat(a))) : Bool}

# A rung keeps only lines the scan acquired (#2160).
law rung_keeps_acquired_lines_only:
  for +ls: +List<M.Line>
  for +b: Nat
  {spec_acquired(ls, M.select(ls, b)) == True{} : Bool}

# A rung whose budget covers the core keeps all of it, when the ranking puts the core first (#1069).
law rung_keeps_the_core:
  for +ls: +List<M.Line>
  for +b: Nat
  for h1: {spec_core_ranks_first(ls) == True{} : Bool}
  for h2: {spec_covers_core(ls, b) == True{} : Bool}
  {spec_core_kept(ls, M.select(ls, b)) == True{} : Bool}

# A sparser rung's lines are a subset of a denser rung's (nested masks).
law rungs_nest:
  for +ls: +List<M.Line>
  for +b: Nat
  for +c: Nat
  for h: {Nat.is_le(b, c) == True{} : Bool}
  {spec_nested(M.select(ls, b), M.select(ls, c)) == True{} : Bool}

# On the cohort ladders, timestep t uses rung t in order exactly when the ladder has one rung per timestep.
law rung_index_bijective_iff_one_rung_per_timestep:
  for +k: S
  for +t: S
  {spec_one_rung_each(spec_size(k), spec_size(t)) == U32.is_eq(spec_size(k), spec_size(t)) : Bool}

# A rung keeps exactly its budget of acquired lines, or every acquired line when there are fewer.
law rung_keeps_its_budget:
  for +ls: +List<M.Line>
  for +b: Nat
  {spec_kept_count(M.select(ls, b)) == spec_keeps(ls, b) : Nat}
