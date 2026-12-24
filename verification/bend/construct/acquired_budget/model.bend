import Base

# The acquired-line budget of a k-space cold-diffusion ladder, as decisions.
# acquired_line_budget.acquired_budget: each rung's budget over a sample's `a` acquired
# lines of `n`, b_t = round_half_even(kept_t * a / n), lifted top-down to
# max(r_t, b_{t+1} + 1) across a drop in `kept` on a strict (step) ladder.
# core_budget_defect: the ladder is admitted when the top rung keeps the core and the
# densest rung fits the acquired lines. budget_lines: a rung keeps the first b_t acquired
# lines of the fixed ranking. KSpaceUndersamplingProcess.acquired_support: the support a
# family's budget counts over. The step schedule's rung index, the training timestep
# floor (min_meaningful_timestep), the curriculum cap (_curriculum_timestep_cap) and the
# exclusive upper bound sample_timesteps draws below. Python supplies the ladder's
# full-support `kept` counts, its strictness and core size from the built process, the
# ranked (acquired, core) flags of each line, and each family's support kind.

def nat_if(b: Bool) -> Nat:
  match b:
    case True{}:
      1n
    case False{}:
      0n

def max(a: Nat, b: Nat) -> Nat:
  match a b:
    case 0n _:
      b
    case 1n+p 0n:
      1n+p
    case 1n+p 1n+q:
      1n+max(p, q)

def min(a: Nat, b: Nat) -> Nat:
  match a b:
    case 0n _:
      0n
    case 1n+p 0n:
      0n
    case 1n+p 1n+q:
      1n+min(p, q)

# torch.round: half to even.
def half_up(gt: Bool, eq: Bool, +q: U32) -> U32:
  match gt:
    case True{}:
      (q + 1 : U32)
    case False{}:
      match eq:
        case True{}:
          (q + U32.mod(q, 2) : U32)
        case False{}:
          q

# Quotient q and remainder m of p / n, rounded.
def split(+q: U32, +m: U32, +n: U32) -> Nat:
  U32.to_nat(half_up(U32.is_gt((2 * m : U32), n), U32.is_eq((2 * m : U32), n), q))

def round_of(+p: U32, +n: U32) -> Nat:
  split(U32.div(p, n), U32.mod(p, n), n)

def round(+k: U32, +a: U32, +n: U32) -> Nat:
  round_of((k * a : U32), n)

# A strict ladder lifts a rung one line above the next sparser one wherever `kept` drops.
def lift(+strict: Bool, +r: Nat, +d: Bool, +b: Nat) -> Nat:
  match strict:
    case True{}:
      max(r, Nat.add(nat_if(d), b))
    case False{}:
      r

def onto(+strict: Bool, +r: Nat, +d: Bool, +bs: +List<Nat>) -> +List<Nat>:
  match bs:
    case Nil{}:
      [r]
    case Con{+b, +t}:
      lift(strict, r, d, b) <> (b <> t)

# Whether `kept` drops from this rung to the next sparser one.
def drops(+k: U32, +rest: +List<U32>) -> Bool:
  match rest:
    case Nil{}:
      False{}
    case Con{+k1, _}:
      U32.is_lt(k1, k)

# The budget per rung, densest (t = 0) first.
def budget(+strict: Bool, +ks: +List<U32>, +a: U32, +n: U32) -> +List<Nat>:
  match ks:
    case Nil{}:
      []
    case Con{+k, +rest}:
      onto(strict, round(k, a, n), drops(k, rest), budget(strict, rest, a, n))

def last(+bs: +List<Nat>) -> Nat:
  match bs:
    case Nil{}:
      0n
    case Con{+b, +t}:
      match t:
        case Nil{}:
          b
        case Con{_, _}:
          last(t)

def first(+bs: +List<Nat>) -> Nat:
  match bs:
    case Nil{}:
      0n
    case Con{+b, _}:
      b

# core_budget_defect is None: the top rung keeps a line beyond the core, and the densest fits.
def fits(+n_core: Nat, +a: Nat, +bs: +List<Nat>) -> Bool:
  Bool.and(Nat.is_le(1n+n_core, last(bs)), Nat.is_le(first(bs), a))

def admits(+strict: Bool, +n_core: Nat, +ks: +List<U32>, +a: U32, +n: U32) -> Bool:
  fits(n_core, U32.to_nat(a), budget(strict, ks, a, n))

type Line is Data:
  Line{acq: Bool, core: Bool}

# An acquired line is kept while budget remains, and spends one line of it.
def kept(acq: Bool, b: Nat) -> Bool:
  match acq b:
    case True{} 1n+p:
      True{}
    case _ _:
      False{}

def left(acq: Bool, b: Nat) -> Nat:
  match acq b:
    case True{} 1n+p:
      p
    case False{} _:
      b
    case True{} 0n:
      0n

# budget_lines over the ranked lines: the first `b` acquired ones are kept.
def select(+ls: +List<Line>, +b: Nat) -> +List<Bool>:
  match ls:
    case Nil{}:
      []
    case Con{+l, +rest}:
      match l:
        case Line{acq, _}:
          kept(acq, b) <> select(rest, left(acq, b))

type Family is Data:
  LineFamily{}
  GridFamily{}
  TrajectoryFamily{}

type Support is Data:
  Lines{}
  Bins{}
  NoSupport{}

# acquired_support: lines for a line family, the acquired bins for a 2-D grid family.
def support(f: Family) -> Support:
  match f:
    case LineFamily{}:
      Lines{}
    case GridFamily{}:
      Bins{}
    case TrajectoryFamily{}:
      NoSupport{}

# The step schedule's rung at timestep t of T, over K rungs (ratio t / (T - 1)).
def index_at(single: Bool, +t: U32, +k: U32, +tt: U32) -> U32:
  match single:
    case True{}:
      (k - 1 : U32)
    case False{}:
      U32.min(U32.div((U32.min(t, (tt - 1 : U32)) * k : U32), (tt - 1 : U32)), (k - 1 : U32))

def rung_index(+t: U32, +k: U32, +tt: U32) -> U32:
  index_at(U32.is_le(tt, 1), t, k, tt)

# min_meaningful_timestep: 0 when the identity rung is trained or R(0) > 1, else 1.
def t_low(identity: Bool, undersampled: Bool) -> Nat:
  match identity:
    case True{}:
      0n
    case False{}:
      match undersampled:
        case True{}:
          0n
        case False{}:
          1n

# _curriculum_timestep_cap at the ramp's raw bound `raw`, never above T.
def cap(+tl: Nat, +tt: Nat, +raw: Nat) -> Nat:
  min(tt, max(2n+tl, max(2n, min(tt, raw))))

# sample_timesteps draws from [tl, high(tl, c, tt)), where c is the cap, or T without one.
def high(+tl: Nat, +c: Nat, +tt: Nat) -> Nat:
  min(tt, max(2n+tl, c))

# sample_timesteps refuses a range with no timestep at or above the floor.
def admitted(+tl: Nat, +h: Nat) -> Bool:
  Bool.not(Nat.is_le(h, tl))
