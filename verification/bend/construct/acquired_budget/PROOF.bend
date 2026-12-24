import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Order lemmas over Nat.is_le.

def unit_if_false(b: Bool) -> Type:
  match b:
    case True{}:
      Empty
    case False{}:
      Unit

def false_is_not_true(e: {False{} == True{} : Bool}) -> Empty:
  %e : unit_if_false(_)
  Unit{}

def le_zero(+c: Nat) -> {Nat.is_le(0n, c) == True{} : Bool}:
  match c:
    case 0n:
      {==}
    case 1n+p:
      {==}

def le_refl(+x: Nat) -> {Nat.is_le(x, x) == True{} : Bool}:
  match x:
    case 0n:
      {==}
    case 1n+p:
      le_refl(p)

def le_succ(+x: Nat) -> {Nat.is_le(x, 1n+x) == True{} : Bool}:
  match x:
    case 0n:
      {==}
    case 1n+p:
      le_succ(p)

def le_trans(+a: Nat, +b: Nat, +c: Nat, h1: {Nat.is_le(a, b) == True{} : Bool}, h2: {Nat.is_le(b, c) == True{} : Bool}) -> {Nat.is_le(a, c) == True{} : Bool}:
  match a b c:
    case 0n _ _:
      le_zero(c)
    case 1n+p 0n _:
      Empty.absurd({Nat.is_le(1n+p, c) == True{} : Bool}, false_is_not_true(h1))
    case 1n+p 1n+q 0n:
      Empty.absurd({Nat.is_le(1n+p, 0n) == True{} : Bool}, false_is_not_true(h2))
    case 1n+p 1n+q 1n+r:
      le_trans(p, q, r, h1, h2)

def le_max_l(+a: Nat, +b: Nat) -> {Nat.is_le(a, M.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n _:
      le_zero(b)
    case 1n+p 0n:
      le_refl(1n+p)
    case 1n+p 1n+q:
      le_max_l(p, q)

def le_max_r(+a: Nat, +b: Nat) -> {Nat.is_le(b, M.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n _:
      le_refl(b)
    case 1n+p 0n:
      {==}
    case 1n+p 1n+q:
      le_max_r(p, q)

def max_le(+a: Nat, +b: Nat, +c: Nat, ha: {Nat.is_le(a, c) == True{} : Bool}, hb: {Nat.is_le(b, c) == True{} : Bool}) -> {Nat.is_le(M.max(a, b), c) == True{} : Bool}:
  match a b c:
    case 0n _ _:
      hb
    case 1n+p 0n _:
      ha
    case 1n+p 1n+q 0n:
      Empty.absurd({Nat.is_le(M.max(1n+p, 1n+q), 0n) == True{} : Bool}, false_is_not_true(ha))
    case 1n+p 1n+q 1n+r:
      max_le(p, q, r, ha, hb)

def min_le_l(+a: Nat, +b: Nat) -> {Nat.is_le(M.min(a, b), a) == True{} : Bool}:
  match a b:
    case 0n _:
      {==}
    case 1n+p 0n:
      {==}
    case 1n+p 1n+q:
      min_le_l(p, q)

def min_mono_r(+a: Nat, +b: Nat, +c: Nat, h: {Nat.is_le(b, c) == True{} : Bool}) -> {Nat.is_le(M.min(a, b), M.min(a, c)) == True{} : Bool}:
  match a b c:
    case 0n _ _:
      {==}
    case 1n+p 0n _:
      le_zero(M.min(1n+p, c))
    case 1n+p 1n+q 0n:
      Empty.absurd({Nat.is_le(M.min(1n+p, 1n+q), M.min(1n+p, 0n)) == True{} : Bool}, false_is_not_true(h))
    case 1n+p 1n+q 1n+r:
      min_mono_r(p, q, r, h)

def max_mono_r(+a: Nat, +b: Nat, +c: Nat, h: {Nat.is_le(b, c) == True{} : Bool}) -> {Nat.is_le(M.max(a, b), M.max(a, c)) == True{} : Bool}:
  match a b c:
    case 0n _ _:
      h
    case 1n+p 0n _:
      le_max_l(1n+p, c)
    case 1n+p 1n+q 0n:
      Empty.absurd({Nat.is_le(M.max(1n+p, 1n+q), M.max(1n+p, 0n)) == True{} : Bool}, false_is_not_true(h))
    case 1n+p 1n+q 1n+r:
      max_mono_r(p, q, r, h)

def both_true(+x: Bool, +y: Bool, ex: {x == True{} : Bool}, ey: {y == True{} : Bool}) -> {[x, y] == [True{}, True{}] : List<Bool>}:
  %Equal.sym(Bool, x, True{}, ex) : {[_, y] == [True{}, True{}] : List<Bool>}
  %Equal.sym(Bool, y, True{}, ey) : {[True{}, _] == [True{}, True{}] : List<Bool>}
  {==}

def and_true(+x: Bool, +y: Bool, ex: {x == True{} : Bool}, ey: {y == True{} : Bool}) -> {Bool.and(x, y) == True{} : Bool}:
  %Equal.sym(Bool, x, True{}, ex) : {Bool.and(_, y) == True{} : Bool}
  ey

# The schedule.

def Laws.floor_is_zero_iff_identity_or_undersampled(u):
  match u:
    case True{}:
      {==}
    case False{}:
      {==}

# min(T, m) is at most the floor iff T is, when m clears the floor.
def min_le_floor(+tt: Nat, +m: Nat, +tl: Nat, h: {Nat.is_le(1n+tl, m) == True{} : Bool}) -> {Nat.is_le(M.min(tt, m), tl) == Nat.is_le(tt, tl) : Bool}:
  match tt m tl:
    case 0n _ _:
      {==}
    case 1n+a 0n _:
      Empty.absurd({Nat.is_le(M.min(1n+a, 0n), tl) == Nat.is_le(1n+a, tl) : Bool}, false_is_not_true(h))
    case 1n+a 1n+b 0n:
      {==}
    case 1n+a 1n+b 1n+c:
      min_le_floor(a, b, c, h)

def not_le_is_lt(+tt: Nat, +tl: Nat) -> {Bool.not(Nat.is_le(tt, tl)) == Nat.is_le(1n+tl, tt) : Bool}:
  match tt tl:
    case 0n 0n:
      {==}
    case 0n 1n+c:
      {==}
    case 1n+a 0n:
      Equal.sym(Bool, Nat.is_le(0n, a), True{}, le_zero(a))
    case 1n+a 1n+c:
      not_le_is_lt(a, c)

def Laws.range_refused_iff_empty(tl, c, tt):
  %Equal.sym(Bool, Nat.is_le(M.min(tt, M.max(2n+tl, c)), tl), Nat.is_le(tt, tl), min_le_floor(tt, M.max(2n+tl, c), tl, le_trans(1n+tl, 2n+tl, M.max(2n+tl, c), le_succ(1n+tl), le_max_l(2n+tl, c)))) : {Bool.not(_) == Nat.is_le(1n+tl, tt) : Bool}
  not_le_is_lt(tt, tl)

def min_spec(+a: Nat, +b: Nat) -> {M.min(a, b) == Laws.spec_min(a, b) : Nat}:
  match a b:
    case 0n _:
      {==}
    case 1n+p 0n:
      {==}
    case 1n+p 1n+q:
      %min_spec(p, q) : {1n+M.min(p, q) == 1n+_ : Nat}
      {==}

def Laws.cap_within_floor_and_horizon(tl, tt, raw):
  %min_spec(tt, 2n+tl) : {[Nat.is_le(_, M.cap(tl, tt, raw)), Nat.is_le(M.cap(tl, tt, raw), tt)] == [True{}, True{}] : List<Bool>}
  both_true(Nat.is_le(M.min(tt, 2n+tl), M.cap(tl, tt, raw)), Nat.is_le(M.cap(tl, tt, raw), tt), min_mono_r(tt, 2n+tl, M.max(2n+tl, M.max(2n, M.min(tt, raw))), le_max_l(2n+tl, M.max(2n, M.min(tt, raw)))), min_le_l(tt, M.max(2n+tl, M.max(2n, M.min(tt, raw)))))

def Laws.draws_stay_below_the_horizon(tl, tt, raw):
  both_true(Nat.is_le(M.high(tl, tt, tt), tt), Nat.is_le(M.high(tl, M.cap(tl, tt, raw), tt), tt), min_le_l(tt, M.max(2n+tl, tt)), min_le_l(tt, M.max(2n+tl, M.cap(tl, tt, raw))))

def Laws.cap_is_monotone(tl, tt, r1, r2, h):
  min_mono_r(tt, M.max(2n+tl, M.max(2n, M.min(tt, r1))), M.max(2n+tl, M.max(2n, M.min(tt, r2))), max_mono_r(2n+tl, M.max(2n, M.min(tt, r1)), M.max(2n, M.min(tt, r2)), max_mono_r(2n, M.min(tt, r1), M.min(tt, r2), min_mono_r(tt, r1, r2, h))))

def Laws.budget_counts_over_the_acquired_support():
  {==}

# The budget.

def max_spec(+a: Nat, +b: Nat) -> {M.max(a, b) == Laws.spec_max(a, b) : Nat}:
  match a b:
    case 0n _:
      {==}
    case 1n+p 0n:
      {==}
    case 1n+p 1n+q:
      %max_spec(p, q) : {1n+M.max(p, q) == 1n+_ : Nat}
      {==}

def lift_spec(+s: Bool, +r: Nat, +d: Bool, +b: Nat) -> {M.lift(s, r, d, b) == Laws.spec_lift(s, r, d, b) : Nat}:
  match s:
    case True{}:
      match d:
        case True{}:
          max_spec(r, 1n+b)
        case False{}:
          max_spec(r, b)
    case False{}:
      {==}

def onto_spec(+s: Bool, +r: Nat, +d: Bool, +bs: +List<Nat>) -> {M.onto(s, r, d, bs) == Laws.spec_onto(s, r, d, bs) : +List<Nat>}:
  match bs:
    case Nil{}:
      {==}
    case Con{+b, +t}:
      %lift_spec(s, r, d, b) : {M.lift(s, r, d, b) <> (b <> t) == _ <> (b <> t) : +List<Nat>}
      {==}

def half_spec(gt: Bool, eq: Bool, +q: U32) -> {M.half_up(gt, eq, q) == Laws.spec_half_even(gt, eq, q) : U32}:
  match gt:
    case True{}:
      {==}
    case False{}:
      match eq:
        case True{}:
          {==}
        case False{}:
          {==}

def split_spec(+q: U32, +m: U32, +n: U32) -> {M.split(q, m, n) == Laws.spec_split(q, m, n) : Nat}:
  Equal.cong(U32, Nat, U32.to_nat, M.half_up(U32.is_gt((2 * m : U32), n), U32.is_eq((2 * m : U32), n), q), Laws.spec_half_even(U32.is_gt((2 * m : U32), n), U32.is_eq((2 * m : U32), n), q), half_spec(U32.is_gt((2 * m : U32), n), U32.is_eq((2 * m : U32), n), q))

def round_spec(+k: U32, +a: U32, +n: U32) -> {M.round(k, a, n) == Laws.spec_round(k, a, n) : Nat}:
  split_spec(U32.div((k * a : U32), n), U32.mod((k * a : U32), n), n)

def drops_spec(+k: U32, +rest: +List<U32>) -> {M.drops(k, rest) == Laws.spec_drops(k, rest) : Bool}:
  match rest:
    case Nil{}:
      {==}
    case Con{+k1, +t}:
      {==}

def budget_spec(+s: Bool, +ks: +List<U32>, +a: U32, +n: U32) -> {M.budget(s, ks, a, n) == Laws.spec_budget(s, ks, a, n) : +List<Nat>}:
  match ks:
    case Nil{}:
      {==}
    case Con{+k, +rest}:
      %budget_spec(s, rest, a, n) : {M.onto(s, M.round(k, a, n), M.drops(k, rest), M.budget(s, rest, a, n)) == Laws.spec_onto(s, Laws.spec_round(k, a, n), Laws.spec_drops(k, rest), _) : +List<Nat>}
      %round_spec(k, a, n) : {M.onto(s, M.round(k, a, n), M.drops(k, rest), M.budget(s, rest, a, n)) == Laws.spec_onto(s, _, Laws.spec_drops(k, rest), M.budget(s, rest, a, n)) : +List<Nat>}
      %drops_spec(k, rest) : {M.onto(s, M.round(k, a, n), M.drops(k, rest), M.budget(s, rest, a, n)) == Laws.spec_onto(s, M.round(k, a, n), _, M.budget(s, rest, a, n)) : +List<Nat>}
      onto_spec(s, M.round(k, a, n), M.drops(k, rest), M.budget(s, rest, a, n))

def Laws.model_is_spec(strict, ks, a, n):
  budget_spec(strict, ks, a, n)

# A lifted rung keeps at least the next sparser rung's budget.
def lift_ge(+r: Nat, d: Bool, +b: Nat) -> {Nat.is_le(b, M.max(r, Nat.add(M.nat_if(d), b))) == True{} : Bool}:
  match d:
    case True{}:
      le_trans(b, 1n+b, M.max(r, 1n+b), le_succ(b), le_max_r(r, 1n+b))
    case False{}:
      le_max_r(r, b)

def ni_onto(+r: Nat, +d: Bool, +bs: +List<Nat>, ih: {Laws.spec_non_increasing(bs) == True{} : Bool}) -> {Laws.spec_non_increasing(M.onto(True{}, r, d, bs)) == True{} : Bool}:
  match bs:
    case Nil{}:
      and_true(Nat.is_le(0n, r), True{}, le_zero(r), {==})
    case Con{+b, +t}:
      and_true(Nat.is_le(b, M.max(r, Nat.add(M.nat_if(d), b))), Laws.spec_non_increasing(b <> t), lift_ge(r, d, b), ih)

def Laws.budget_non_increasing(ks, a, n):
  match ks:
    case Nil{}:
      {==}
    case Con{+k, +rest}:
      ni_onto(M.round(k, a, n), M.drops(k, rest), M.budget(True{}, rest, a, n), Laws.budget_non_increasing(rest, a, n))

def some_u(+ks: +List<U32>) -> Bool:
  match ks:
    case Nil{}:
      False{}
    case Con{_, _}:
      True{}

def some_n(+bs: +List<Nat>) -> Bool:
  match bs:
    case Nil{}:
      False{}
    case Con{_, _}:
      True{}

def onto_some(+s: Bool, +r: Nat, +d: Bool, +bs: +List<Nat>) -> {some_n(M.onto(s, r, d, bs)) == True{} : Bool}:
  match bs:
    case Nil{}:
      {==}
    case Con{+b, +t}:
      {==}

def budget_some(+s: Bool, +ks: +List<U32>, +a: U32, +n: U32) -> {some_u(ks) == some_n(M.budget(s, ks, a, n)) : Bool}:
  match ks:
    case Nil{}:
      Equal.sym(Bool, some_n([]), some_u([]), {==})
    case Con{+k, +rest}:
      Equal.sym(Bool, some_n(M.budget(s, k <> rest, a, n)), True{}, onto_some(s, M.round(k, a, n), M.drops(k, rest), M.budget(s, rest, a, n)))

def strict_pair(d: Bool, +r: Nat, +b: Nat) -> {Laws.spec_imp(d, Nat.is_le(1n+b, M.max(r, Nat.add(M.nat_if(d), b)))) == True{} : Bool}:
  match d:
    case True{}:
      le_max_r(r, 1n+b)
    case False{}:
      {==}

def strict_con(+k: U32, +rest: +List<U32>, +r: Nat, +b: Nat, +t: +List<Nat>, ih: {Laws.spec_strict(rest, b <> t) == True{} : Bool}) -> {Laws.spec_strict(k <> rest, M.onto(True{}, r, M.drops(k, rest), b <> t)) == True{} : Bool}:
  %drops_spec(k, rest) : {Bool.and(Laws.spec_imp(_, Nat.is_le(1n+b, M.max(r, Nat.add(M.nat_if(M.drops(k, rest)), b)))), Laws.spec_strict(rest, b <> t)) == True{} : Bool}
  and_true(Laws.spec_imp(M.drops(k, rest), Nat.is_le(1n+b, M.max(r, Nat.add(M.nat_if(M.drops(k, rest)), b)))), Laws.spec_strict(rest, b <> t), strict_pair(M.drops(k, rest), r, b), ih)

def strict_onto(+k: U32, +rest: +List<U32>, +r: Nat, +bs: +List<Nat>, ih: {Laws.spec_strict(rest, bs) == True{} : Bool}, hl: {some_u(rest) == some_n(bs) : Bool}) -> {Laws.spec_strict(k <> rest, M.onto(True{}, r, M.drops(k, rest), bs)) == True{} : Bool}:
  match rest:
    case Nil{}:
      match bs:
        case Nil{}:
          {==}
        case Con{+b, +t}:
          strict_con(k, [], r, b, t, ih)
    case Con{+k1, +t1}:
      match bs:
        case Nil{}:
          Empty.absurd({Laws.spec_strict(k <> (k1 <> t1), M.onto(True{}, r, M.drops(k, k1 <> t1), [])) == True{} : Bool}, false_is_not_true(Equal.sym(Bool, True{}, False{}, hl)))
        case Con{+b, +t}:
          strict_con(k, k1 <> t1, r, b, t, ih)

def Laws.distinct_rungs_strictly_decrease(ks, a, n):
  match ks:
    case Nil{}:
      {==}
    case Con{+k, +rest}:
      strict_onto(k, rest, M.round(k, a, n), M.budget(True{}, rest, a, n), Laws.distinct_rungs_strictly_decrease(rest, a, n), budget_some(True{}, rest, a, n))

def first_spec(+bs: +List<Nat>) -> {M.first(bs) == Laws.spec_first(bs) : Nat}:
  match bs:
    case Nil{}:
      {==}
    case Con{+b, +t}:
      {==}

def last_spec(+bs: +List<Nat>) -> {M.last(bs) == Laws.spec_last(bs) : Nat}:
  match bs:
    case Nil{}:
      {==}
    case Con{+b, +t}:
      match t:
        case Nil{}:
          {==}
        case Con{+x, +y}:
          last_spec(x <> y)

def Laws.admitted_ladder_holds_core_and_fits(strict, c, ks, a, n):
  %budget_spec(strict, ks, a, n) : {M.admits(strict, c, ks, a, n) == Bool.and(Nat.is_le(1n+c, Laws.spec_last(_)), Nat.is_le(Laws.spec_first(_), U32.to_nat(a))) : Bool}
  %last_spec(M.budget(strict, ks, a, n)) : {M.admits(strict, c, ks, a, n) == Bool.and(Nat.is_le(1n+c, _), Nat.is_le(Laws.spec_first(M.budget(strict, ks, a, n)), U32.to_nat(a))) : Bool}
  %first_spec(M.budget(strict, ks, a, n)) : {M.admits(strict, c, ks, a, n) == Bool.and(Nat.is_le(1n+c, M.last(M.budget(strict, ks, a, n))), Nat.is_le(_, U32.to_nat(a))) : Bool}
  {==}

# The ranked selection.

def kept_imp(acq: Bool, +b: Nat) -> {Laws.spec_imp(M.kept(acq, b), acq) == True{} : Bool}:
  match acq b:
    case True{} 1n+p:
      {==}
    case True{} 0n:
      {==}
    case False{} _:
      {==}

def Laws.rung_keeps_acquired_lines_only(ls, b):
  match ls:
    case Nil{}:
      {==}
    case Con{M.Line{acq, core}, +rest}:
      and_true(Laws.spec_imp(M.kept(acq, b), acq), Laws.spec_acquired(rest, M.select(rest, M.left(acq, b))), kept_imp(acq, b), Laws.rung_keeps_acquired_lines_only(rest, M.left(acq, b)))

def no_core_kept(+ls: +List<M.Line>, +ks: +List<Bool>, h: {Laws.spec_no_core(ls) == True{} : Bool}) -> {Laws.spec_core_kept(ls, ks) == True{} : Bool}:
  match ls:
    case Nil{}:
      {==}
    case Con{M.Line{acq, core}, +t}:
      match core:
        case True{}:
          Empty.absurd({Laws.spec_core_kept(M.Line{acq, True{}} <> t, ks) == True{} : Bool}, false_is_not_true(h))
        case False{}:
          match ks:
            case Nil{}:
              {==}
            case Con{+k, +kt}:
              no_core_kept(t, kt, h)

def Laws.rung_keeps_the_core(ls, b, h1, h2):
  match ls:
    case Nil{}:
      {==}
    case Con{M.Line{acq, core}, +rest}:
      match acq:
        case True{}:
          match core:
            case True{}:
              match b:
                case 0n:
                  Empty.absurd({Laws.spec_core_kept(M.Line{True{}, True{}} <> rest, M.select(M.Line{True{}, True{}} <> rest, 0n)) == True{} : Bool}, false_is_not_true(h2))
                case 1n+p:
                  Laws.rung_keeps_the_core(rest, p, h1, h2)
            case False{}:
              no_core_kept(rest, M.select(rest, M.left(True{}, b)), h1)
        case False{}:
          match core:
            case True{}:
              Empty.absurd({Laws.spec_core_kept(M.Line{False{}, True{}} <> rest, M.select(M.Line{False{}, True{}} <> rest, b)) == True{} : Bool}, false_is_not_true(h1))
            case False{}:
              Laws.rung_keeps_the_core(rest, b, h1, h2)

def Laws.rungs_nest(ls, b, c, h):
  match ls:
    case Nil{}:
      {==}
    case Con{M.Line{acq, core}, +rest}:
      match acq:
        case False{}:
          Laws.rungs_nest(rest, b, c, h)
        case True{}:
          match b c:
            case 0n _:
              Laws.rungs_nest(rest, 0n, M.left(True{}, c), le_zero(M.left(True{}, c)))
            case 1n+p 0n:
              Empty.absurd({Laws.spec_nested(M.select(M.Line{True{}, core} <> rest, 1n+p), M.select(M.Line{True{}, core} <> rest, 0n)) == True{} : Bool}, false_is_not_true(h))
            case 1n+p 1n+q:
              Laws.rungs_nest(rest, p, q, h)

# The step schedule's rung index, decided on each cohort ladder pair by computation.
def Laws.rung_index_bijective_iff_one_rung_per_timestep(k, t):
  match k:
    case Laws.S24{}:
      match t:
        case Laws.S24{}:
          {==}
        case Laws.S28{}:
          {==}
        case Laws.S29{}:
          {==}
        case Laws.S31{}:
          {==}
        case Laws.S35{}:
          {==}
    case Laws.S28{}:
      match t:
        case Laws.S24{}:
          {==}
        case Laws.S28{}:
          {==}
        case Laws.S29{}:
          {==}
        case Laws.S31{}:
          {==}
        case Laws.S35{}:
          {==}
    case Laws.S29{}:
      match t:
        case Laws.S24{}:
          {==}
        case Laws.S28{}:
          {==}
        case Laws.S29{}:
          {==}
        case Laws.S31{}:
          {==}
        case Laws.S35{}:
          {==}
    case Laws.S31{}:
      match t:
        case Laws.S24{}:
          {==}
        case Laws.S28{}:
          {==}
        case Laws.S29{}:
          {==}
        case Laws.S31{}:
          {==}
        case Laws.S35{}:
          {==}
    case Laws.S35{}:
      match t:
        case Laws.S24{}:
          {==}
        case Laws.S28{}:
          {==}
        case Laws.S29{}:
          {==}
        case Laws.S31{}:
          {==}
        case Laws.S35{}:
          {==}

def Laws.rung_keeps_its_budget(ls, b):
  match ls:
    case Nil{}:
      match b:
        case 0n:
          {==}
        case 1n+p:
          {==}
    case Con{M.Line{acq, core}, +rest}:
      match acq:
        case False{}:
          Laws.rung_keeps_its_budget(rest, b)
        case True{}:
          match b:
            case 0n:
              Laws.rung_keeps_its_budget(rest, 0n)
            case 1n+p:
              %Laws.rung_keeps_its_budget(rest, p) : {1n+Laws.spec_kept_count(M.select(rest, p)) == 1n+_ : Nat}
              {==}
