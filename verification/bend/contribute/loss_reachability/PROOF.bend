import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def elem_member(+x: U32, xs: +List<U32>) -> {M.elem(x, xs) == Laws.member(x, xs) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %elem_member(x, t) : {Bool.or(U32.is_eq(x, h), M.elem(x, t)) == Bool.or(U32.is_eq(x, h), _) : Bool}
      {==}

# The model keeps an entry when it does not reach; the spec keeps it when it is lost.
def keep_lost(b: Bool, x: Bool, +e: M.Entry, +rest: +List<M.Entry>) -> {M.keep(Bool.or(b, x), e, rest) == Laws.keep_if(Bool.and(Bool.not(b), Bool.not(x)), e, rest) : +List<M.Entry>}:
  match b:
    case True{}:
      {==}
    case False{}:
      match x:
        case True{}:
          {==}
        case False{}:
          {==}

def Laws.model_is_spec(es, inl, folds):
  match es:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.Entry{+i, +c, +r}:
          %Laws.model_is_spec(t, inl, folds) : {M.keep(Bool.or(M.elem(c, inl), Bool.and(folds, r)), M.Entry{i, c, r}, M.unreachable(t, inl, folds)) == Laws.keep_if(Laws.spec_lost(M.Entry{i, c, r}, inl, folds), M.Entry{i, c, r}, _) : +List<M.Entry>}
          %Equal.sym(Bool, M.elem(c, inl), Laws.member(c, inl), elem_member(c, inl)) : {M.keep(Bool.or(_, Bool.and(folds, r)), M.Entry{i, c, r}, M.unreachable(t, inl, folds)) == Laws.keep_if(Laws.spec_lost(M.Entry{i, c, r}, inl, folds), M.Entry{i, c, r}, M.unreachable(t, inl, folds)) : +List<M.Entry>}
          keep_lost(Laws.member(c, inl), Bool.and(folds, r), M.Entry{i, c, r}, M.unreachable(t, inl, folds))

def Laws.facade_drops_all(es):
  match es:
    case Nil{}:
      {==}
    case Con{h, +t}:
      match h:
        case M.Entry{i, c, r}:
          %Laws.facade_drops_all(t) : {M.Entry{i, c, r} <> M.unreachable(t, [], False{}) == M.Entry{i, c, r} <> _ : +List<M.Entry>}
          {==}

# Soundness and partition are proven against the spec; model_is_spec carries
# them to the model.
def sound_step(b: Bool, +e: M.Entry, +inl: +List<U32>, +folds: Bool, rest: +List<M.Entry>, hb: {Laws.spec_lost(e, inl, folds) == b : Bool}, ih: {Laws.reach_count(rest, inl, folds) == 0n : Nat}) -> {Laws.reach_count(Laws.keep_if(b, e, rest), inl, folds) == 0n : Nat}:
  match b:
    case True{}:
      %Equal.sym(Bool, Laws.spec_lost(e, inl, folds), True{}, hb) : {Nat.add(Laws.one_if(Bool.not(_)), Laws.reach_count(rest, inl, folds)) == 0n : Nat}
      ih
    case False{}:
      ih

def spec_sound(+es: +List<M.Entry>, +inl: +List<U32>, +folds: Bool) -> {Laws.reach_count(Laws.spec_dropped(es, inl, folds), inl, folds) == 0n : Nat}:
  match es:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      sound_step(Laws.spec_lost(h, inl, folds), h, inl, folds, Laws.spec_dropped(t, inl, folds), {==}, spec_sound(t, inl, folds))

def Laws.dropped_never_reaches(es, inl, folds):
  %Equal.sym(+List<M.Entry>, M.unreachable(es, inl, folds), Laws.spec_dropped(es, inl, folds), Laws.model_is_spec(es, inl, folds)) : {Laws.reach_count(_, inl, folds) == 0n : Nat}
  spec_sound(es, inl, folds)

def add_succ(x: Nat, +y: Nat) -> {Nat.add(x, 1n+y) == 1n+Nat.add(x, y) : Nat}:
  match x:
    case 0n:
      {==}
    case 1n+p:
      %add_succ(p, y) : {1n+Nat.add(p, 1n+y) == 1n+_ : Nat}
      {==}

def part_step(b: Bool, +e: M.Entry, +inl: +List<U32>, +folds: Bool, +rest: +List<M.Entry>, +t: +List<M.Entry>, hb: {Laws.spec_lost(e, inl, folds) == b : Bool}, ih: {Nat.add(Laws.len(rest), Laws.reach_count(t, inl, folds)) == Laws.len(t) : Nat}) -> {Nat.add(Laws.len(Laws.keep_if(b, e, rest)), Nat.add(Laws.one_if(Bool.not(Laws.spec_lost(e, inl, folds))), Laws.reach_count(t, inl, folds))) == 1n+Laws.len(t) : Nat}:
  match b:
    case True{}:
      %Equal.sym(Bool, Laws.spec_lost(e, inl, folds), True{}, hb) : {1n+Nat.add(Laws.len(rest), Nat.add(Laws.one_if(Bool.not(_)), Laws.reach_count(t, inl, folds))) == 1n+Laws.len(t) : Nat}
      %ih : {1n+Nat.add(Laws.len(rest), Laws.reach_count(t, inl, folds)) == 1n+_ : Nat}
      {==}
    case False{}:
      %Equal.sym(Bool, Laws.spec_lost(e, inl, folds), False{}, hb) : {Nat.add(Laws.len(rest), Nat.add(Laws.one_if(Bool.not(_)), Laws.reach_count(t, inl, folds))) == 1n+Laws.len(t) : Nat}
      %Equal.sym(Nat, Nat.add(Laws.len(rest), 1n+Laws.reach_count(t, inl, folds)), 1n+Nat.add(Laws.len(rest), Laws.reach_count(t, inl, folds)), add_succ(Laws.len(rest), Laws.reach_count(t, inl, folds))) : {_ == 1n+Laws.len(t) : Nat}
      %ih : {1n+Nat.add(Laws.len(rest), Laws.reach_count(t, inl, folds)) == 1n+_ : Nat}
      {==}

def spec_partition(+es: +List<M.Entry>, +inl: +List<U32>, +folds: Bool) -> {Nat.add(Laws.len(Laws.spec_dropped(es, inl, folds)), Laws.reach_count(es, inl, folds)) == Laws.len(es) : Nat}:
  match es:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      part_step(Laws.spec_lost(h, inl, folds), h, inl, folds, Laws.spec_dropped(t, inl, folds), t, {==}, spec_partition(t, inl, folds))

def Laws.partition(es, inl, folds):
  %Equal.sym(+List<M.Entry>, M.unreachable(es, inl, folds), Laws.spec_dropped(es, inl, folds), Laws.model_is_spec(es, inl, folds)) : {Nat.add(Laws.len(_), Laws.reach_count(es, inl, folds)) == Laws.len(es) : Nat}
  spec_partition(es, inl, folds)

def Laws.fold_needs_registration():
  {==}

# Route laws, proven against the model directly (no model_is_spec), so each rejects
# the bug it names on its own.
def elem_is(+x: U32, xs: +List<U32>, b: Bool, h: {Laws.member(x, xs) == b : Bool}) -> {M.elem(x, xs) == b : Bool}:
  %Equal.sym(Bool, M.elem(x, xs), Laws.member(x, xs), elem_member(x, xs)) : {_ == b : Bool}
  h

def or_true(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.inline_route_reaches(i, c, r, inl, folds, hm):
  %Equal.sym(Bool, M.elem(c, inl), True{}, elem_is(c, inl, True{}, hm)) : {M.keep(Bool.or(_, Bool.and(folds, r)), M.Entry{i, c, r}, []) == [] : +List<M.Entry>}
  {==}

def Laws.fold_route_reaches(i, c, inl):
  %Equal.sym(Bool, Bool.or(M.elem(c, inl), True{}), True{}, or_true(M.elem(c, inl))) : {M.keep(_, M.Entry{i, c, True{}}, []) == [] : +List<M.Entry>}
  {==}

# The fold: one step of the model against one step of the spec, with every computed
# value lifted to a parameter so it can be matched.
def hold_spec(h: Bool, d: M.W) -> {M.hold(h, d) == Laws.spec_held(d, h) : M.W}:
  match h:
    case True{}:
      match d:
        case M.Undeclared{}:
          {==}
        case M.ZeroWeight{}:
          {==}
        case M.Weight{+v}:
          {==}
    case False{}:
      match d:
        case M.Undeclared{}:
          {==}
        case M.ZeroWeight{}:
          {==}
        case M.Weight{+v}:
          {==}

def eff_spec(s: M.W, +d: M.W, +h: Bool) -> {M.eff(s, d, h) == Laws.spec_weight(s, d, h) : M.W}:
  match s:
    case M.Undeclared{}:
      hold_spec(h, d)
    case M.ZeroWeight{}:
      {==}
    case M.Weight{+v}:
      {==}

def fold_step(b1: Bool, b2: Bool, w: M.W, a1: Bool, a2: Bool, +i: U32, +ts: +List<M.Term>) -> {M.pick(b1, Laws.run_if(a1, ts), M.pick(b2, M.Refused{}, M.add_term(i, w, Laws.run_if(a2, ts)))) == Laws.run_if(Bool.or(Bool.and(b1, a1), Bool.and(Bool.not(b1), Bool.and(Bool.not(b2), Bool.and(Laws.has_weight(w), a2)))), Laws.term_if(i, Laws.unless_inline(b1, w), ts)) : M.Plan}:
  match b1:
    case True{}:
      match a1:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match b2:
        case True{}:
          {==}
        case False{}:
          match w:
            case M.Undeclared{}:
              {==}
            case M.ZeroWeight{}:
              {==}
            case M.Weight{+v}:
              match a2:
                case True{}:
                  {==}
                case False{}:
                  {==}

def Laws.fold_is_spec(es, inl, seen):
  match es:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      match h:
        case M.FEntry{+i, +c, +s, +d, +h}:
          %Equal.sym(M.Plan, M.fold(t, inl, seen), Laws.spec_fold(t, inl, seen), Laws.fold_is_spec(t, inl, seen)) : {M.pick(M.elem(c, inl), _, M.pick(M.elem(c, seen), M.Refused{}, M.add_term(i, M.eff(s, d, h), M.fold(t, inl, c <> seen)))) == Laws.spec_fold(M.FEntry{i, c, s, d, h} <> t, inl, seen) : M.Plan}
          %Equal.sym(M.Plan, M.fold(t, inl, c <> seen), Laws.spec_fold(t, inl, c <> seen), Laws.fold_is_spec(t, inl, c <> seen)) : {M.pick(M.elem(c, inl), Laws.spec_fold(t, inl, seen), M.pick(M.elem(c, seen), M.Refused{}, M.add_term(i, M.eff(s, d, h), _))) == Laws.spec_fold(M.FEntry{i, c, s, d, h} <> t, inl, seen) : M.Plan}
          %Equal.sym(Bool, M.elem(c, inl), Laws.member(c, inl), elem_member(c, inl)) : {M.pick(_, Laws.spec_fold(t, inl, seen), M.pick(M.elem(c, seen), M.Refused{}, M.add_term(i, M.eff(s, d, h), Laws.spec_fold(t, inl, c <> seen)))) == Laws.spec_fold(M.FEntry{i, c, s, d, h} <> t, inl, seen) : M.Plan}
          %Equal.sym(Bool, M.elem(c, seen), Laws.member(c, seen), elem_member(c, seen)) : {M.pick(Laws.member(c, inl), Laws.spec_fold(t, inl, seen), M.pick(_, M.Refused{}, M.add_term(i, M.eff(s, d, h), Laws.spec_fold(t, inl, c <> seen)))) == Laws.spec_fold(M.FEntry{i, c, s, d, h} <> t, inl, seen) : M.Plan}
          %Equal.sym(M.W, M.eff(s, d, h), Laws.spec_weight(s, d, h), eff_spec(s, d, h)) : {M.pick(Laws.member(c, inl), Laws.spec_fold(t, inl, seen), M.pick(Laws.member(c, seen), M.Refused{}, M.add_term(i, _, Laws.spec_fold(t, inl, c <> seen)))) == Laws.spec_fold(M.FEntry{i, c, s, d, h} <> t, inl, seen) : M.Plan}
          fold_step(Laws.member(c, inl), Laws.member(c, seen), Laws.spec_weight(s, d, h), Laws.admissible(t, inl, seen), Laws.admissible(t, inl, c <> seen), i, Laws.contributions(t, inl))

def Laws.declared_weight_is_applied(i, c, v, inl, hm):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.Weight{v}, M.Folds{[]}))) == M.Folds{[M.Term{i, v}]} : M.Plan}
  {==}

def Laws.warmup_holds_declared(i, c, v, inl, hm):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.ZeroWeight{}, M.Folds{[]}))) == M.Folds{[]} : M.Plan}
  {==}

def Laws.schedule_supersedes_declared(i, c, u, d, h, inl, hm):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.Weight{u}, M.Folds{[]}))) == M.Folds{[M.Term{i, u}]} : M.Plan}
  {==}

def Laws.zero_weight_is_skipped(i, c, s, d, h, inl, hm, hz):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.eff(s, d, h), M.Folds{[]}))) == M.Folds{[]} : M.Plan}
  %Equal.sym(M.W, M.eff(s, d, h), Laws.spec_weight(s, d, h), eff_spec(s, d, h)) : {M.pick(False{}, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, _, M.Folds{[]}))) == M.Folds{[]} : M.Plan}
  %Equal.sym(M.W, Laws.spec_weight(s, d, h), M.ZeroWeight{}, hz) : {M.pick(False{}, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, _, M.Folds{[]}))) == M.Folds{[]} : M.Plan}
  {==}

def Laws.undeclared_is_never_added(i, c, h, inl, hm):
  match h:
    case True{}:
      %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.Undeclared{}, M.Folds{[]}))) == M.Refused{} : M.Plan}
      {==}
    case False{}:
      %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.Folds{[]}, M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.Undeclared{}, M.Folds{[]}))) == M.Refused{} : M.Plan}
      {==}

def bool_cmp_refl(b: Bool) -> {Bool.cmp(b, b) == EQ{} : Cmp}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def word_cmp_refl(n: Nat, +w: Word(n)) -> {Word.cmp(n, w, w) == EQ{} : Cmp}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      match w:
        case WCon{+b, +t}:
          %Equal.sym(Cmp, Word.cmp(p, t, t), EQ{}, word_cmp_refl(p, t)) : {Word.cmp.fin(b, b, _) == EQ{} : Cmp}
          bool_cmp_refl(b)

def u32_eq_refl(+x: U32) -> {U32.is_eq(x, x) == True{} : Bool}:
  match x:
    case U32{+w}:
      %Equal.sym(Cmp, Word.cmp(32n, w, w), EQ{}, word_cmp_refl(32n, w)) : {Cmp.is_eq(_) == True{} : Bool}
      {==}

def add_refused(+i: U32, w: M.W) -> {M.add_term(i, w, M.Refused{}) == M.Refused{} : M.Plan}:
  match w:
    case M.Undeclared{}:
      {==}
    case M.ZeroWeight{}:
      {==}
    case M.Weight{+v}:
      {==}

def Laws.alias_twins_are_never_counted_twice(i, j, c, s, d, h, s2, d2, h2, inl, hm):
  %Equal.sym(Bool, M.elem(c, inl), False{}, elem_is(c, inl, False{}, hm)) : {M.pick(_, M.fold([M.FEntry{j, c, s2, d2, h2}], inl, []), M.pick(M.elem(c, []), M.Refused{}, M.add_term(i, M.eff(s, d, h), M.pick(_, M.fold([], inl, []), M.pick(M.elem(c, [c]), M.Refused{}, M.add_term(j, M.eff(s2, d2, h2), M.fold([], inl, [c, c]))))))) == M.Refused{} : M.Plan}
  %Equal.sym(Bool, U32.is_eq(c, c), True{}, u32_eq_refl(c)) : {M.add_term(i, M.eff(s, d, h), M.pick(Bool.or(_, False{}), M.Refused{}, M.add_term(j, M.eff(s2, d2, h2), M.Folds{[]}))) == M.Refused{} : M.Plan}
  add_refused(i, M.eff(s, d, h))

def Laws.inline_module_adds_nothing(i, c, s, d, h, t, inl, seen, hm):
  %Equal.sym(Bool, M.elem(c, inl), True{}, elem_is(c, inl, True{}, hm)) : {M.pick(_, M.fold(t, inl, seen), M.pick(M.elem(c, seen), M.Refused{}, M.add_term(i, M.eff(s, d, h), M.fold(t, inl, c <> seen)))) == M.fold(t, inl, seen) : M.Plan}
  {==}
