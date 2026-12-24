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

def found_hit(b: Bool, +c: U32) -> {M.found(b, c) == Laws.hit(b, c) : +Maybe<U32>}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def admit_hit(+c: U32, +reg: +List<U32>) -> {M.admit(c, reg) == Laws.hit(Laws.member(c, reg), c) : +Maybe<U32>}:
  %elem_member(c, reg) : {M.found(M.elem(c, reg), c) == Laws.hit(_, c) : +Maybe<U32>}
  found_hit(M.elem(c, reg), c)

# One alias hop, by case on whether the head key matches.
def hop_step(b: Bool, +n: U32, +k: U32, +g: U32, +reg: +List<U32>, +t: +List<M.Alias>, hb: {U32.is_eq(n, k) == b : Bool}, ih: {Laws.via(Laws.lookup(n, t), n, reg) == Laws.hit(Laws.member(M.canon(n, t), reg), M.canon(n, t)) : +Maybe<U32>}) -> {Laws.via(Laws.first(U32.is_eq(n, k), g, Laws.lookup(n, t)), n, reg) == Laws.hit(Laws.member(M.pick(U32.is_eq(n, k), g, M.canon(n, t)), reg), M.pick(U32.is_eq(n, k), g, M.canon(n, t))) : +Maybe<U32>}:
  match b:
    case True{}:
      %Equal.sym(Bool, U32.is_eq(n, k), True{}, hb) : {Laws.via(Laws.first(_, g, Laws.lookup(n, t)), n, reg) == Laws.hit(Laws.member(M.pick(_, g, M.canon(n, t)), reg), M.pick(_, g, M.canon(n, t))) : +Maybe<U32>}
      {==}
    case False{}:
      %Equal.sym(Bool, U32.is_eq(n, k), False{}, hb) : {Laws.via(Laws.first(_, g, Laws.lookup(n, t)), n, reg) == Laws.hit(Laws.member(M.pick(_, g, M.canon(n, t)), reg), M.pick(_, g, M.canon(n, t))) : +Maybe<U32>}
      ih

def spec_canon(+n: U32, +reg: +List<U32>, +als: +List<M.Alias>) -> {Laws.via(Laws.lookup(n, als), n, reg) == Laws.hit(Laws.member(M.canon(n, als), reg), M.canon(n, als)) : +Maybe<U32>}:
  match als:
    case Nil{}:
      {==}
    case Con{+a, +t}:
      match a:
        case M.Alias{+k, +g}:
          hop_step(U32.is_eq(n, k), n, k, g, reg, t, {==}, spec_canon(n, reg, t))

def Laws.model_is_spec(n, reg, als):
  %Equal.sym(+Maybe<U32>, M.admit(M.canon(n, als), reg), Laws.hit(Laws.member(M.canon(n, als), reg), M.canon(n, als)), admit_hit(M.canon(n, als), reg)) : {_ == Laws.spec_resolve(n, reg, als) : +Maybe<U32>}
  Equal.sym(+Maybe<U32>, Laws.via(Laws.lookup(n, als), n, reg), Laws.hit(Laws.member(M.canon(n, als), reg), M.canon(n, als)), spec_canon(n, reg, als))

# The case laws, proven against the model directly (no model_is_spec): the alias hop
# in the model equals "the target if the spec's lookup finds one, else the name".
def dflt(m: +Maybe<U32>, +n: U32) -> U32:
  match m:
    case None{}:
      n
    case Some{+t}:
      t

def canon_step(b: Bool, +n: U32, +k: U32, +g: U32, +t: +List<M.Alias>, hb: {U32.is_eq(n, k) == b : Bool}, ih: {M.canon(n, t) == dflt(Laws.lookup(n, t), n) : U32}) -> {M.pick(U32.is_eq(n, k), g, M.canon(n, t)) == dflt(Laws.first(U32.is_eq(n, k), g, Laws.lookup(n, t)), n) : U32}:
  match b:
    case True{}:
      %Equal.sym(Bool, U32.is_eq(n, k), True{}, hb) : {M.pick(_, g, M.canon(n, t)) == dflt(Laws.first(_, g, Laws.lookup(n, t)), n) : U32}
      {==}
    case False{}:
      %Equal.sym(Bool, U32.is_eq(n, k), False{}, hb) : {M.pick(_, g, M.canon(n, t)) == dflt(Laws.first(_, g, Laws.lookup(n, t)), n) : U32}
      ih

def canon_default(+n: U32, +aliases: +List<M.Alias>) -> {M.canon(n, aliases) == dflt(Laws.lookup(n, aliases), n) : U32}:
  match aliases:
    case Nil{}:
      {==}
    case Con{+a, +t}:
      match a:
        case M.Alias{+k, +g}:
          canon_step(U32.is_eq(n, k), n, k, g, t, {==}, canon_default(n, t))

def elem_is(+x: U32, xs: +List<U32>, b: Bool, h: {Laws.member(x, xs) == b : Bool}) -> {M.elem(x, xs) == b : Bool}:
  %Equal.sym(Bool, M.elem(x, xs), Laws.member(x, xs), elem_member(x, xs)) : {_ == b : Bool}
  h

def Laws.no_fallback(n, reg, aliases, hk, hr):
  %Equal.sym(U32, M.canon(n, aliases), dflt(Laws.lookup(n, aliases), n), canon_default(n, aliases)) : {M.found(M.elem(_, reg), _) == None{} : +Maybe<U32>}
  %Equal.sym(+Maybe<U32>, Laws.lookup(n, aliases), None{}, hk) : {M.found(M.elem(dflt(_, n), reg), dflt(_, n)) == None{} : +Maybe<U32>}
  %Equal.sym(Bool, M.elem(n, reg), False{}, elem_is(n, reg, False{}, hr)) : {M.found(_, n) == None{} : +Maybe<U32>}
  {==}

def Laws.canonical_fixed_point(n, reg, aliases, hk, hr):
  %Equal.sym(U32, M.canon(n, aliases), dflt(Laws.lookup(n, aliases), n), canon_default(n, aliases)) : {M.found(M.elem(_, reg), _) == Some{n} : +Maybe<U32>}
  %Equal.sym(+Maybe<U32>, Laws.lookup(n, aliases), None{}, hk) : {M.found(M.elem(dflt(_, n), reg), dflt(_, n)) == Some{n} : +Maybe<U32>}
  %Equal.sym(Bool, M.elem(n, reg), True{}, elem_is(n, reg, True{}, hr)) : {M.found(_, n) == Some{n} : +Maybe<U32>}
  {==}

def Laws.alias_one_hop(n, t, reg, aliases, hk, hr):
  %Equal.sym(U32, M.canon(n, aliases), dflt(Laws.lookup(n, aliases), n), canon_default(n, aliases)) : {M.found(M.elem(_, reg), _) == Some{t} : +Maybe<U32>}
  %Equal.sym(+Maybe<U32>, Laws.lookup(n, aliases), Some{t}, hk) : {M.found(M.elem(dflt(_, n), reg), dflt(_, n)) == Some{t} : +Maybe<U32>}
  %Equal.sym(Bool, M.elem(t, reg), True{}, elem_is(t, reg, True{}, hr)) : {M.found(_, t) == Some{t} : +Maybe<U32>}
  {==}

def Laws.dangling_alias_misses(n, t, reg, aliases, hk, hr):
  %Equal.sym(U32, M.canon(n, aliases), dflt(Laws.lookup(n, aliases), n), canon_default(n, aliases)) : {M.found(M.elem(_, reg), _) == None{} : +Maybe<U32>}
  %Equal.sym(+Maybe<U32>, Laws.lookup(n, aliases), Some{t}, hk) : {M.found(M.elem(dflt(_, n), reg), dflt(_, n)) == None{} : +Maybe<U32>}
  %Equal.sym(Bool, M.elem(t, reg), False{}, elem_is(t, reg, False{}, hr)) : {M.found(_, t) == None{} : +Maybe<U32>}
  {==}

def Laws.registered_name_is_itself(n, reg, h):
  %Equal.sym(Bool, M.elem(n, reg), True{}, elem_is(n, reg, True{}, h)) : {M.found(_, n) == Some{n} : +Maybe<U32>}
  {==}

def Laws.unregistered_name_is_nothing(n, reg, h):
  %Equal.sym(Bool, M.elem(n, reg), False{}, elem_is(n, reg, False{}, h)) : {M.found(_, n) == None{} : +Maybe<U32>}
  {==}

# The one-name checker.
def drop_spec(b: Bool, +e: M.Entry, +r: +List<M.Entry>) -> {M.drop(b, e, r) == Laws.spec_drop(b, e, r) : +List<M.Entry>}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def nonexempt_spec(es: +List<M.Entry>, +exc: +List<U32>) -> {M.nonexempt(es, exc) == Laws.spec_nonexempt(es, exc) : +List<M.Entry>}:
  match es:
    case Nil{}:
      {==}
    case Con{+e, +t}:
      match e:
        case M.Entry{+m, +d}:
          %nonexempt_spec(t, exc) : {M.drop(M.elem(m, exc), M.Entry{m, d}, M.nonexempt(t, exc)) == Laws.spec_drop(Laws.member(m, exc), M.Entry{m, d}, _) : +List<M.Entry>}
          %elem_member(m, exc) : {M.drop(M.elem(m, exc), M.Entry{m, d}, M.nonexempt(t, exc)) == Laws.spec_drop(_, M.Entry{m, d}, M.nonexempt(t, exc)) : +List<M.Entry>}
          drop_spec(M.elem(m, exc), M.Entry{m, d}, M.nonexempt(t, exc))

def other_spec(+n: U32, +c: U32, ne: +List<M.Entry>) -> {M.other(n, c, ne) == Laws.spec_other(n, c, ne) : Bool}:
  match ne:
    case Nil{}:
      {==}
    case Con{+e, +t}:
      match e:
        case M.Entry{+m, +d}:
          %other_spec(n, c, t) : {Bool.or(Bool.and(U32.is_eq(d, c), Bool.not(U32.is_eq(m, n))), M.other(n, c, t)) == Bool.or(Bool.and(U32.is_eq(d, c), Bool.not(U32.is_eq(m, n))), _) : Bool}
          {==}

def other_is(+n: U32, +c: U32, +ne: +List<M.Entry>, b: Bool, h: {Laws.spec_other(n, c, ne) == b : Bool}) -> {M.other(n, c, ne) == b : Bool}:
  %Equal.sym(Bool, M.other(n, c, ne), Laws.spec_other(n, c, ne), other_spec(n, c, ne)) : {_ == b : Bool}
  h

def keep_spec(b: Bool, +n: U32, +r: +List<U32>) -> {M.keep(b, n, r) == Laws.spec_keep(b, n, r) : +List<U32>}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def scan_spec(+ne: +List<M.Entry>, es: +List<M.Entry>, +exc: +List<U32>) -> {M.scan(ne, es, exc) == Laws.spec_scan(ne, es, exc) : +List<U32>}:
  match es:
    case Nil{}:
      {==}
    case Con{+e, +t}:
      match e:
        case M.Entry{+n, +c}:
          %scan_spec(ne, t, exc) : {M.keep(Bool.and(Bool.not(M.elem(n, exc)), M.other(n, c, ne)), n, M.scan(ne, t, exc)) == Laws.spec_keep(Bool.and(Bool.not(Laws.member(n, exc)), Laws.spec_other(n, c, ne)), n, _) : +List<U32>}
          %elem_member(n, exc) : {M.keep(Bool.and(Bool.not(M.elem(n, exc)), M.other(n, c, ne)), n, M.scan(ne, t, exc)) == Laws.spec_keep(Bool.and(Bool.not(_), Laws.spec_other(n, c, ne)), n, M.scan(ne, t, exc)) : +List<U32>}
          %other_spec(n, c, ne) : {M.keep(Bool.and(Bool.not(M.elem(n, exc)), M.other(n, c, ne)), n, M.scan(ne, t, exc)) == Laws.spec_keep(Bool.and(Bool.not(M.elem(n, exc)), _), n, M.scan(ne, t, exc)) : +List<U32>}
          keep_spec(Bool.and(Bool.not(M.elem(n, exc)), M.other(n, c, ne)), n, M.scan(ne, t, exc))

def Laws.checker_is_spec(full, exc):
  %nonexempt_spec(full, exc) : {M.scan(M.nonexempt(full, exc), full, exc) == Laws.spec_scan(_, full, exc) : +List<U32>}
  scan_spec(M.nonexempt(full, exc), full, exc)

def Laws.exempt_names_never_count(m, d, t, exc, hx):
  %Equal.sym(Bool, M.elem(m, exc), True{}, elem_is(m, exc, True{}, hx)) : {M.drop(_, M.Entry{m, d}, M.nonexempt(t, exc)) == M.nonexempt(t, exc) : +List<M.Entry>}
  {==}

def Laws.second_name_reported(n, c, ne, t, exc, hx, ho):
  %Equal.sym(Bool, M.elem(n, exc), False{}, elem_is(n, exc, False{}, hx)) : {M.keep(Bool.and(Bool.not(_), M.other(n, c, ne)), n, M.scan(ne, t, exc)) == Con{n, M.scan(ne, t, exc)} : +List<U32>}
  %Equal.sym(Bool, M.other(n, c, ne), True{}, other_is(n, c, ne, True{}, ho)) : {M.keep(Bool.and(Bool.not(False{}), _), n, M.scan(ne, t, exc)) == Con{n, M.scan(ne, t, exc)} : +List<U32>}
  {==}

def keep_and_false(b: Bool, +n: U32, +r: +List<U32>) -> {M.keep(Bool.and(b, False{}), n, r) == r : +List<U32>}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def Laws.sole_name_not_reported(n, c, ne, t, exc, ho):
  %Equal.sym(Bool, M.other(n, c, ne), False{}, other_is(n, c, ne, False{}, ho)) : {M.keep(Bool.and(Bool.not(M.elem(n, exc)), _), n, M.scan(ne, t, exc)) == M.scan(ne, t, exc) : +List<U32>}
  keep_and_false(Bool.not(M.elem(n, exc)), n, M.scan(ne, t, exc))

def Laws.exempt_name_not_reported(n, c, ne, t, exc, hx):
  %Equal.sym(Bool, M.elem(n, exc), True{}, elem_is(n, exc, True{}, hx)) : {M.keep(Bool.and(Bool.not(_), M.other(n, c, ne)), n, M.scan(ne, t, exc)) == M.scan(ne, t, exc) : +List<U32>}
  {==}
