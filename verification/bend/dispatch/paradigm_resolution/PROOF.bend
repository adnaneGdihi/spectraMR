import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def pick_when(b: Bool, +x: +Maybe<U32>, +y: +Maybe<U32>) -> {M.pick(b, x, y) == Laws.when(b, x, y) : +Maybe<U32>}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def lookup_declared(+c: U32, ds: +List<M.Decl>) -> {M.lookup(c, ds) == Laws.declared_by(c, ds) : +Maybe<U32>}:
  match ds:
    case Nil{}:
      {==}
    case Con{+d, +t}:
      match d:
        case M.Decl{+k, +p}:
          %lookup_declared(c, t) : {M.pick(U32.is_eq(c, k), p, M.lookup(c, t)) == Laws.when(U32.is_eq(c, k), p, _) : +Maybe<U32>}
          pick_when(U32.is_eq(c, k), p, M.lookup(c, t))

def same_spec(+a: +Maybe<U32>, +b: +Maybe<U32>) -> {M.same(a, b) == Laws.spec_same(a, b) : Bool}:
  match a:
    case None{}:
      {==}
    case Some{+x}:
      match b:
        case None{}:
          {==}
        case Some{+y}:
          {==}

# A spec agreement fact, as a fact about the model's same.
def same_is(+a: +Maybe<U32>, +b: +Maybe<U32>, v: Bool, h: {Laws.spec_same(a, b) == v : Bool}) -> {M.same(a, b) == v : Bool}:
  %Equal.sym(Bool, M.same(a, b), Laws.spec_same(a, b), same_spec(a, b)) : {_ == v : Bool}
  h

def resolve_chosen(sc_set: Bool, +sc_cls: +Maybe<U32>, tm_set: Bool, +tm_cls: +Maybe<U32>) -> {M.resolve(sc_set, sc_cls, tm_set, tm_cls) == Laws.chosen_class(sc_set, sc_cls, tm_set, tm_cls) : +Maybe<U32>}:
  match sc_set:
    case True{}:
      match tm_set:
        case True{}:
          %same_spec(sc_cls, tm_cls) : {M.pick(M.same(sc_cls, tm_cls), sc_cls, None{}) == Laws.when(_, sc_cls, None{}) : +Maybe<U32>}
          pick_when(M.same(sc_cls, tm_cls), sc_cls, None{})
        case False{}:
          {==}
    case False{}:
      match tm_set:
        case True{}:
          {==}
        case False{}:
          {==}

def first_prefer(a: +Maybe<U32>, +b: +Maybe<U32>) -> {M.first_some(a, b) == Laws.prefer(a, b) : +Maybe<U32>}:
  match a:
    case None{}:
      {==}
    case Some{+x}:
      {==}

def keys_of_spec(+c: +Maybe<U32>, +sd: +Maybe<U32>, +td: +Maybe<U32>, +ds: +List<M.Decl>) -> {M.keys_of(c, sd, td, ds) == Laws.spec_keys_of(c, sd, td, ds) : M.Keys}:
  match c:
    case None{}:
      {==}
    case Some{+x}:
      %lookup_declared(x, ds) : {M.Keys{M.lookup(x, ds), M.first_some(sd, td)} == M.Keys{_, Laws.prefer(sd, td)} : M.Keys}
      %first_prefer(sd, td) : {M.Keys{M.lookup(x, ds), M.first_some(sd, td)} == M.Keys{M.lookup(x, ds), _} : M.Keys}
      {==}

def Laws.model_is_spec(sc_set, sc_decl, sc_cls, tm_set, tm_decl, tm_cls, ds):
  %resolve_chosen(sc_set, sc_cls, tm_set, tm_cls) : {M.keys_of(M.resolve(sc_set, sc_cls, tm_set, tm_cls), sc_decl, tm_decl, ds) == Laws.spec_keys_of(_, sc_decl, tm_decl, ds) : M.Keys}
  keys_of_spec(M.resolve(sc_set, sc_cls, tm_set, tm_cls), sc_decl, tm_decl, ds)

# The laws below are proven against the model directly (no model_is_spec).
def Laws.explicit_wins(sc_decl, sc_cls, tm_decl, tm_cls, ds, hs):
  %Equal.sym(Bool, M.same(sc_cls, tm_cls), True{}, same_is(sc_cls, tm_cls, True{}, hs)) : {Laws.par_of(M.keys_of(M.pick(_, sc_cls, None{}), sc_decl, tm_decl, ds)) == Laws.par_of(M.keys_of(sc_cls, sc_decl, None{}, ds)) : +Maybe<U32>}
  {==}

def Laws.conflicting_mode_refuses(sc_decl, sc_cls, tm_decl, tm_cls, ds, hs):
  %Equal.sym(Bool, M.same(sc_cls, tm_cls), False{}, same_is(sc_cls, tm_cls, False{}, hs)) : {M.keys_of(M.pick(_, sc_cls, None{}), sc_decl, tm_decl, ds) == M.Keys{None{}, None{}} : M.Keys}
  {==}

def Laws.no_strategy_no_paradigm(sc_decl, sc_cls, tm_decl, tm_cls, ds):
  {==}

def lookup_none(+c: U32, +ds: +List<M.Decl>, hd: {Laws.declared_by(c, ds) == None{} : +Maybe<U32>}) -> {M.lookup(c, ds) == None{} : +Maybe<U32>}:
  %Equal.sym(+Maybe<U32>, M.lookup(c, ds), Laws.declared_by(c, ds), lookup_declared(c, ds)) : {_ == None{} : +Maybe<U32>}
  hd

def par_pick(b: Bool, +c: U32, +sd: +Maybe<U32>, +td: +Maybe<U32>, +ds: +List<M.Decl>, hd: {Laws.declared_by(c, ds) == None{} : +Maybe<U32>}) -> {Laws.par_of(M.keys_of(M.pick(b, Some{c}, None{}), sd, td, ds)) == None{} : +Maybe<U32>}:
  match b:
    case True{}:
      lookup_none(c, ds, hd)
    case False{}:
      {==}

def Laws.undeclared_class_no_paradigm(c, sc_decl, tm_set, tm_decl, tm_cls, ds, hd):
  match tm_set:
    case True{}:
      par_pick(M.same(Some{c}, tm_cls), c, sc_decl, tm_decl, ds, hd)
    case False{}:
      lookup_none(c, ds, hd)

def drop_keys(+c: +Maybe<U32>, +k: U32, +td: +Maybe<U32>, +ds: +List<M.Decl>) -> {M.keys_of(c, Some{k}, td, ds) == M.keys_of(c, Some{k}, None{}, ds) : M.Keys}:
  match c:
    case None{}:
      {==}
    case Some{+x}:
      {==}

def Laws.drop_is_safe(k, sc_cls, tm_decl, tm_cls, ds, hs):
  %Equal.sym(Bool, M.same(sc_cls, tm_cls), True{}, same_is(sc_cls, tm_cls, True{}, hs)) : {M.keys_of(M.pick(_, sc_cls, None{}), Some{k}, tm_decl, ds) == M.keys_of(sc_cls, Some{k}, None{}, ds) : M.Keys}
  drop_keys(sc_cls, k, tm_decl, ds)

def declared_none(+c: +Maybe<U32>, +ds: +List<M.Decl>) -> {Laws.decl_of(M.keys_of(c, None{}, None{}, ds)) == None{} : +Maybe<U32>}:
  match c:
    case None{}:
      {==}
    case Some{+x}:
      {==}

def Laws.no_invented_key(sc_set, sc_cls, tm_set, tm_cls, ds):
  declared_none(M.resolve(sc_set, sc_cls, tm_set, tm_cls), ds)

def Laws.key_needs_class(sc_set, sc_decl, sc_cls, tm_set, tm_decl, tm_cls, ds, h):
  %Equal.sym(+Maybe<U32>, M.resolve(sc_set, sc_cls, tm_set, tm_cls), Laws.chosen_class(sc_set, sc_cls, tm_set, tm_cls), resolve_chosen(sc_set, sc_cls, tm_set, tm_cls)) : {Laws.decl_of(M.keys_of(_, sc_decl, tm_decl, ds)) == None{} : +Maybe<U32>}
  %Equal.sym(+Maybe<U32>, Laws.chosen_class(sc_set, sc_cls, tm_set, tm_cls), None{}, h) : {Laws.decl_of(M.keys_of(_, sc_decl, tm_decl, ds)) == None{} : +Maybe<U32>}
  {==}
