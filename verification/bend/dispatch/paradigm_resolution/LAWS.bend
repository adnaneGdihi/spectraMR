import Base
import ./model.bend as M

# Intent for the paradigm and strategy keys, stated independently of model.bend.
# What an arm's YAML declares is what runs (owner directive 1), and the keys describe
# exactly that. The strategy class the arm resolves to owns its paradigm; there is no
# default (non-negotiable 3). An explicit strategy_class is the user's word: a
# training_mode beside it either names the same class and changes no paradigm, or the
# arm resolves to nothing and carries no key at all. A declared key is a table key the
# arm spelled exactly, preferring strategy_class, and exists only when the arm's class
# resolves: no key for a class that never runs. Owned by a human; changes
# owner-authorised 2026-11-19, for review.
#
# Scope: proved of paradigm_of, declared_strategy_key and strategy_keys
# (infrastructure/training/strategy_factory.py) over the whole key set (paradigm and
# declared key) of every arm, dotted or short strategy_class, with or without a
# training_mode beside it. Exact
# spelling, loadability (a dotted path that is no strategy class loads nothing) and
# class identity are facts Python supplies; the differential test recomputes them.
# Dropping an agreeing training_mode keeps the declared key only when strategy_class
# itself spells a key: beside a dotted path, that training_mode is the arm's only key.

def when(b: Bool, +x: +Maybe<U32>, +y: +Maybe<U32>) -> +Maybe<U32>:
  match b:
    case True{}:
      x
    case False{}:
      y

def declared_by(+c: U32, ds: +List<M.Decl>) -> +Maybe<U32>:
  match ds:
    case Nil{}:
      None{}
    case Con{+d, +t}:
      match d:
        case M.Decl{+k, +p}:
          when(U32.is_eq(c, k), p, declared_by(c, t))

# Both names load a class, and it is the same class.
def spec_same(a: +Maybe<U32>, +b: +Maybe<U32>) -> Bool:
  match a:
    case None{}:
      False{}
    case Some{+x}:
      match b:
        case None{}:
          False{}
        case Some{+y}:
          U32.is_eq(x, y)

def chosen_class(sc_set: Bool, +sc_cls: +Maybe<U32>, tm_set: Bool, +tm_cls: +Maybe<U32>) -> +Maybe<U32>:
  match sc_set:
    case True{}:
      match tm_set:
        case True{}:
          when(spec_same(sc_cls, tm_cls), sc_cls, None{})
        case False{}:
          sc_cls
    case False{}:
      when(tm_set, tm_cls, None{})

def class_paradigm(cls: +Maybe<U32>, +ds: +List<M.Decl>) -> +Maybe<U32>:
  match cls:
    case None{}:
      None{}
    case Some{+c}:
      declared_by(c, ds)

def prefer(a: +Maybe<U32>, +b: +Maybe<U32>) -> +Maybe<U32>:
  match a:
    case None{}:
      b
    case Some{+x}:
      Some{x}

def spec_declared(cls: +Maybe<U32>, +sc_decl: +Maybe<U32>, +tm_decl: +Maybe<U32>) -> +Maybe<U32>:
  match cls:
    case None{}:
      None{}
    case Some{+c}:
      prefer(sc_decl, tm_decl)

def spec_keys_of(+cls: +Maybe<U32>, +sc_decl: +Maybe<U32>, +tm_decl: +Maybe<U32>, +ds: +List<M.Decl>) -> M.Keys:
  M.Keys{class_paradigm(cls, ds), spec_declared(cls, sc_decl, tm_decl)}

def spec_keys(+sc_set: Bool, +sc_decl: +Maybe<U32>, +sc_cls: +Maybe<U32>, +tm_set: Bool, +tm_decl: +Maybe<U32>, +tm_cls: +Maybe<U32>, +ds: +List<M.Decl>) -> M.Keys:
  spec_keys_of(chosen_class(sc_set, sc_cls, tm_set, tm_cls), sc_decl, tm_decl, ds)

def par_of(k: M.Keys) -> +Maybe<U32>:
  match k:
    case M.Keys{+p, _}:
      p

def decl_of(k: M.Keys) -> +Maybe<U32>:
  match k:
    case M.Keys{_, +d}:
      d

# The model computes exactly the intended keys, for every arm and declaration table.
law model_is_spec:
  for +sc_set: Bool
  for +sc_decl: +Maybe<U32>
  for +sc_cls: +Maybe<U32>
  for +tm_set: Bool
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  {M.keys(sc_set, sc_decl, sc_cls, tm_set, tm_decl, tm_cls, ds) == spec_keys(sc_set, sc_decl, sc_cls, tm_set, tm_decl, tm_cls, ds) : M.Keys}

# The paradigm is that of the class strategy_class loads: a training_mode naming the
# same class changes nothing, whether the class is spelled as a key or a dotted path.
law explicit_wins:
  for +sc_decl: +Maybe<U32>
  for +sc_cls: +Maybe<U32>
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  for hs: {spec_same(sc_cls, tm_cls) == True{} : Bool}
  {par_of(M.keys(True{}, sc_decl, sc_cls, True{}, tm_decl, tm_cls, ds)) == par_of(M.keys(True{}, sc_decl, sc_cls, False{}, None{}, None{}, ds)) : +Maybe<U32>}

# A training_mode that does not load strategy_class's class (or a strategy_class that
# loads nothing) leaves the arm with no paradigm and no key: the mode never stands in.
law conflicting_mode_refuses:
  for +sc_decl: +Maybe<U32>
  for +sc_cls: +Maybe<U32>
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  for hs: {spec_same(sc_cls, tm_cls) == False{} : Bool}
  {M.keys(True{}, sc_decl, sc_cls, True{}, tm_decl, tm_cls, ds) == M.Keys{None{}, None{}} : M.Keys}

# No strategy named: no paradigm and no key.
law no_strategy_no_paradigm:
  for +sc_decl: +Maybe<U32>
  for +sc_cls: +Maybe<U32>
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  {M.keys(False{}, sc_decl, sc_cls, False{}, tm_decl, tm_cls, ds) == M.Keys{None{}, None{}} : M.Keys}

# A class that declares no paradigm gets none: there is no default paradigm.
law undeclared_class_no_paradigm:
  for +c: U32
  for +sc_decl: +Maybe<U32>
  for +tm_set: Bool
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  for hd: {declared_by(c, ds) == None{} : +Maybe<U32>}
  {par_of(M.keys(True{}, sc_decl, Some{c}, tm_set, tm_decl, tm_cls, ds)) == None{} : +Maybe<U32>}

# When strategy_class spells a table key, removing a training_mode that names the same
# class changes no key: the invariant the training_mode retirement relies on.
law drop_is_safe:
  for +k: U32
  for +sc_cls: +Maybe<U32>
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  for hs: {spec_same(sc_cls, tm_cls) == True{} : Bool}
  {M.keys(True{}, Some{k}, sc_cls, True{}, tm_decl, tm_cls, ds) == M.keys(True{}, Some{k}, sc_cls, False{}, None{}, None{}, ds) : M.Keys}

# The declared key is a name the arm wrote: none written, none declared.
law no_invented_key:
  for +sc_set: Bool
  for +sc_cls: +Maybe<U32>
  for +tm_set: Bool
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  {decl_of(M.keys(sc_set, None{}, sc_cls, tm_set, None{}, tm_cls, ds)) == None{} : +Maybe<U32>}

# A key exists only for an arm whose class resolves: no key for a class that never runs.
law key_needs_class:
  for +sc_set: Bool
  for +sc_decl: +Maybe<U32>
  for +sc_cls: +Maybe<U32>
  for +tm_set: Bool
  for +tm_decl: +Maybe<U32>
  for +tm_cls: +Maybe<U32>
  for +ds: +List<M.Decl>
  for h: {chosen_class(sc_set, sc_cls, tm_set, tm_cls) == None{} : +Maybe<U32>}
  {decl_of(M.keys(sc_set, sc_decl, sc_cls, tm_set, tm_decl, tm_cls, ds)) == None{} : +Maybe<U32>}
