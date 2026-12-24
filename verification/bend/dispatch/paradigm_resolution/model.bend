import Base

# strategy_factory.paradigm_of / declared_strategy_key / strategy_keys as one decision.
# Python supplies, per name, the facts that need the live code: whether it is set,
# the strategy-table key it spells exactly (no case fold) and the class it loads, if
# any; and per class, the paradigm it declares, if any.

type Decl is Data:
  Decl{cls: U32, par: +Maybe<U32>}

type Keys is Data:
  Keys{par: +Maybe<U32>, decl: +Maybe<U32>}

def pick(b: Bool, +x: +Maybe<U32>, +y: +Maybe<U32>) -> +Maybe<U32>:
  match b:
    case True{}:
      x
    case False{}:
      y

def lookup(+c: U32, ds: +List<Decl>) -> +Maybe<U32>:
  match ds:
    case Nil{}:
      None{}
    case Con{+d, +t}:
      match d:
        case Decl{+k, +p}:
          pick(U32.is_eq(c, k), p, lookup(c, t))

def first_some(a: +Maybe<U32>, +b: +Maybe<U32>) -> +Maybe<U32>:
  match a:
    case None{}:
      b
    case Some{+x}:
      Some{x}

# Both names load a class, and it is the same class.
def same(a: +Maybe<U32>, +b: +Maybe<U32>) -> Bool:
  match a:
    case None{}:
      False{}
    case Some{+x}:
      match b:
        case None{}:
          False{}
        case Some{+y}:
          U32.is_eq(x, y)

# strategy_class runs; a training_mode beside it must load the same class.
def beside(tm_set: Bool, +sc_cls: +Maybe<U32>, +tm_cls: +Maybe<U32>) -> +Maybe<U32>:
  match tm_set:
    case True{}:
      pick(same(sc_cls, tm_cls), sc_cls, None{})
    case False{}:
      sc_cls

# strategy_class is tried first and never falls back to training_mode.
def resolve(sc_set: Bool, +sc_cls: +Maybe<U32>, tm_set: Bool, +tm_cls: +Maybe<U32>) -> +Maybe<U32>:
  match sc_set:
    case True{}:
      beside(tm_set, sc_cls, tm_cls)
    case False{}:
      match tm_set:
        case True{}:
          tm_cls
        case False{}:
          None{}

def paradigm(cls: +Maybe<U32>, +ds: +List<Decl>) -> +Maybe<U32>:
  match cls:
    case None{}:
      None{}
    case Some{+c}:
      lookup(c, ds)

# A key is declared only for an arm whose strategy resolves.
def declared(cls: +Maybe<U32>, +sc_decl: +Maybe<U32>, +tm_decl: +Maybe<U32>) -> +Maybe<U32>:
  match cls:
    case None{}:
      None{}
    case Some{+c}:
      first_some(sc_decl, tm_decl)

def keys_of(+cls: +Maybe<U32>, +sc_decl: +Maybe<U32>, +tm_decl: +Maybe<U32>, +ds: +List<Decl>) -> Keys:
  Keys{paradigm(cls, ds), declared(cls, sc_decl, tm_decl)}

def keys(+sc_set: Bool, +sc_decl: +Maybe<U32>, +sc_cls: +Maybe<U32>, +tm_set: Bool, +tm_decl: +Maybe<U32>, +tm_cls: +Maybe<U32>, +ds: +List<Decl>) -> Keys:
  keys_of(resolve(sc_set, sc_cls, tm_set, tm_cls), sc_decl, tm_decl, ds)
