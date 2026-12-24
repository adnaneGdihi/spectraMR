import Base

# The per-key decision of the two config validators that retire a spelling:
# reject_renamed_keys (a key in the block's raise table or in REMOVALS refuses) and
# fold_renamed_keys (a key in the block's fold table is moved to its canonical path).
# Python supplies, for one retired key found in a mount's mapping: which table serves
# it (`Cls`, with `drained` = membership in _DRAINED, which promotes a fold to a raise),
# whether the key is present, whether a negating record meets a bool value, and what the
# walk down the canonical path meets (`Canon`; equality is judged against the value the
# fold would write, after any negation). Nothing here is a float or a tensor.

type Cls is Data:
  NoRec{}
  Retired{}
  Staged{}

type Canon is Data:
  CAbsent{}
  CEqual{}
  CDiffer{}
  CNotBlock{}

type Why is Data:
  KRetired{}
  KNotBool{}
  KNotBlock{}
  KDisagree{}

type Out is Data:
  Untouched{}
  Refused{k: Why}
  Folded{neg: Bool}
  Dropped{}

# A drained fold record is a raise record (_DRAINED promotes it in _folds).
def effective(+drained: Bool, +c: Cls) -> Cls:
  match drained:
    case False{}:
      c
    case True{}:
      match c:
        case NoRec{}:
          NoRec{}
        case Retired{}:
          Retired{}
        case Staged{}:
          Retired{}

# The walk down the canonical path, once the value is admitted.
def walk(+neg: Bool, +k: Canon) -> Out:
  match k:
    case CNotBlock{}:
      Refused{KNotBlock{}}
    case CDiffer{}:
      Refused{KDisagree{}}
    case CEqual{}:
      Dropped{}
    case CAbsent{}:
      Folded{neg}

# A negating record needs a bool; every other value is carried as it is.
def admit(+neg: Bool, +isbool: Bool, +k: Canon) -> Out:
  match neg:
    case False{}:
      walk(False{}, k)
    case True{}:
      match isbool:
        case True{}:
          walk(True{}, k)
        case False{}:
          Refused{KNotBool{}}

def by_class(+c: Cls, +neg: Bool, +isbool: Bool, +k: Canon) -> Out:
  match c:
    case NoRec{}:
      Untouched{}
    case Retired{}:
      Refused{KRetired{}}
    case Staged{}:
      admit(neg, isbool, k)

def decide(+present: Bool, +drained: Bool, +c: Cls, +neg: Bool, +isbool: Bool, +k: Canon) -> Out:
  match present:
    case False{}:
      Untouched{}
    case True{}:
      by_class(effective(drained, c), neg, isbool, k)

# Whether the retired spelling is still in the mapping after the key was handled.
def survives(+o: Out) -> Bool:
  match o:
    case Untouched{}:
      True{}
    case Refused{+k}:
      True{}
    case Folded{+n}:
      False{}
    case Dropped{}:
      False{}
