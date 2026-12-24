import Base

# models.registry.resolve_model_spatial_dims as a decision. The registry's spatial_dims
# capability is the owner of a model's native rank; Python supplies the YAML rank,
# whether the YAML set it explicitly, and the capability (none, one rank, or a set).

type Native is Data:
  Unannotated{}
  One{n: U32}
  Many{ns: +List<U32>}

type Rank is Data:
  Runs{n: U32}
  Refused{}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      U32.is_eq(x, h) || elem(x, t)

def when(b: Bool, +p: Rank, +q: Rank) -> Rank:
  match b:
    case True{}:
      p
    case False{}:
      q

def rank(+d: U32, explicit: Bool, nat: Native) -> Rank:
  match nat:
    case Unannotated{}:
      Runs{d}
    case One{+n}:
      when(explicit, when(U32.is_eq(d, n), Runs{n}, Refused{}), Runs{n})
    case Many{+ns}:
      when(elem(d, ns), Runs{d}, Refused{})
