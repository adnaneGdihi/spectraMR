import Base

# infrastructure/training/utils/metric_transform.resolve_metric_transform(strict=True) as
# a decision: which transform the metrics are computed under. Names are ids: 0 is "no
# transform" (every spelling of none), 1..k the registered transforms
# (IMPLEMENTED_METRIC_TRANSFORMS, k of them), anything above k a name nothing dispatches.
# Python supplies whether `domain: none` suppresses transforms, the caller's own name,
# what metrics.transform declares (the training input), what
# validation.scoring.output_transform declares (the canonical spelling) and the schema
# default of the latter. None: that surface declares nothing.

type Out is Data:
  Suppressed{}
  ByCaller{n: U32}
  Declared{n: U32}
  Default{n: U32}
  Disagreed{}
  Unknown{}

def when(b: Bool, +p: Out, +q: Out) -> Out:
  match b:
    case True{}:
      p
    case False{}:
      q

# A name runs only when it is registered.
def checked(+n: U32, +k: U32, +o: Out) -> Out:
  when(U32.is_le(n, k), o, Unknown{})

# metrics.transform restates what validation scores with: the scoring declaration, or
# the schema default when that is undeclared.
def agrees(t: +Maybe<U32>, s: +Maybe<U32>, +d: U32) -> Bool:
  match t:
    case None{}:
      True{}
    case Some{+x}:
      match s:
        case None{}:
          U32.is_eq(x, d)
        case Some{+y}:
          U32.is_eq(x, y)

def scored(s: +Maybe<U32>, +d: U32, +k: U32) -> Out:
  match s:
    case None{}:
      checked(d, k, Default{d})
    case Some{+y}:
      checked(y, k, Declared{y})

def settled(sup: Bool, c: +Maybe<U32>, +s: +Maybe<U32>, +d: U32, +k: U32) -> Out:
  match sup:
    case True{}:
      Suppressed{}
    case False{}:
      match c:
        case Some{+n}:
          checked(n, k, ByCaller{n})
        case None{}:
          scored(s, d, k)

def resolve(sup: Bool, +c: +Maybe<U32>, +t: +Maybe<U32>, +s: +Maybe<U32>, +d: U32, +k: U32) -> Out:
  when(agrees(t, s, d), settled(sup, c, s, d, k), Disagreed{})
