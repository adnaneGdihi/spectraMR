import Base

# models/diffusion/kspace_process.resolve_sampling_field as a decision: the rule
# resolve_undersampling_kwargs applies to every sampling fact. Values are ids, one per
# Python equality class. Python supplies, per fact, what the acceleration block
# declares, what the generator kwargs declare (None: that surface declares nothing),
# the block's own value (its schema default when undeclared) and the literal default
# (None: the key is omitted and the accelerator's own default applies).

type Out is Data:
  Built{v: U32}
  Omitted{}
  Refused{}

def when(b: Bool, +p: Out, +q: Out) -> Out:
  match b:
    case True{}:
      p
    case False{}:
      q

def literal(l: +Maybe<U32>) -> Out:
  match l:
    case None{}:
      Omitted{}
    case Some{+d}:
      Built{d}

def fallback(s: +Maybe<U32>, +l: +Maybe<U32>) -> Out:
  match s:
    case None{}:
      literal(l)
    case Some{+d}:
      Built{d}

def resolve_field(a: +Maybe<U32>, o: +Maybe<U32>, +s: +Maybe<U32>, +l: +Maybe<U32>) -> Out:
  match a:
    case None{}:
      match o:
        case None{}:
          fallback(s, l)
        case Some{+y}:
          Built{y}
    case Some{+x}:
      match o:
        case None{}:
          Built{x}
        case Some{+y}:
          when(U32.is_eq(x, y), Built{x}, Refused{})
