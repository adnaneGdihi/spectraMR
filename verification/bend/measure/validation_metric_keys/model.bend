import Base

# Which metric keys a validation pass emits, and which emitted key a monitor reads. Emission:
# each metric of the registry set (validation_metric_set) is written once as a bare key when
# the strategy does not emit rungs (validation_emits_rung_keys_only), and otherwise once per
# rung of the ladder (resolve_cascade_levels) followed by its cascade mean, and never bare.
# Resolution (metric_keys.early_stop_monitor_candidates, read first-hit by resolve_metric_key):
# the monitor as written, then the same name in the other `val_` namespace. A rung or mean
# suffix is never added or stripped. Python supplies metric ids, the rung flag, the ladder
# and the `val_` namespace each name is written in.

type Form is Data:
  Bare{}
  Rung{r: U32}
  Mean{}

type Name is Data:
  Name{pre: Bool, metric: U32, form: Form}

type Hit is Data:
  Found{n: Name}
  Missing{}

def bare(+p: Bool, ds: +List<U32>) -> +List<Name>:
  match ds:
    case Nil{}:
      []
    case Con{+h, +t}:
      Name{p, h, Bare{}} <> bare(p, t)

def rungs_then(+p: Bool, +m: U32, ls: +List<U32>, +rest: +List<Name>) -> +List<Name>:
  match ls:
    case Nil{}:
      rest
    case Con{+h, +t}:
      Name{p, m, Rung{h}} <> rungs_then(p, m, t, rest)

def per_metric(+p: Bool, +m: U32, ls: +List<U32>, +rest: +List<Name>) -> +List<Name>:
  match ls:
    case Nil{}:
      rest
    case Con{+h, +t}:
      rungs_then(p, m, h <> t, Name{p, m, Mean{}} <> rest)

def ladder(+p: Bool, ds: +List<U32>, +ls: +List<U32>) -> +List<Name>:
  match ds:
    case Nil{}:
      []
    case Con{+h, +t}:
      per_metric(p, h, ls, ladder(p, t, ls))

def emit(+ds: +List<U32>, rungs: Bool, +p: Bool, +ls: +List<U32>) -> +List<Name>:
  match rungs:
    case False{}:
      bare(p, ds)
    case True{}:
      ladder(p, ds, ls)

def bool_eq(a: Bool, b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      Bool.not(b)

def form_eq(a: Form, b: Form) -> Bool:
  match a:
    case Bare{}:
      match b:
        case Bare{}:
          True{}
        case Rung{_}:
          False{}
        case Mean{}:
          False{}
    case Rung{+r}:
      match b:
        case Bare{}:
          False{}
        case Rung{+s}:
          U32.is_eq(r, s)
        case Mean{}:
          False{}
    case Mean{}:
      match b:
        case Bare{}:
          False{}
        case Rung{_}:
          False{}
        case Mean{}:
          True{}

def name_eq(a: Name, b: Name) -> Bool:
  match a:
    case Name{+p, +m, +f}:
      match b:
        case Name{+q, +n, +g}:
          Bool.and(bool_eq(p, q), Bool.and(U32.is_eq(m, n), form_eq(f, g)))

def has(+n: Name, es: +List<Name>) -> Bool:
  match es:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      name_eq(n, h) || has(n, t)

# `val_<k>` also tries `<k>`, and `<k>` also tries `val_<k>`.
def unprefixed(p: Bool, +m: U32, +f: Form, +rest: +List<Name>) -> +List<Name>:
  match p:
    case True{}:
      Name{False{}, m, f} <> rest
    case False{}:
      Name{True{}, m, f} <> rest

def candidates(mon: Name) -> +List<Name>:
  match mon:
    case Name{+p, +m, +f}:
      Name{p, m, f} <> unprefixed(p, m, f, [])

def pick(b: Bool, +h: Name, +rest: Hit) -> Hit:
  match b:
    case True{}:
      Found{h}
    case False{}:
      rest

def first(cs: +List<Name>, +es: +List<Name>) -> Hit:
  match cs:
    case Nil{}:
      Missing{}
    case Con{+h, +t}:
      pick(has(h, es), h, first(t, es))

def resolve(+mon: Name, +es: +List<Name>) -> Hit:
  first(candidates(mon), es)
