import Base

# models/losses/weights.build_loss_weight_table per canonical loss name, its warm-up set,
# and models/losses/pre_dc_partition.pre_dc_weights per k-space bin. Python supplies, per
# name, every declaration of it (the agreement class of its weight, 0 for a weight of 0,
# and whether it is on: a list entry written `enabled: false` is off, a lambda is on) and
# whether an `enable_<x>: false` flag disables it; per arm, whether `warmup_losses` is
# written and which names it lists; per bin, whether the rung keeps it (m) and whether it
# was acquired (a), with whether the mask is known and whether the rung leaves no null bin.

type Decl is Data:
  Decl{value: U32, on: Bool}

type Spec is Data:
  Absent{}
  Conflict{}
  Entry{weight: U32, enabled: Bool, built: Bool}

type Warmup is Data:
  Default{}
  Given{names: +List<U32>}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), elem(x, t))

# Every declaration's weight is v.
def agrees(+v: U32, ds: +List<Decl>) -> Bool:
  match ds:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case Decl{+w, +o}:
          Bool.and(U32.is_eq(v, w), agrees(v, t))

def all_on(ds: +List<Decl>) -> Bool:
  match ds:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      match h:
        case Decl{+w, +o}:
          Bool.and(o, all_on(t))

def pick(b: Bool, +p: Spec, +q: Spec) -> Spec:
  match b:
    case True{}:
      p
    case False{}:
      q

def enabled_entry(on: Bool, +v: U32) -> Spec:
  match on:
    case True{}:
      Entry{v, True{}, Bool.not(U32.is_eq(v, 0))}
    case False{}:
      Entry{0, False{}, False{}}

def resolve(ds: +List<Decl>, +flag_off: Bool) -> Spec:
  match ds:
    case Nil{}:
      pick(flag_off, Entry{0, False{}, False{}}, Absent{})
    case Con{+h, +t}:
      match h:
        case Decl{+v, +o}:
          pick(agrees(v, t), pick(flag_off, Entry{0, False{}, False{}}, enabled_entry(Bool.and(o, all_on(t)), v)), Conflict{})

# Whether the warm-up gate holds name n.
def gate(c: Warmup, +dflt: +List<U32>, +n: U32) -> Bool:
  match c:
    case Default{}:
      elem(n, dflt)
    case Given{+l}:
      elem(n, l)

# The rung weight of one bin.
def rung_w(rung_on: Bool, +known: Bool, +m: Bool, +a: Bool) -> Bool:
  match rung_on:
    case True{}:
      Bool.and(known, Bool.and(m, a))
    case False{}:
      False{}

# The null-band weight of one bin; `empty` is that the rung leaves no acquired bin unkept.
def null_w(null_on: Bool, known: Bool, empty: Bool, +rung_on: Bool, +m: Bool, +a: Bool) -> Bool:
  match null_on:
    case False{}:
      False{}
    case True{}:
      match known:
        case False{}:
          a
        case True{}:
          match empty:
            case True{}:
              Bool.and(Bool.not(rung_on), a)
            case False{}:
              Bool.and(Bool.not(m), a)
