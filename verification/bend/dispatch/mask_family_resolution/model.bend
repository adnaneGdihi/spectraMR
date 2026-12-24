import Base

# Which sampling family a declared name builds, on the two paths that read one.
#
# accel mirrors the accelerator path of KSpaceMaskGenerator._get_accelerator
# (training/utils/kspace_masks.py): SamplingPatternRegistry.resolve, canonical key first
# and then one alias hop, then create_kspace_accelerator, which builds the registry entry
# for that key or raises. static mirrors KSpaceMaskGenerator.generate_mask: a native
# MaskType value first, else the canonical name's ACCELERATOR_TO_MASK_TYPE entry, else
# a refusal. render is the static path at the canonical name the accelerator path
# chose, so a name both paths admit is judged against its own family's static twin.
#
# Names, classes and masks are ids. Python supplies, per name n: rn, the class the
# factory builds for n when n is a registry key; al, its alias target; rt, the class
# the factory builds for that target; nn and nt, whether n and the target are MaskType
# values (a mask id is the id of its value as a name); an and at, the
# ACCELERATOR_TO_MASK_TYPE entries of n and of the target.

type Out is Data:
  Refused{}
  AccelOnly{c: U32}
  StaticOnly{m: U32}
  Both{c: U32, m: U32}
  Split{c: U32, m: U32}

# The alias hop of the accelerator path: the target's class, or a refusal.
def hop_class(al: +Maybe<U32>, +rt: +Maybe<U32>) -> +Maybe<U32>:
  match al:
    case None{}:
      None{}
    case Some{+t}:
      rt

def accel(rn: +Maybe<U32>, +al: +Maybe<U32>, +rt: +Maybe<U32>) -> +Maybe<U32>:
  match rn:
    case Some{+c}:
      Some{c}
    case None{}:
      hop_class(al, rt)

# The alias hop of the static path: the target's static twin, or a refusal.
def hop_twin(al: +Maybe<U32>, +at: +Maybe<U32>) -> +Maybe<U32>:
  match al:
    case None{}:
      None{}
    case Some{+t}:
      at

def via_canonical(rn: +Maybe<U32>, +al: +Maybe<U32>, +an: +Maybe<U32>, +at: +Maybe<U32>) -> +Maybe<U32>:
  match rn:
    case Some{+c}:
      an
    case None{}:
      hop_twin(al, at)

def static(+n: U32, nn: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, +an: +Maybe<U32>, +at: +Maybe<U32>) -> +Maybe<U32>:
  match nn:
    case True{}:
      Some{n}
    case False{}:
      via_canonical(rn, al, an, at)

# A canonical name renders as itself when it is a MaskType value, else as its entry.
def own(b: Bool, +x: U32, +m: +Maybe<U32>) -> +Maybe<U32>:
  match b:
    case True{}:
      Some{x}
    case False{}:
      m

def target_twin(al: +Maybe<U32>, nt: Bool, +at: +Maybe<U32>) -> +Maybe<U32>:
  match al:
    case None{}:
      None{}
    case Some{+t}:
      own(nt, t, at)

def render(+n: U32, nn: Bool, rn: +Maybe<U32>, +al: +Maybe<U32>, nt: Bool, +an: +Maybe<U32>, +at: +Maybe<U32>) -> +Maybe<U32>:
  match rn:
    case Some{+c}:
      own(nn, n, an)
    case None{}:
      target_twin(al, nt, at)

def same(r: +Maybe<U32>, +m: U32) -> Bool:
  match r:
    case None{}:
      False{}
    case Some{+x}:
      U32.is_eq(x, m)

def agree(b: Bool, +c: U32, +m: U32) -> Out:
  match b:
    case True{}:
      Both{c, m}
    case False{}:
      Split{c, m}

def static_alone(s: +Maybe<U32>) -> Out:
  match s:
    case None{}:
      Refused{}
    case Some{+m}:
      StaticOnly{m}

def with_class(+c: U32, s: +Maybe<U32>, +r: +Maybe<U32>) -> Out:
  match s:
    case None{}:
      AccelOnly{c}
    case Some{+m}:
      agree(same(r, m), c, m)

def both(a: +Maybe<U32>, +s: +Maybe<U32>, +r: +Maybe<U32>) -> Out:
  match a:
    case None{}:
      static_alone(s)
    case Some{+c}:
      with_class(c, s, r)

def family(+n: U32, +nn: Bool, +nt: Bool, +rn: +Maybe<U32>, +al: +Maybe<U32>, +rt: +Maybe<U32>, +an: +Maybe<U32>, +at: +Maybe<U32>) -> Out:
  both(accel(rn, al, rt), static(n, nn, rn, al, an, at), render(n, nn, rn, al, nt, an, at))
