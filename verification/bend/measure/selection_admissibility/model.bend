import Base

# Checkpoint-selection admissibility as decisions over classified inputs.
# selection_rules.apply_selection_rule: each guard term as _excess reads it (missing,
# non-finite, finite at or below its limit, finite above it), each ring's target SNR
# against SNR_GUARD_MIN, the guard excess summed over every guard rung, and the
# composite each rule stamps. ConfigHealthChecker.check_selection_rule_metrics_declared:
# whether the guard rungs are cascade rungs. DiffusionTrainingStrategy._stamp_accel_mean
# and _stamp_zf_normalised_mean: which cascade-mean suffix is stamped. Python supplies
# the classification of every metric value, each rung level times 1000, and whether
# the rule's metrics are declared.

type Term is Data:
  Missing{}
  NonFinite{}
  Within{}
  Over{}

type Snr is Data:
  SnrMissing{}
  SnrNonFinite{}
  Below{}
  Guarded{}

type Ex is Data:
  Raised{}
  Unmeasurable{}
  Exceeds{}
  Clean{}

type Ring is Data:
  Ring{snr: Snr, ratio: Term}

type Rung is Data:
  Rung{fab: Term, nse: Term, mid1: Ring, mid2: Ring, high: Ring}

type Rule is Data:
  NoRule{}
  RingFidelity{mid1: Bool, mid2: Bool}
  HfenVsZf{present: Bool}

type Comp is Data:
  NoComposite{}
  Infinite{}
  Finite{}

type Out is Data:
  Nothing{}
  Refused{}
  Stamped{comp: Comp, tripped: Bool}

type Verdict is Data:
  Clear{}
  Refuse{}

type Stamp is Data:
  NoStamp{}
  Mean{}
  Partial{}

def excess(t: Term) -> Ex:
  match t:
    case Missing{}:
      Raised{}
    case NonFinite{}:
      Unmeasurable{}
    case Within{}:
      Clean{}
    case Over{}:
      Exceeds{}

# Both ring keys are read before the SNR is compared, so a missing ratio raises even
# on an unguarded ring.
def present(t: Term, e: Ex) -> Ex:
  match t:
    case Missing{}:
      Raised{}
    case NonFinite{}:
      e
    case Within{}:
      e
    case Over{}:
      e

def ring_excess(g: Ring) -> Ex:
  match g:
    case Ring{s, r}:
      match s:
        case SnrMissing{}:
          Raised{}
        case SnrNonFinite{}:
          present(r, Unmeasurable{})
        case Below{}:
          present(r, Clean{})
        case Guarded{}:
          excess(r)

def add(a: Ex, b: Ex) -> Ex:
  match a:
    case Raised{}:
      Raised{}
    case Unmeasurable{}:
      match b:
        case Raised{}:
          Raised{}
        case Unmeasurable{}:
          Unmeasurable{}
        case Exceeds{}:
          Unmeasurable{}
        case Clean{}:
          Unmeasurable{}
    case Exceeds{}:
      match b:
        case Raised{}:
          Raised{}
        case Unmeasurable{}:
          Unmeasurable{}
        case Exceeds{}:
          Exceeds{}
        case Clean{}:
          Exceeds{}
    case Clean{}:
      b

def rung_excess(g: Rung) -> Ex:
  match g:
    case Rung{f, n, a, b, c}:
      add(excess(f), add(excess(n), add(ring_excess(a), add(ring_excess(b), ring_excess(c)))))

def total(rs: +List<Rung>) -> Ex:
  match rs:
    case Nil{}:
      Clean{}
    case Con{+h, +t}:
      add(rung_excess(h), total(t))

def composite(e: Ex) -> Out:
  match e:
    case Raised{}:
      Refused{}
    case Unmeasurable{}:
      Stamped{Infinite{}, True{}}
    case Exceeds{}:
      Stamped{Finite{}, True{}}
    case Clean{}:
      Stamped{Finite{}, False{}}

# The composite of a rule averaging fewer rings than it names is deleted; the guard
# columns stay.
def keep_if(both: Bool, o: Out) -> Out:
  match both:
    case True{}:
      o
    case False{}:
      match o:
        case Nothing{}:
          Nothing{}
        case Refused{}:
          Refused{}
        case Stamped{_, t}:
          Stamped{NoComposite{}, t}

# Only mid1 stamped: the composite is deleted; neither: refused.
def lone_ring(m2: Bool, e: Ex) -> Out:
  match m2:
    case True{}:
      keep_if(False{}, composite(e))
    case False{}:
      Refused{}

def ring_rule(m1: Bool, m2: Bool, e: Ex) -> Out:
  match m1:
    case True{}:
      keep_if(m2, composite(e))
    case False{}:
      lone_ring(m2, e)

def hfen_rule(p: Bool, e: Ex) -> Out:
  match p:
    case False{}:
      Refused{}
    case True{}:
      composite(e)

def apply(r: Rule, +rs: +List<Rung>) -> Out:
  match r:
    case NoRule{}:
      Nothing{}
    case RingFidelity{m1, m2}:
      ring_rule(m1, m2, total(rs))
    case HfenVsZf{p}:
      hfen_rule(p, total(rs))

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), elem(x, t))

def subset(xs: +List<U32>, +ys: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      Bool.and(elem(h, ys), subset(t, ys))

# The default guard ladder is [8x].
def is_default(xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      match t:
        case Nil{}:
          U32.is_eq(h, 8000)
        case Con{_, _}:
          False{}

def verdict(b: Bool) -> Verdict:
  match b:
    case True{}:
      Clear{}
    case False{}:
      Refuse{}

# none: guard rungs that nothing reads are refused when authored or not the default;
# a guarded rule: every guard rung is a cascade rung, then its metrics are declared.
def guard_check(none: Bool, authored: Bool, rungs: +List<U32>, ladder: +List<U32>, declared: Bool) -> Verdict:
  match none:
    case True{}:
      verdict(Bool.not(Bool.or(authored, Bool.not(is_default(rungs)))))
    case False{}:
      verdict(Bool.and(subset(rungs, ladder), declared))

def any(ps: +List<Bool>) -> Bool:
  match ps:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(h, any(t))

def all(ps: +List<Bool>) -> Bool:
  match ps:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      Bool.and(h, all(t))

def stamp(some: Bool, full: Bool) -> Stamp:
  match some:
    case False{}:
      NoStamp{}
    case True{}:
      match full:
        case True{}:
          Mean{}
        case False{}:
          Partial{}

# _stamp_zf_normalised_mean: a rung without its ratio makes the mean partial.
def zf_mean(complete: Bool, +ps: +List<Bool>) -> Stamp:
  stamp(any(ps), Bool.and(complete, all(ps)))

# _stamp_accel_mean: a rung without the metric makes its mean partial.
def accel_mean(complete: Bool, +ps: +List<Bool>) -> Stamp:
  stamp(any(ps), Bool.and(all(ps), complete))
