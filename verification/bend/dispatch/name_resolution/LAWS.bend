import Base
import ./model.bend as M

# Intent for every registry (losses, metrics, models, strategies, sampling patterns), stated
# independently of model.bend. A config name resolves to the one class that will be
# built: one name per class, no aliases, no many-to-one names (owner directive
# 2026-11-18). While alias tables drain, an alias names its target and nothing else; a
# non-alias names itself; the answer is a registered name or no answer at all. There
# is no fallback (non-negotiable 3). Owned by a human; changes owner-authorised
# 2026-11-19, for review.
#
# Scope: name to name is proved of the loss registry and its build path
# (canonical_loss_name), the metric registry, the model factory's generator table
# (what create_generator builds, special handlers included), the strategy table and
# the sampling-pattern registry (SamplingPatternRegistry.resolve over
# _ACCELERATOR_REGISTRY and its ALIASES; its strip-and-lower fold is a fact the test
# reads from the one-name baseline, and its canonical-before-alias order agrees with the
# one hop because no ALIASES key is a canonical name, a premise the test asserts).
# Name to class is decided by the one-name checker below, run by the differential
# test on each live surface with today's ratchet (one_name_per_class.txt) as its
# exempt list, so the law tightens as that baseline shrinks. Case folds are facts the
# test reads from the same baseline. canonical_loss_name's NAME_ALIASES joins the loss
# alias table (still one hop); its lambda_ field prefix is a string step the test
# applies before the id is assigned, and the names it adds are checked for one name per
# class like any other.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

def first(b: Bool, +g: U32, rest: +Maybe<U32>) -> +Maybe<U32>:
  match b:
    case True{}:
      Some{g}
    case False{}:
      rest

def lookup(+n: U32, als: +List<M.Alias>) -> +Maybe<U32>:
  match als:
    case Nil{}:
      None{}
    case Con{+a, +t}:
      match a:
        case M.Alias{+k, +g}:
          first(U32.is_eq(n, k), g, lookup(n, t))

def hit(b: Bool, +c: U32) -> +Maybe<U32>:
  match b:
    case True{}:
      Some{c}
    case False{}:
      None{}

def via(m: +Maybe<U32>, +n: U32, +reg: +List<U32>) -> +Maybe<U32>:
  match m:
    case None{}:
      hit(member(n, reg), n)
    case Some{+t}:
      hit(member(t, reg), t)

def spec_resolve(+n: U32, +reg: +List<U32>, +als: +List<M.Alias>) -> +Maybe<U32>:
  via(lookup(n, als), n, reg)

# The model resolves exactly what the intent says, for every name and table.
law model_is_spec:
  for +n: U32
  for +reg: +List<U32>
  for +als: +List<M.Alias>
  {M.resolve(n, reg, als) == spec_resolve(n, reg, als) : +Maybe<U32>}

# An unregistered name that is no alias resolves to nothing: no default, no guess.
law no_fallback:
  for +n: U32
  for +reg: +List<U32>
  for +als: +List<M.Alias>
  for hk: {lookup(n, als) == None{} : +Maybe<U32>}
  for hr: {member(n, reg) == False{} : Bool}
  {M.resolve(n, reg, als) == None{} : +Maybe<U32>}

# A registered name that is no alias resolves to itself.
law canonical_fixed_point:
  for +n: U32
  for +reg: +List<U32>
  for +als: +List<M.Alias>
  for hk: {lookup(n, als) == None{} : +Maybe<U32>}
  for hr: {member(n, reg) == True{} : Bool}
  {M.resolve(n, reg, als) == Some{n} : +Maybe<U32>}

# An alias resolves to its registered target in one hop.
law alias_one_hop:
  for +n: U32
  for +t: U32
  for +reg: +List<U32>
  for +als: +List<M.Alias>
  for hk: {lookup(n, als) == Some{t} : +Maybe<U32>}
  for hr: {member(t, reg) == True{} : Bool}
  {M.resolve(n, reg, als) == Some{t} : +Maybe<U32>}

# An alias whose target is unregistered misses, even when the alias spelling
# itself happens to be registered: the raw name is never a fallback.
law dangling_alias_misses:
  for +n: U32
  for +t: U32
  for +reg: +List<U32>
  for +als: +List<M.Alias>
  for hk: {lookup(n, als) == Some{t} : +Maybe<U32>}
  for hr: {member(t, reg) == False{} : Bool}
  {M.resolve(n, reg, als) == None{} : +Maybe<U32>}

# One name per class (owner directive, 2026-11-18): no aliases, no renaming, no
# substitution. With no alias table, a name resolves to itself when registered and
# to nothing otherwise. The laws above about aliases (alias_one_hop,
# dangling_alias_misses) describe the debt while alias tables drain; a ratchet gate
# drives every table to empty, at which point these two are the whole contract.
law registered_name_is_itself:
  for +n: U32
  for +reg: +List<U32>
  for h: {member(n, reg) == True{} : Bool}
  {M.resolve(n, reg, []) == Some{n} : +Maybe<U32>}

law unregistered_name_is_nothing:
  for +n: U32
  for +reg: +List<U32>
  for h: {member(n, reg) == False{} : Bool}
  {M.resolve(n, reg, []) == None{} : +Maybe<U32>}

# One name per class (owner directive 2026-11-18), as a checker over (name, class)
# entries: a name is reported when it is not exempt and another non-exempt name builds
# the same class. The exempt list is the shrink-only ratchet, never written here.
def spec_drop(b: Bool, +e: M.Entry, +rest: +List<M.Entry>) -> +List<M.Entry>:
  match b:
    case True{}:
      rest
    case False{}:
      Con{e, rest}

def spec_nonexempt(es: +List<M.Entry>, +exc: +List<U32>) -> +List<M.Entry>:
  match es:
    case Nil{}:
      []
    case Con{+e, +t}:
      match e:
        case M.Entry{+m, +d}:
          spec_drop(member(m, exc), M.Entry{m, d}, spec_nonexempt(t, exc))

# Another name than n, among the kept entries, builds class c.
def spec_other(+n: U32, +c: U32, ne: +List<M.Entry>) -> Bool:
  match ne:
    case Nil{}:
      False{}
    case Con{+e, +t}:
      match e:
        case M.Entry{+m, +d}:
          Bool.or(Bool.and(U32.is_eq(d, c), Bool.not(U32.is_eq(m, n))), spec_other(n, c, t))

def spec_keep(b: Bool, +n: U32, +rest: +List<U32>) -> +List<U32>:
  match b:
    case True{}:
      Con{n, rest}
    case False{}:
      rest

def spec_scan(+ne: +List<M.Entry>, es: +List<M.Entry>, +exc: +List<U32>) -> +List<U32>:
  match es:
    case Nil{}:
      []
    case Con{+e, +t}:
      match e:
        case M.Entry{+n, +c}:
          spec_keep(Bool.and(Bool.not(member(n, exc)), spec_other(n, c, ne)), n, spec_scan(ne, t, exc))

def spec_violations(+full: +List<M.Entry>, +exc: +List<U32>) -> +List<U32>:
  spec_scan(spec_nonexempt(full, exc), full, exc)

# The checker reports exactly the intended names, for every surface and exempt list.
law checker_is_spec:
  for +full: +List<M.Entry>
  for +exc: +List<U32>
  {M.violations(full, exc) == spec_violations(full, exc) : +List<U32>}

# An exempt name never counts as another name of a class.
law exempt_names_never_count:
  for +m: U32
  for +d: U32
  for +t: +List<M.Entry>
  for +exc: +List<U32>
  for hx: {member(m, exc) == True{} : Bool}
  {M.nonexempt(Con{M.Entry{m, d}, t}, exc) == M.nonexempt(t, exc) : +List<M.Entry>}

# A name that builds the same class as another non-exempt name is reported.
law second_name_reported:
  for +n: U32
  for +c: U32
  for +ne: +List<M.Entry>
  for +t: +List<M.Entry>
  for +exc: +List<U32>
  for hx: {member(n, exc) == False{} : Bool}
  for ho: {spec_other(n, c, ne) == True{} : Bool}
  {M.scan(ne, Con{M.Entry{n, c}, t}, exc) == Con{n, M.scan(ne, t, exc)} : +List<U32>}

# The only non-exempt name of its class is never reported.
law sole_name_not_reported:
  for +n: U32
  for +c: U32
  for +ne: +List<M.Entry>
  for +t: +List<M.Entry>
  for +exc: +List<U32>
  for ho: {spec_other(n, c, ne) == False{} : Bool}
  {M.scan(ne, Con{M.Entry{n, c}, t}, exc) == M.scan(ne, t, exc) : +List<U32>}

# A ratchet-exempt name is never reported; it is debt the baseline already records.
law exempt_name_not_reported:
  for +n: U32
  for +c: U32
  for +ne: +List<M.Entry>
  for +t: +List<M.Entry>
  for +exc: +List<U32>
  for hx: {member(n, exc) == True{} : Bool}
  {M.scan(ne, Con{M.Entry{n, c}, t}, exc) == M.scan(ne, t, exc) : +List<U32>}
