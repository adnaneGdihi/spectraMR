import Base

# The manifest of ConfigHealthChecker.run_all_checks as a decision over discrete facts.
# Python supplies, as ids: the check_* methods the class defines (defined), the
# KNOWN_INERT allowlist (inert), the self.check_* calls run_all_checks makes in source
# order (calls), the committed manifest (manifest), the check_name strings the class
# emits (emitted), the names in scripts/ci/health_check_names.txt (ledger) and
# FATAL_HEALTH_CHECKS (fatal). Each component is True when its violation is present.

type Verdict is Data:
  Verdict{twice: Bool, orphaned: Bool, undefined: Bool, stale: Bool, reordered: Bool, unledgered: Bool, unemitted: Bool, fatal_silent: Bool}

def elem(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), elem(x, t))

# Some call recurs later in the sequence.
def runs_twice(calls: +List<U32>) -> Bool:
  match calls:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(elem(h, t), runs_twice(t))

# meta_orphan_checks: defined - invoked - KNOWN_INERT is non-empty.
def orphan(+defined: +List<U32>, +inert: +List<U32>, +calls: +List<U32>) -> Bool:
  match defined:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.and(Bool.not(elem(h, calls)), Bool.not(elem(h, inert))), orphan(t, inert, calls))

# A call names no defined check.
def unknown(+calls: +List<U32>, +defined: +List<U32>) -> Bool:
  match calls:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.not(elem(h, defined)), unknown(t, defined))

# meta_orphan_checks: KNOWN_INERT - (defined - invoked) is non-empty, i.e. an
# allowlisted check that runs or no longer exists.
def stale_entry(+inert: +List<U32>, +defined: +List<U32>, +calls: +List<U32>) -> Bool:
  match inert:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.or(elem(h, calls), Bool.not(elem(h, defined))), stale_entry(t, defined, calls))

# The call sequence equals the manifest, position by position.
def same_order(+a: +List<U32>, +b: +List<U32>) -> Bool:
  match a:
    case Nil{}:
      match b:
        case Nil{}:
          True{}
        case Con{+k, +u}:
          False{}
    case Con{+h, +t}:
      match b:
        case Nil{}:
          False{}
        case Con{+k, +u}:
          Bool.and(U32.is_eq(h, k), same_order(t, u))

# Some name of xs is absent from ys.
def outside(+xs: +List<U32>, +ys: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.not(elem(h, ys)), outside(t, ys))

def audit(+defined: +List<U32>, +inert: +List<U32>, +calls: +List<U32>, +manifest: +List<U32>, +emitted: +List<U32>, +ledger: +List<U32>, +fatal: +List<U32>) -> Verdict:
  Verdict{runs_twice(calls), orphan(defined, inert, calls), unknown(calls, defined), stale_entry(inert, defined, calls), Bool.not(same_order(calls, manifest)), outside(emitted, ledger), outside(ledger, emitted), outside(fatal, emitted)}
