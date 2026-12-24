import Base
import ./model.bend as M

# Intent: every check the health checker defines runs, once, in a fixed order, and the
# names it reports are the ones the repository has recorded. run_all_checks is the single
# orchestrator of ConfigHealthChecker: each check_* method is called by it exactly once,
# unless KNOWN_INERT names it with a reason, and an allowlisted check neither runs nor
# outlives its method (non-negotiable 16: a check that is never called protects nothing).
# The calls follow a committed manifest, so splitting the class into modules cannot drop,
# repeat or reorder a check unseen. The check_name strings the class emits are exactly
# those in scripts/ci/health_check_names.txt, and every FATAL_HEALTH_CHECKS entry is one
# of them, since train.py matches the emitted name (#1355). Owned by a human; proposed
# 2026-11-23 for the large-file split programme, for review.
#
# Scope: proved of the manifest decision over facts read from live code: the check_*
# methods of ConfigHealthChecker (meta_orphan_checks.defined_check_methods), its
# self.check_* calls in source order (meta_orphan_checks.invoked_check_sequence, an AST
# walk of run_all_checks that survives a split while run_all_checks stays the one
# orchestrator), KNOWN_INERT, the committed manifest.txt beside this file, the emitted
# names (check_health_check_names.collect), the ledger and FATAL_HEALTH_CHECKS. The
# orphan and stale components are compared with meta_orphan_checks.orphan_verdict, the
# names and fatal components with check_health_check_names.violations. Repetition, order
# and unknown calls have no Python decider: the differential checks the extractor against
# planted source. Not covered: which method emits a name (per-method conservation stays
# with the check_health_check_names gate) and whether a call is conditional at run time.
# The call extraction survives a split; the emitted-name collector does not: collect()
# parses the ConfigHealthChecker class body in one file, so the split must teach it to
# read the mixin modules or this differential and that gate both go red.

def member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), member(x, t))

def spec_repeats(calls: +List<U32>) -> Bool:
  match calls:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(member(h, t), spec_repeats(t))

def spec_orphaned(+defined: +List<U32>, +inert: +List<U32>, +calls: +List<U32>) -> Bool:
  match defined:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.and(Bool.not(member(h, calls)), Bool.not(member(h, inert))), spec_orphaned(t, inert, calls))

def spec_unknown(+calls: +List<U32>, +defined: +List<U32>) -> Bool:
  match calls:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.not(member(h, defined)), spec_unknown(t, defined))

def spec_stale(+inert: +List<U32>, +defined: +List<U32>, +calls: +List<U32>) -> Bool:
  match inert:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.or(member(h, calls), Bool.not(member(h, defined))), spec_stale(t, defined, calls))

def spec_same(+a: +List<U32>, +b: +List<U32>) -> Bool:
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
          Bool.and(U32.is_eq(h, k), spec_same(t, u))

def spec_missing(+xs: +List<U32>, +ys: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(Bool.not(member(h, ys)), spec_missing(t, ys))

def spec_audit(+defined: +List<U32>, +inert: +List<U32>, +calls: +List<U32>, +manifest: +List<U32>, +emitted: +List<U32>, +ledger: +List<U32>, +fatal: +List<U32>) -> M.Verdict:
  M.Verdict{spec_repeats(calls), spec_orphaned(defined, inert, calls), spec_unknown(calls, defined), spec_stale(inert, defined, calls), Bool.not(spec_same(calls, manifest)), spec_missing(emitted, ledger), spec_missing(ledger, emitted), spec_missing(fatal, emitted)}

# One verdict component each, read off the model's audit.
def repeats_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      a

def orphaned_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      b

def unknown_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      c

def stale_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      d

def reordered_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      e

def unledgered_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      f

def unemitted_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      g

def fatal_silent_of(v: M.Verdict) -> Bool:
  match v:
    case M.Verdict{a, b, c, d, e, f, g, h}:
      h

# The model audits exactly as the intent says, on every fact set.
law model_is_spec:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {M.audit(defined, inert, calls, manifest, emitted, ledger, fatal) == spec_audit(defined, inert, calls, manifest, emitted, ledger, fatal) : M.Verdict}

# A check that run_all_checks calls twice is refused.
law no_check_runs_twice:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {repeats_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_repeats(calls) : Bool}

# A defined check that run_all_checks never calls is refused unless KNOWN_INERT names it.
law every_check_runs_or_is_allowlisted:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {orphaned_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_orphaned(defined, inert, calls) : Bool}

# A call to a check the class does not define is refused.
law only_defined_checks_run:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {unknown_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_unknown(calls, defined) : Bool}

# An allowlisted check that runs, or whose method is gone, is a stale entry and refused.
law an_allowlisted_check_neither_runs_nor_outlives_its_method:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {stale_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_stale(inert, defined, calls) : Bool}

# The calls follow the committed manifest, position by position: any other order is refused.
law calls_follow_the_manifest:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {reordered_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == Bool.not(spec_same(calls, manifest)) : Bool}

# An emitted check_name that the ledger does not record is refused.
law every_emitted_name_is_ledgered:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {unledgered_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_missing(emitted, ledger) : Bool}

# A ledgered name that no check emits is refused.
law every_ledgered_name_is_emitted:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {unemitted_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_missing(ledger, emitted) : Bool}

# A FATAL_HEALTH_CHECKS entry that no check emits is refused: it could never stop a run.
law every_fatal_name_is_emitted:
  for +defined: +List<U32>
  for +inert: +List<U32>
  for +calls: +List<U32>
  for +manifest: +List<U32>
  for +emitted: +List<U32>
  for +ledger: +List<U32>
  for +fatal: +List<U32>
  {fatal_silent_of(M.audit(defined, inert, calls, manifest, emitted, ledger, fatal)) == spec_missing(fatal, emitted) : Bool}
