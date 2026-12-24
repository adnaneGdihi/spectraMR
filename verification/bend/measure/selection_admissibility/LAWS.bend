import Base
import ./model.bend as M

# Intent, stated independently of model.bend. A checkpoint is selected only on what was
# measured: every declared guard term gets a verdict and silence is never a pass
# (constitution Article 5, adopted 2026-11-20). A guard key the rule requires and that is
# missing raises rather than being skipped (non-negotiable 3); a non-finite guard value,
# SNR or power ratio, fails the guard and makes the pass unselectable instead of reading
# as a clean pass; a finite value above its limit trips the guard; a ring whose finite
# target SNR is below SNR_GUARD_MIN is not guarded, whatever its ratio (#4080, the code
# half of sprint plan P7, items V2 and V3). The guard reads every guard term of every
# guard rung. A ring-fidelity composite is stamped only when every ring it names is
# present, and a rule whose error column is absent refuses (#4080 V2). Guard rungs that
# nothing reads are refused when the arm authored them or they are not the default, and a
# guarded rule's rungs must be cascade rungs with their metrics declared (Article 6: a
# default fires only when nothing is declared). A cascade mean is stamped `_mean` only
# when every rung carries the metric, and `_mean_partial` otherwise (2a0c654bee, Article
# 5). The P7 sprint brief these laws were first drafted against
# (plans/kspace-m4raw-laws-for-signoff.md, cited by e26b563360) is not in the repository;
# the citations above are what can be found. Owned by a human.
#
# Scope: proved of the decision models of `apply_selection_rule` with its guard excess
# (src/spectramr/infrastructure/training/strategies/selection_rules.py),
# `ConfigHealthChecker.check_selection_rule_metrics_declared`
# (infrastructure/validation/config_health/checkpoint_selection.py) and `_stamp_accel_mean`
# and `_stamp_zf_normalised_mean` (infrastructure/training/strategies/diffusion/
# cascade_stamps.py), over classified inputs. The differential supplies from live code the
# classification of every metric value (missing, non-finite, within, over), each rung
# level, and whether the rule's metrics are declared. Not covered: the float values
# themselves, the limits and SNR_GUARD_MIN as numbers, the composite's value, monitor
# coverage (`_apply_monitor_coverage`, P7 V1) and the sharded validation cap (V6).

# The lattice the guard terms join in: Raised above Unmeasurable above Exceeds above Clean.
def spec_join(a: M.Ex, b: M.Ex) -> M.Ex:
  match a:
    case M.Raised{}:
      M.Raised{}
    case M.Unmeasurable{}:
      match b:
        case M.Raised{}:
          M.Raised{}
        case M.Unmeasurable{}:
          M.Unmeasurable{}
        case M.Exceeds{}:
          M.Unmeasurable{}
        case M.Clean{}:
          M.Unmeasurable{}
    case M.Exceeds{}:
      match b:
        case M.Raised{}:
          M.Raised{}
        case M.Unmeasurable{}:
          M.Unmeasurable{}
        case M.Exceeds{}:
          M.Exceeds{}
        case M.Clean{}:
          M.Exceeds{}
    case M.Clean{}:
      b

# A guard term: missing raises, non-finite is unmeasurable, over its limit exceeds.
def spec_excess(t: M.Term) -> M.Ex:
  match t:
    case M.Missing{}:
      M.Raised{}
    case M.NonFinite{}:
      M.Unmeasurable{}
    case M.Within{}:
      M.Clean{}
    case M.Over{}:
      M.Exceeds{}

# A ring: either key missing raises; a non-finite SNR fails; a low finite SNR is unguarded.
def spec_ring_of(g: M.Ring) -> M.Ex:
  match g:
    case M.Ring{s, r}:
      match s:
        case M.SnrMissing{}:
          M.Raised{}
        case M.SnrNonFinite{}:
          match r:
            case M.Missing{}:
              M.Raised{}
            case M.NonFinite{}:
              M.Unmeasurable{}
            case M.Within{}:
              M.Unmeasurable{}
            case M.Over{}:
              M.Unmeasurable{}
        case M.Below{}:
          match r:
            case M.Missing{}:
              M.Raised{}
            case M.NonFinite{}:
              M.Clean{}
            case M.Within{}:
              M.Clean{}
            case M.Over{}:
              M.Clean{}
        case M.Guarded{}:
          spec_excess(r)

# A rung joins fabrication, NSE and all three rings.
def spec_rung(+g: M.Rung) -> M.Ex:
  match g:
    case M.Rung{+f, +n, +a, +b, +c}:
      spec_join(spec_excess(f), spec_join(spec_excess(n), spec_join(spec_ring_of(a), spec_join(spec_ring_of(b), spec_ring_of(c)))))

# The guard excess joins every guard rung.
def spec_total(+rs: +List<M.Rung>) -> M.Ex:
  match rs:
    case Nil{}:
      M.Clean{}
    case Con{+h, +t}:
      spec_join(spec_rung(h), spec_total(t))

# A raised guard refuses; an unmeasurable one makes the composite infinite (unselectable).
def spec_composite(e: M.Ex) -> M.Out:
  match e:
    case M.Raised{}:
      M.Refused{}
    case M.Unmeasurable{}:
      M.Stamped{M.Infinite{}, True{}}
    case M.Exceeds{}:
      M.Stamped{M.Finite{}, True{}}
    case M.Clean{}:
      M.Stamped{M.Finite{}, False{}}

# The guard columns without a composite.
def spec_without_composite(e: M.Ex) -> M.Out:
  match e:
    case M.Raised{}:
      M.Refused{}
    case M.Unmeasurable{}:
      M.Stamped{M.NoComposite{}, True{}}
    case M.Exceeds{}:
      M.Stamped{M.NoComposite{}, True{}}
    case M.Clean{}:
      M.Stamped{M.NoComposite{}, False{}}

# Both rings: the composite; one ring: no composite; none: refused.
def spec_ring_rule(m1: Bool, m2: Bool, e: M.Ex) -> M.Out:
  match m1:
    case True{}:
      match m2:
        case True{}:
          spec_composite(e)
        case False{}:
          spec_without_composite(e)
    case False{}:
      match m2:
        case True{}:
          spec_without_composite(e)
        case False{}:
          M.Refused{}

def spec_apply(r: M.Rule, +rs: +List<M.Rung>) -> M.Out:
  match r:
    case M.NoRule{}:
      M.Nothing{}
    case M.RingFidelity{m1, m2}:
      spec_ring_rule(m1, m2, spec_total(rs))
    case M.HfenVsZf{p}:
      match p:
        case True{}:
          spec_composite(spec_total(rs))
        case False{}:
          M.Refused{}

def spec_has_composite(o: M.Out) -> Bool:
  match o:
    case M.Nothing{}:
      False{}
    case M.Refused{}:
      False{}
    case M.Stamped{c, _}:
      match c:
        case M.NoComposite{}:
          False{}
        case M.Infinite{}:
          True{}
        case M.Finite{}:
          True{}

def spec_raises(e: M.Ex) -> Bool:
  match e:
    case M.Raised{}:
      True{}
    case M.Unmeasurable{}:
      False{}
    case M.Exceeds{}:
      False{}
    case M.Clean{}:
      False{}

def spec_member(+x: U32, xs: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(U32.is_eq(x, h), spec_member(x, t))

# Every guard rung is a cascade rung.
def spec_within(xs: +List<U32>, +ys: +List<U32>) -> Bool:
  match xs:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      Bool.and(spec_member(h, ys), spec_within(t, ys))

def spec_clear(b: Bool) -> M.Verdict:
  match b:
    case True{}:
      M.Clear{}
    case False{}:
      M.Refuse{}

def spec_some(ps: +List<Bool>) -> Bool:
  match ps:
    case Nil{}:
      False{}
    case Con{+h, +t}:
      Bool.or(h, spec_some(t))

def spec_every(ps: +List<Bool>) -> Bool:
  match ps:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      Bool.and(h, spec_every(t))

# No rung carries the metric: nothing; every rung and the cascade complete: `_mean`; else `_mean_partial`.
def spec_stamp(some: Bool, full: Bool) -> M.Stamp:
  match some:
    case False{}:
      M.NoStamp{}
    case True{}:
      match full:
        case True{}:
          M.Mean{}
        case False{}:
          M.Partial{}

# Refinement: the rule model stamps what the intent describes.
law model_is_spec:
  for +r: M.Rule
  for +rs: +List<M.Rung>
  {M.apply(r, rs) == spec_apply(r, rs) : M.Out}

# Missing raises, non-finite is unmeasurable, within passes, over exceeds (Article 5).
law guard_term_lattice:
  {[M.excess(M.Missing{}), M.excess(M.NonFinite{}), M.excess(M.Within{}), M.excess(M.Over{})] == [M.Raised{}, M.Unmeasurable{}, M.Clean{}, M.Exceeds{}] : List<M.Ex>}

# A missing ring ratio raises at any SNR, and a missing SNR raises at any ratio (#4080 V3, non-negotiable 3).
law missing_ring_input_raises:
  for s: M.Snr
  for r: M.Term
  {[M.ring_excess(M.Ring{s, M.Missing{}}), M.ring_excess(M.Ring{M.SnrMissing{}, r})] == [M.Raised{}, M.Raised{}] : List<M.Ex>}

# A non-finite ring SNR fails the guard whatever the ratio (#4080 V3).
law nonfinite_snr_fails_the_guard:
  {[M.ring_excess(M.Ring{M.SnrNonFinite{}, M.NonFinite{}}), M.ring_excess(M.Ring{M.SnrNonFinite{}, M.Within{}}), M.ring_excess(M.Ring{M.SnrNonFinite{}, M.Over{}})] == [M.Unmeasurable{}, M.Unmeasurable{}, M.Unmeasurable{}] : List<M.Ex>}

# A non-finite power ratio on a guarded ring fails the guard (#4080 V3).
law nonfinite_ratio_fails_the_guard:
  {M.ring_excess(M.Ring{M.Guarded{}, M.NonFinite{}}) == M.Unmeasurable{} : M.Ex}

# On a guarded ring the ratio decides: over its limit exceeds, within it passes.
law guarded_ring_is_the_hinge:
  {[M.ring_excess(M.Ring{M.Guarded{}, M.Over{}}), M.ring_excess(M.Ring{M.Guarded{}, M.Within{}})] == [M.Exceeds{}, M.Clean{}] : List<M.Ex>}

# A ring whose finite SNR is below SNR_GUARD_MIN is unguarded, whatever its ratio (#4080 V3).
law snr_below_threshold_is_unguarded:
  {[M.ring_excess(M.Ring{M.Below{}, M.Over{}}), M.ring_excess(M.Ring{M.Below{}, M.NonFinite{}}), M.ring_excess(M.Ring{M.Below{}, M.Within{}})] == [M.Clean{}, M.Clean{}, M.Clean{}] : List<M.Ex>}

# A rung's excess reads fabrication, NSE and every ring.
law rung_reads_every_guard:
  for +g: M.Rung
  {M.rung_excess(g) == spec_rung(g) : M.Ex}

# The guard excess reads every guard rung.
law excess_reads_every_rung:
  for +rs: +List<M.Rung>
  {M.total(rs) == spec_total(rs) : M.Ex}

# A raised guard refuses, and an unmeasurable one is an infinite composite: never selectable.
law failed_guard_is_unselectable:
  {[M.composite(M.Raised{}), M.composite(M.Unmeasurable{})] == [M.Refused{}, M.Stamped{M.Infinite{}, True{}}] : List<M.Out>}

# A ring composite is stamped exactly when both rings are present and nothing raised (#4080 V2).
law ring_composite_needs_every_ring:
  for +m1: Bool
  for +m2: Bool
  for +rs: +List<M.Rung>
  {spec_has_composite(M.ring_rule(m1, m2, M.total(rs))) == Bool.and(Bool.and(m1, m2), Bool.not(spec_raises(spec_total(rs)))) : Bool}

# A rule with no ring column, or no HFEN-vs-ZF column, refuses (#4080 V2, non-negotiable 3).
law absent_error_column_refused:
  for +rs: +List<M.Rung>
  {[M.apply(M.RingFidelity{False{}, False{}}, rs), M.apply(M.HfenVsZf{False{}}, rs)] == [M.Refused{}, M.Refused{}] : List<M.Out>}

# A guarded rule is admitted exactly when its guard rungs are cascade rungs and its metrics are declared.
law guard_rungs_within_the_ladder:
  for authored: Bool
  for +rungs: +List<U32>
  for +ladder: +List<U32>
  for +declared: Bool
  {M.guard_check(False{}, authored, rungs, ladder, declared) == spec_clear(Bool.and(spec_within(rungs, ladder), declared)) : M.Verdict}

# Guard rungs nothing reads are refused when authored, or when not the default [8x] (Article 6).
law unread_guard_rungs_refused:
  for +ladder: +List<U32>
  for +declared: Bool
  for rungs: +List<U32>
  {[M.guard_check(True{}, True{}, rungs, ladder, declared), M.guard_check(True{}, False{}, [16000], ladder, declared)] == [M.Refuse{}, M.Refuse{}] : List<M.Verdict>}

# The zero-filled-normalised mean is `_mean` only when every rung carries its ratio (Article 5).
law zf_mean_needs_every_rung:
  for +complete: Bool
  for +ps: +List<Bool>
  {M.zf_mean(complete, ps) == spec_stamp(spec_some(ps), Bool.and(complete, spec_every(ps))) : M.Stamp}

# The acceleration mean is `_mean` only when every rung carries the metric (2a0c654bee, Article 5).
law accel_mean_needs_every_rung:
  for +complete: Bool
  for +ps: +List<Bool>
  {M.accel_mean(complete, ps) == spec_stamp(spec_some(ps), Bool.and(complete, spec_every(ps))) : M.Stamp}
