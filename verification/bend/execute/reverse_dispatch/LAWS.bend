import Base
import ./model.bend as M

# Intent, stated independently of model.bend. A reverse sampler call runs the loop its
# reverse_sampling_mode names, and an unknown mode refuses rather than falling to another
# loop (non-negotiable 3; Article 7, one name one class; owner directive 2026-11-18).
# reverse_freeze_from_acceleration declares "at and above this acceleration, run
# replace_freeze_dc instead": it is read only by the modes that rewrite a coefficient after
# its first write, a non-number, a value not above 1 or a threshold no rung reaches refuses
# (non-negotiables 3 and 8), and once armed the call runs the frozen loop exactly when its
# rung reaches the threshold. A loop may skip a model call only where the step provably
# leaves the state unchanged, so a skip never changes what the arm computes (Article 1: a
# run does what its YAML declares). A clamp after data consistency never rewrites a
# measured bin the DC writer pinned, and keeps max(ceil, |y|) on the bins a blending writer
# wrote (#2310); a writer with no declared ceiling refuses rather than being bounded as a
# blend (non-negotiable 3). With reverse_integrity_check on, every DC writer is checked by
# the invariant its write promises, fitted_decay trust by its observed-discrepancy bound,
# and a writer with none refuses: a declared check is never silently passed (Article 5).
# Train equals sample: every per-call operator the sampler applies is in the training
# forward or declared inference_only, and the checkpoint selector refuses validation output
# that went through any operator not trained (owner decision 2026-11-22, P8, recorded in
# reverse_operators.py and e49d0cf0a0). Owned by a human.
#
# Scope: proved of `reverse_loop_key` and `_REVERSE_LOOPS`
# (models/diffusion/kspace_process/reverse_dispatch.py), `validate_freeze_from_acceleration`
# and `require_reachable_freeze` (models/diffusion/reverse_freeze.py), `terminal_overwrite`
# and `step_is_inert` (kspace_process/reverse_rules.py), `measured_bin_bound`
# (kspace_process/magnitude_ceiling.py), `measured_bin_invariant`
# (models/diffusion/reverse_integrity_dc.py), and `SAMPLER_OPERATORS` with
# `refuse_inference_only_for_selection` (models/diffusion/reverse_operators.py), given
# their inputs classified. The differential test (test_bend_reverse_dispatch.py) draws the
# modes from the live VALID_REVERSE_MODES, the writers from VALID_DC_METHODS plus the
# unconstrained control, none and a misspelling, and the operators from SAMPLER_OPERATORS;
# thresholds are one value per class against a ladder whose top acceleration is 32. Not
# covered: the loops themselves, the tensors any check measures, the float tolerances of
# the integrity checks, which rung a schedule decodes, and whether the training forward
# actually applies the operators the table calls trained (reverse_training.py).

def neg(a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

def and2(a: Bool, +b: Bool) -> Bool:
  match a:
    case False{}:
      False{}
    case True{}:
      b

# The loop each mode names; replace_freeze_dc_t0 is replace_freeze_dc's loop plus the
# terminal overwrite. An unregistered mode has none.
def spec_own(m: M.Mode) -> M.Loop:
  match m:
    case M.Additive{}:
      M.LAdditive{}
    case M.AdditiveNormalized{}:
      M.LAdditiveNormalized{}
    case M.ReplaceFreeze{}:
      M.LReplaceFreeze{}
    case M.ReplaceFreezeDc{}:
      M.LReplaceFreezeDc{}
    case M.ReplaceFreezeDcT0{}:
      M.LReplaceFreezeDc{}
    case M.RevealRefineDc{}:
      M.LRevealRefine{}
    case M.SingleCallDc{}:
      M.LSingleCall{}
    case M.SupportOrderedDc{}:
      M.LSupportOrdered{}
    case M.UnknownMode{}:
      M.NoLoop{}

# The modes that rewrite a coefficient after its first write, and so may freeze.
def spec_freezable(m: M.Mode) -> Bool:
  match m:
    case M.Additive{}:
      False{}
    case M.AdditiveNormalized{}:
      False{}
    case M.ReplaceFreeze{}:
      False{}
    case M.ReplaceFreezeDc{}:
      False{}
    case M.ReplaceFreezeDcT0{}:
      True{}
    case M.RevealRefineDc{}:
      True{}
    case M.SingleCallDc{}:
      False{}
    case M.SupportOrderedDc{}:
      True{}
    case M.UnknownMode{}:
      False{}

# The mode whose last unfrozen call rewrites the unobserved bins.
def spec_t0(m: M.Mode) -> Bool:
  match m:
    case M.Additive{}:
      False{}
    case M.AdditiveNormalized{}:
      False{}
    case M.ReplaceFreeze{}:
      False{}
    case M.ReplaceFreezeDc{}:
      False{}
    case M.ReplaceFreezeDcT0{}:
      True{}
    case M.RevealRefineDc{}:
      False{}
    case M.SingleCallDc{}:
      False{}
    case M.SupportOrderedDc{}:
      False{}
    case M.UnknownMode{}:
      False{}

def frozen_or_refused(b: Bool) -> M.Loop:
  match b:
    case True{}:
      M.LReplaceFreezeDc{}
    case False{}:
      M.CannotFreeze{}

# A frozen call runs replace_freeze_dc; a write-once mode cannot freeze; an unknown mode has no loop.
def spec_frozen(m: M.Mode) -> M.Loop:
  match m:
    case M.UnknownMode{}:
      M.NoLoop{}
    case M.Additive{}:
      frozen_or_refused(spec_freezable(M.Additive{}))
    case M.AdditiveNormalized{}:
      frozen_or_refused(spec_freezable(M.AdditiveNormalized{}))
    case M.ReplaceFreeze{}:
      frozen_or_refused(spec_freezable(M.ReplaceFreeze{}))
    case M.ReplaceFreezeDc{}:
      frozen_or_refused(spec_freezable(M.ReplaceFreezeDc{}))
    case M.ReplaceFreezeDcT0{}:
      frozen_or_refused(spec_freezable(M.ReplaceFreezeDcT0{}))
    case M.RevealRefineDc{}:
      frozen_or_refused(spec_freezable(M.RevealRefineDc{}))
    case M.SingleCallDc{}:
      frozen_or_refused(spec_freezable(M.SingleCallDc{}))
    case M.SupportOrderedDc{}:
      frozen_or_refused(spec_freezable(M.SupportOrderedDc{}))

def read_by(b: Bool, +f: M.Freeze) -> M.Freeze:
  match b:
    case True{}:
      f
    case False{}:
      M.FUnread{}

# An absent threshold is no threshold; a set one is refused under a write-once mode, then
# checked as a number above 1 that some rung reaches.
def spec_freeze(+m: M.Mode, t: M.Thr) -> M.Freeze:
  match t:
    case M.ThrAbsent{}:
      M.NoThreshold{}
    case M.ThrNotNumber{}:
      read_by(spec_freezable(m), M.FNotNumber{})
    case M.ThrOutOfRange{}:
      read_by(spec_freezable(m), M.FOutOfRange{})
    case M.ThrUnreachable{}:
      read_by(spec_freezable(m), M.FUnreachable{})
    case M.ThrReachable{}:
      read_by(spec_freezable(m), M.Armed{})

def by_rung(+m: M.Mode, reaches: Bool) -> M.Loop:
  match reaches:
    case True{}:
      spec_frozen(m)
    case False{}:
      spec_own(m)

def spec_dispatch(f: M.Freeze, +m: M.Mode, reaches: Bool) -> M.Run:
  match f:
    case M.NoThreshold{}:
      M.Runs{spec_own(m)}
    case M.Armed{}:
      M.Runs{by_rung(m, reaches)}
    case M.FUnread{}:
      M.Refused{M.FUnread{}}
    case M.FNotNumber{}:
      M.Refused{M.FNotNumber{}}
    case M.FOutOfRange{}:
      M.Refused{M.FOutOfRange{}}
    case M.FUnreachable{}:
      M.Refused{M.FUnreachable{}}

def spec_run(+m: M.Mode, t: M.Thr, reaches: Bool) -> M.Run:
  spec_dispatch(spec_freeze(m, t), m, reaches)

# The step leaves the state bit-identical: per-step hard DC rewrites every measured bin
# with the measurement, nothing new is revealed, and this is not the t0 terminal rewrite.
def spec_inert(hard: Bool, per_step: Bool, reveals: Bool, +m: M.Mode, frozen: Bool, last: Bool) -> Bool:
  and2(hard, and2(per_step, and2(neg(reveals), neg(and2(spec_t0(m), and2(neg(frozen), last))))))

# Writers that pin a measured bin (hard writes y, whitened_guard y + delta with |delta| <= 3 sigma)
# need no ceiling there; every blend keeps max(ceil, |y|); anything else declares none.
def spec_ceiling(w: M.Writer) -> M.Bound:
  match w:
    case M.WHard{}:
      M.Unbounded{}
    case M.WWhitenedGuard{}:
      M.Unbounded{}
    case M.WSoft{}:
      M.MaxCeilMeasured{}
    case M.WNoiseAdjusted{}:
      M.MaxCeilMeasured{}
    case M.WAdaptive{}:
      M.MaxCeilMeasured{}
    case M.WKanAdaptive{}:
      M.MaxCeilMeasured{}
    case M.WTargetAware{}:
      M.MaxCeilMeasured{}
    case M.WNoiseAdaptive{}:
      M.MaxCeilMeasured{}
    case M.WWienerGain{}:
      M.MaxCeilMeasured{}
    case M.WUnconstrained{}:
      M.MaxCeilMeasured{}
    case M.WNone{}:
      M.NoBound{}
    case M.WUnknown{}:
      M.NoBound{}

# The invariant each writer's write promises on the measured bins.
def spec_promise(w: M.Writer) -> M.Inv:
  match w:
    case M.WHard{}:
      M.ObservedPinned{}
    case M.WWhitenedGuard{}:
      M.GuardDisc{}
    case M.WWienerGain{}:
      M.WienerGainInv{}
    case M.WSoft{}:
      M.MeasuredCeiling{}
    case M.WNoiseAdjusted{}:
      M.MeasuredCeiling{}
    case M.WAdaptive{}:
      M.MeasuredCeiling{}
    case M.WKanAdaptive{}:
      M.MeasuredCeiling{}
    case M.WTargetAware{}:
      M.MeasuredCeiling{}
    case M.WNoiseAdaptive{}:
      M.MeasuredCeiling{}
    case M.WUnconstrained{}:
      M.MeasuredCeiling{}
    case M.WNone{}:
      M.NoInvariant{}
    case M.WUnknown{}:
      M.NoInvariant{}

def checked(i: M.Inv) -> Bool:
  match i:
    case M.ObservedPinned{}:
      True{}
    case M.GuardDisc{}:
      True{}
    case M.WienerGainInv{}:
      True{}
    case M.MeasuredCeiling{}:
      True{}
    case M.ObservedDiscrepancy{}:
      True{}
    case M.NoInvariant{}:
      False{}

# Fitted trust replaces the writer's promise by the trust's own discrepancy bound; a writer
# without a promise still refuses.
def discrepancy_if(b: Bool) -> M.Inv:
  match b:
    case True{}:
      M.ObservedDiscrepancy{}
    case False{}:
      M.NoInvariant{}

def spec_invariant(w: M.Writer, fitted: Bool) -> M.Inv:
  match fitted:
    case False{}:
      spec_promise(w)
    case True{}:
      discrepancy_if(checked(spec_promise(w)))

# A writer the arm can declare: every one but the disabled writer and an unknown name.
def spec_declared_writer(w: M.Writer) -> Bool:
  match w:
    case M.WHard{}:
      True{}
    case M.WWhitenedGuard{}:
      True{}
    case M.WWienerGain{}:
      True{}
    case M.WSoft{}:
      True{}
    case M.WNoiseAdjusted{}:
      True{}
    case M.WAdaptive{}:
      True{}
    case M.WKanAdaptive{}:
      True{}
    case M.WTargetAware{}:
      True{}
    case M.WNoiseAdaptive{}:
      True{}
    case M.WUnconstrained{}:
      True{}
    case M.WNone{}:
      False{}
    case M.WUnknown{}:
      False{}

# Step noise is the one operator the training host switches off; every other is trained.
def spec_placement(o: M.Op) -> M.Place:
  match o:
    case M.DataConsistency{}:
      M.Train{}
    case M.DecayEnvelope{}:
      M.Train{}
    case M.Projection{}:
      M.Train{}
    case M.FittedTrust{}:
      M.Train{}
    case M.StepNoise{}:
      M.InferenceOnly{}
    case M.UnknownOp{}:
      M.Undeclared{}

def spec_untrained(p: M.Place) -> Bool:
  match p:
    case M.Train{}:
      False{}
    case M.InferenceOnly{}:
      True{}
    case M.Undeclared{}:
      True{}

# Refinement: the model runs or refuses exactly as the intent says, for every mode,
# threshold class and rung.
law model_is_spec:
  for +m: M.Mode
  for t: M.Thr
  for r: Bool
  {M.run(m, t, r) == spec_run(m, t, r) : M.Run}

# Non-negotiable 3, Article 7: with no threshold, each mode runs the loop it names; an
# unknown mode runs none.
law each_mode_runs_one_loop:
  for +m: M.Mode
  {M.run(m, M.ThrAbsent{}, False{}) == M.Runs{spec_own(m)} : M.Run}

# Only a mode that rewrites its estimates has a frozen call, and it is replace_freeze_dc.
law frozen_loop_only_for_freezable:
  for +m: M.Mode
  {M.loop(m, True{}) == spec_frozen(m) : M.Loop}

# Non-negotiables 3 and 8: a threshold is unread under a write-once mode, and a non-number,
# a value not above 1 or an unreachable one refuses.
law freeze_threshold_refuses_misuse:
  for +m: M.Mode
  for t: M.Thr
  {M.freeze(m, t) == spec_freeze(m, t) : M.Freeze}

# Article 1: an armed threshold freezes exactly the calls whose rung reaches it.
law armed_freeze_follows_the_rung:
  for +m: M.Mode
  for r: Bool
  {M.run(m, M.ThrReachable{}, r) == spec_run(m, M.ThrReachable{}, r) : M.Run}

# Article 1: a model call is skipped only where the step leaves the state unchanged.
law inert_skip_gate:
  for hard: Bool
  for per_step: Bool
  for reveals: Bool
  for +m: M.Mode
  for frozen: Bool
  for last: Bool
  {M.inert(hard, per_step, reveals, m, frozen, last) == spec_inert(hard, per_step, reveals, m, frozen, last) : Bool}

# #2310 and non-negotiable 3: no clamp rewrites a pinned measured bin, every blend keeps
# max(ceil, |y|), and an undeclared writer refuses.
law measured_ceiling_per_dc_method:
  for w: M.Writer
  {M.ceiling(w) == spec_ceiling(w) : M.Bound}

# Article 5: under reverse_integrity_check every declarable DC writer, with or without
# fitted trust, is checked by some invariant; the others refuse.
law integrity_pins_every_dc_method:
  for +w: M.Writer
  for f: Bool
  {checked(M.invariant(w, f)) == spec_declared_writer(w) : Bool}

# Article 5: the invariant checked is the one the writer's write, or the fitted trust, promises.
law invariant_follows_writer:
  for w: M.Writer
  for f: Bool
  {M.invariant(w, f) == spec_invariant(w, f) : M.Inv}

# Owner decision 2026-11-22 (P8): every sampler operator is trained or declared
# inference_only, and an undeclared one has no placement.
law sampled_operator_is_trained_or_inference_only:
  for o: M.Op
  {M.placement(o) == spec_placement(o) : M.Place}

# Owner decision 2026-11-22 (P8): the selector refuses output through any operator the
# training forward does not apply.
law selector_refuses_untrained_operators:
  for o: M.Op
  {M.refuses(o) == spec_untrained(spec_placement(o)) : Bool}
