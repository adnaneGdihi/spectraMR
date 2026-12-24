import Base
import ./model.bend as M

# Intent. An arm's declared data-consistency method is the layer the k-space generator
# builds, in the noise basis its declared sigma source names, or the build refuses
# (data contract I4; non-negotiable 3; constitution Article 6). Nothing declared on any
# surface is the only case the schema default fires; use_dc: false or a "no DC" spelling
# builds no layer (settled definition 2); an unknown method, a blend with no declared log
# state, a non-hard method on a backbone that owns DC, a whitened guard without a
# supplied sigma, a radius or linear k-space, and a wiener_learnable_beta the built layer
# cannot read all refuse rather than substitute or drop. A method runs only on the kind of
# forward process it measures: a grid method on the Cartesian grid, the off-grid method
# (nufft_sample) on a process that acquires off the grid, and the other pairing refuses
# rather than pinning bins no sample measures or enforcing samples that were never taken
# (non-negotiable 3; dc_partition_defect). Owned by a human.
#
# Scope: proved of `dc_layer_plan` (infrastructure/physics/dc_plan.py) over
# `resolve_effective_dc`'s answer (infrastructure/physics/dc_settings.py) on the RESOLVED
# generator kwargs, composed as `dc_plan_from_kwargs`, which
# `KSpaceColdDiffusionGenerator.__init__` calls, and on the settings-shaped input the
# audit, the reverse override and predict pass it (physics.data_consistency as a
# settings object or a raw mapping, over model_kwargs): each key the block carries wins;
# use_dc and dc_method fall back to model_kwargs, then the schema default, when it omits
# them. The differential (tests/verification/bend/test_bend_dc_selection.py) enumerates
# every classified input, on each settings shape too (over a model_kwargs that disagrees
# with the block), and on a grid and an off-grid process (`off_grid`, which the generator
# reads from the process's `degrades_off_grid`),
# at the live schema default (DEFAULT_DC_METHOD) against the live VALID_DC_METHODS,
# OFF_GRID_DC_METHODS, NOISE_SIGMA_SOURCES and DISABLED_DC_SPELLINGS, and replays 20
# kspace_filling arms (5 named, 15 seeded) and the off-grid arms through
# `resolve_generator_kwargs` and the PLAN fact extractor, which reads `degrades_off_grid`
# from the arm's registered forward process.
# NOT covered: the layer constructors (`build_dc_layer`'s table and each layer's own
# checks), the `wiener_floor` refusals (a floor outside VALID_WIENER_FLOORS, or declared
# under a method other than wiener_gain), and every float knob (dc_weight, noise levels,
# the guard radius's value and range).

def spec_gate(s: M.Src, +p: M.Plan) -> M.Plan:
  match s:
    case M.BadSrc{}:
      M.BadSource{}
    case M.Estimate{}:
      p
    case M.Committed{}:
      p
    case M.Whitened{}:
      p

def spec_if(b: Bool, +x: M.Plan, +y: M.Plan) -> M.Plan:
  match b:
    case True{}:
      x
    case False{}:
      y

def spec_off(p: M.Plan) -> Bool:
  match p:
    case M.Off{}:
      True{}
    case M.Builds{+m, +b}:
      False{}
    case M.ByBackbone{}:
      False{}
    case M.BadSource{}:
      False{}
    case M.BadMethod{}:
      False{}
    case M.NeedsLogState{}:
      False{}
    case M.NotHard{}:
      False{}
    case M.GuardNoSigma{}:
      False{}
    case M.GuardNoRadius{}:
      False{}
    case M.GuardLogged{}:
      False{}
    case M.NoTarget{}:
      False{}
    case M.BetaNotBool{}:
      False{}
    case M.BetaUnread{}:
      False{}
    case M.OffGridOnGrid{}:
      False{}
    case M.GridOnOffGrid{}:
      False{}

def spec_off_unless_bad(s: M.Src, +p: M.Plan) -> Bool:
  match s:
    case M.BadSrc{}:
      match p:
        case M.BadSource{}:
          True{}
        case M.Off{}:
          False{}
        case M.Builds{+m, +b}:
          False{}
        case M.ByBackbone{}:
          False{}
        case M.BadMethod{}:
          False{}
        case M.NeedsLogState{}:
          False{}
        case M.NotHard{}:
          False{}
        case M.GuardNoSigma{}:
          False{}
        case M.GuardNoRadius{}:
          False{}
        case M.GuardLogged{}:
          False{}
        case M.NoTarget{}:
          False{}
        case M.BetaNotBool{}:
          False{}
        case M.BetaUnread{}:
          False{}
        case M.OffGridOnGrid{}:
          False{}
        case M.GridOnOffGrid{}:
          False{}
    case M.Estimate{}:
      spec_off(p)
    case M.Committed{}:
      spec_off(p)
    case M.Whitened{}:
      spec_off(p)

def spec_linear_guard(lg: M.Log, +b: M.Basis) -> M.Plan:
  match lg:
    case M.Linear{}:
      M.Builds{M.Guard{}, b}
    case M.Logged{}:
      M.GuardLogged{}
    case M.LogUnset{}:
      M.NeedsLogState{}

# The guard's basis is the one its sigma source names; a source that supplies none refuses.
def spec_guard(s: M.Src, +rad: Bool, +lg: M.Log) -> M.Plan:
  match s:
    case M.Committed{}:
      spec_if(rad, spec_linear_guard(lg, M.CommittedBasis{}), M.GuardNoRadius{})
    case M.Whitened{}:
      spec_if(rad, spec_linear_guard(lg, M.IdentityBasis{}), M.GuardNoRadius{})
    case M.Estimate{}:
      M.GuardNoSigma{}
    case M.BadSrc{}:
      M.GuardNoSigma{}

# A method that blends on linear k-space needs the log state declared.
def spec_log_first(lg: M.Log, +p: M.Plan) -> M.Plan:
  match lg:
    case M.LogUnset{}:
      M.NeedsLogState{}
    case M.Linear{}:
      p
    case M.Logged{}:
      p

# A method runs only on the kind of process it measures (`mog`: it is the off-grid method;
# `og`: the process acquires off the grid); the other pairing refuses.
def spec_part(mog: Bool, og: Bool, +p: M.Plan) -> M.Plan:
  match mog:
    case True{}:
      spec_if(og, p, M.OffGridOnGrid{})
    case False{}:
      spec_if(og, M.GridOnOffGrid{}, p)

# A method that blends on linear k-space needs the log state declared; hard does not.
def spec_blend(lg: M.Log, +mog: Bool, +og: Bool, +own: Bool, +p: M.Plan) -> M.Plan:
  match lg:
    case M.LogUnset{}:
      M.NeedsLogState{}
    case M.Linear{}:
      spec_part(mog, og, spec_if(own, M.NotHard{}, p))
    case M.Logged{}:
      spec_part(mog, og, spec_if(own, M.NotHard{}, p))

# wiener_learnable_beta: absent changes nothing; a bool is read only by wiener_gain
# (`reads` says whether this method is it); anything else refuses.
def spec_knob(wb: M.WBeta, +reads: Bool, +p: M.Plan) -> M.Plan:
  match wb:
    case M.WbAbsent{}:
      p
    case M.WbBool{}:
      spec_if(reads, p, M.BetaUnread{})
    case M.WbBad{}:
      M.BetaNotBool{}

def spec_method(m: M.Method, +own: Bool, +lg: M.Log, +s: M.Src, +rad: Bool, +tgt: Bool, +wb: M.WBeta, +og: Bool) -> M.Plan:
  match m:
    case M.Unknown{}:
      M.BadMethod{}
    case M.Hard{}:
      spec_part(False{}, og, spec_if(own, M.ByBackbone{}, spec_knob(wb, False{}, M.Builds{M.Hard{}, M.NoBasis{}})))
    case M.Soft{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, False{}, M.Builds{M.Soft{}, M.NoBasis{}}))
    case M.NoiseAdjusted{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, False{}, M.Builds{M.NoiseAdjusted{}, M.NoBasis{}}))
    case M.Adaptive{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, False{}, M.Builds{M.Adaptive{}, M.NoBasis{}}))
    case M.KanAdaptive{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, False{}, M.Builds{M.KanAdaptive{}, M.NoBasis{}}))
    case M.NoiseAdaptive{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, False{}, M.Builds{M.NoiseAdaptive{}, M.NoBasis{}}))
    case M.WienerGain{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, True{}, M.Builds{M.WienerGain{}, M.NoBasis{}}))
    case M.TargetAware{}:
      spec_blend(lg, False{}, og, own, spec_knob(wb, False{}, spec_if(tgt, M.Builds{M.TargetAware{}, M.NoBasis{}}, M.NoTarget{})))
    case M.NufftSample{}:
      spec_blend(lg, True{}, og, own, spec_knob(wb, False{}, M.Builds{M.NufftSample{}, M.NoBasis{}}))
    case M.Guard{}:
      match lg:
        case M.LogUnset{}:
          M.NeedsLogState{}
        case M.Linear{}:
          spec_part(False{}, og, spec_if(own, M.NotHard{}, spec_knob(wb, False{}, spec_guard(s, rad, M.Linear{}))))
        case M.Logged{}:
          spec_part(False{}, og, spec_if(own, M.NotHard{}, spec_knob(wb, False{}, spec_guard(s, rad, M.Logged{}))))

def spec_decl(d: M.Decl, +dflt: M.Method, +own: Bool, +lg: M.Log, +s: M.Src, +rad: Bool, +tgt: Bool, +wb: M.WBeta, +og: Bool) -> M.Plan:
  match d:
    case M.Declared{+m}:
      spec_method(m, own, lg, s, rad, tgt, wb, og)
    case M.Undeclared{}:
      spec_method(dflt, own, lg, s, rad, tgt, wb, og)
    case M.NoDc{}:
      M.Off{}

# The whole policy: an illegal source refuses first, then off, then the declared method
# (the schema default only when nothing is declared).
def spec_plan(s: M.Src, +on: Bool, +d: M.Decl, +dflt: M.Method, +own: Bool, +lg: M.Log, +rad: Bool, +tgt: Bool, +wb: M.WBeta, +og: Bool) -> M.Plan:
  match s:
    case M.BadSrc{}:
      M.BadSource{}
    case M.Estimate{}:
      spec_if(on, spec_decl(d, dflt, own, lg, M.Estimate{}, rad, tgt, wb, og), M.Off{})
    case M.Committed{}:
      spec_if(on, spec_decl(d, dflt, own, lg, M.Committed{}, rad, tgt, wb, og), M.Off{})
    case M.Whitened{}:
      spec_if(on, spec_decl(d, dflt, own, lg, M.Whitened{}, rad, tgt, wb, og), M.Off{})

# The model is the policy, on every input.
law model_is_spec:
  for s: M.Src
  for on: Bool
  for d: M.Decl
  for dflt: M.Method
  for own: Bool
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  for og: Bool
  {M.plan(s, on, d, dflt, own, lg, rad, tgt, wb, og) == spec_plan(s, on, d, dflt, own, lg, rad, tgt, wb, og) : M.Plan}

# use_dc: false, or a "no DC" spelling under use_dc: true, builds no layer (settled
# definition 2: declared off, judged no further); only an illegal noise source refuses first.
law disabled_builds_nothing:
  for s: M.Src
  for on: Bool
  for d: M.Decl
  for dflt: M.Method
  for own: Bool
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  for og: Bool
  {Bool.and(spec_off_unless_bad(s, M.plan(s, False{}, d, dflt, own, lg, rad, tgt, wb, og)), spec_off_unless_bad(s, M.plan(s, on, M.NoDc{}, dflt, own, lg, rad, tgt, wb, og))) == True{} : Bool}

# A declared method outside VALID_DC_METHODS and OFF_GRID_DC_METHODS refuses; it never
# falls through to a default.
law unknown_method_refused:
  for s: M.Src
  for dflt: M.Method
  for own: Bool
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  for og: Bool
  {M.plan(s, True{}, M.Declared{M.Unknown{}}, dflt, own, lg, rad, tgt, wb, og) == spec_gate(s, M.BadMethod{}) : M.Plan}

# On a backbone without its own DC, given linear k-space, a radius and a target width,
# the declared method is the layer built, whatever the schema default is, on the kind of
# process it measures; on the other kind it refuses (the two laws below name each side).
law declared_method_is_built:
  for s: M.Src
  for m: M.Method
  for dflt: M.Method
  for og: Bool
  {M.plan(s, True{}, M.Declared{m}, dflt, False{}, M.Linear{}, True{}, True{}, M.WbAbsent{}, og) == spec_gate(s, spec_method(m, False{}, M.Linear{}, s, True{}, True{}, M.WbAbsent{}, og)) : M.Plan}

# The default fires only when nothing is declared: an undeclared method plans as the
# declared default, and a declared method plans the same under any other default.
law default_only_when_undeclared:
  for s: M.Src
  for on: Bool
  for dflt: M.Method
  for other: M.Method
  for own: Bool
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  for og: Bool
  {M.plan(s, on, M.Undeclared{}, dflt, own, lg, rad, tgt, wb, og) == M.plan(s, on, M.Declared{dflt}, other, own, lg, rad, tgt, wb, og) : M.Plan}

# A backbone that runs its own hard DC admits only hard (it builds no second layer) and
# refuses every other method.
law backbone_owner_admits_only_hard:
  for s: M.Src
  for m: M.Method
  for dflt: M.Method
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  for og: Bool
  {M.plan(s, True{}, M.Declared{m}, dflt, True{}, lg, rad, tgt, wb, og) == spec_gate(s, spec_method(m, True{}, lg, s, rad, tgt, wb, og)) : M.Plan}

# A method that blends on linear k-space refuses when the log state was never declared.
law blend_needs_log_state:
  for s: M.Src
  for m: M.Method
  for dflt: M.Method
  for own: Bool
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  for og: Bool
  {M.plan(s, True{}, M.Declared{m}, dflt, own, M.LogUnset{}, rad, tgt, wb, og) == spec_gate(s, spec_method(m, own, M.LogUnset{}, s, rad, tgt, wb, og)) : M.Plan}

# The whitened guard clamps in the basis its source names: committed -> committed,
# whitened -> identity.
law guard_basis_follows_source:
  for s: M.Src
  for dflt: M.Method
  for tgt: Bool
  {M.plan(s, True{}, M.Declared{M.Guard{}}, dflt, False{}, M.Linear{}, True{}, tgt, M.WbAbsent{}, False{}) == spec_gate(s, spec_guard(s, True{}, M.Linear{})) : M.Plan}

# The guard refuses a source that supplies no per-sample sigma (estimate).
law guard_needs_supplied_sigma:
  for dflt: M.Method
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  {M.plan(M.Estimate{}, True{}, M.Declared{M.Guard{}}, dflt, False{}, lg, rad, tgt, M.WbAbsent{}, False{}) == spec_method(M.Guard{}, False{}, lg, M.Estimate{}, rad, tgt, M.WbAbsent{}, False{}) : M.Plan}

# The guard refuses log-compressed k-space.
law guard_refuses_log:
  for s: M.Src
  for dflt: M.Method
  for tgt: Bool
  {M.plan(s, True{}, M.Declared{M.Guard{}}, dflt, False{}, M.Logged{}, True{}, tgt, M.WbAbsent{}, False{}) == spec_gate(s, spec_guard(s, True{}, M.Logged{})) : M.Plan}

# wiener_learnable_beta is read only by wiener_gain and only as a bool: declared under
# any other method, or as anything but a bool, it refuses rather than being dropped.
law wiener_trust_knob_needs_wiener:
  for s: M.Src
  for m: M.Method
  for dflt: M.Method
  for wb: M.WBeta
  for og: Bool
  {M.plan(s, True{}, M.Declared{m}, dflt, False{}, M.Linear{}, True{}, True{}, wb, og) == spec_gate(s, spec_method(m, False{}, M.Linear{}, s, True{}, True{}, wb, og)) : M.Plan}

# nufft_sample, on a process that acquires off the grid, is the layer built and has no noise
# basis, whatever the sigma source names (the grid guard's source-to-basis rule is not its own).
law off_grid_method_is_built:
  for s: M.Src
  for dflt: M.Method
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  {M.plan(s, True{}, M.Declared{M.NufftSample{}}, dflt, False{}, lg, rad, tgt, M.WbAbsent{}, True{}) == spec_gate(s, spec_log_first(lg, M.Builds{M.NufftSample{}, M.NoBasis{}})) : M.Plan}

# nufft_sample on a process that acquires on the grid refuses: it enforces samples that
# process never took (it needs the log state first, as every blend does).
law off_grid_method_refused_on_grid:
  for s: M.Src
  for dflt: M.Method
  for own: Bool
  for lg: M.Log
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  {M.plan(s, True{}, M.Declared{M.NufftSample{}}, dflt, own, lg, rad, tgt, wb, False{}) == spec_gate(s, spec_log_first(lg, M.OffGridOnGrid{})) : M.Plan}

# On a process that acquires off the grid every grid method refuses, hard included: no
# Cartesian bin is a measurement there. Only nufft_sample (and an unknown method's refusal)
# survives, and it reaches its own checks.
law grid_method_refused_off_grid:
  for s: M.Src
  for m: M.Method
  for dflt: M.Method
  for lg: M.Log
  for own: Bool
  for rad: Bool
  for tgt: Bool
  for wb: M.WBeta
  {M.plan(s, True{}, M.Declared{m}, dflt, own, lg, rad, tgt, wb, True{}) == spec_gate(s, spec_method(m, own, lg, s, rad, tgt, wb, True{})) : M.Plan}
