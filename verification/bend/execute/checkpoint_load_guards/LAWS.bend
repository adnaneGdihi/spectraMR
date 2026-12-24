import Base
import ./model.bend as M

# Intent: a checkpoint loads into the k-space cold-diffusion generator only when every
# fact that fixes what its weights mean agrees with the build, and an absent marker is
# never read as agreement (non-negotiable 3; constitution Article 6; owner decision
# 2026-11-26: every build stamps every marker, default included). The facts are the
# architecture version, output_residual, network_kspace_units, timestep_embedding_scale,
# the pe_gap rule and the diffusion horizon. A checkpoint with no marker for a fact loads
# only when the arm declares that fact in model_kwargs.legacy_checkpoint_markers, and the
# declared value is compared with the build exactly as a marker would be: equal loads,
# different refuses. A marker the checkpoint does carry always wins over the declaration;
# a declaration of another fact never stands in for this one. Several markers of one
# family never match a build, and a build that owns the output_residual marker
# (kspace_former) refuses an unmarked checkpoint whatever is declared. A weights-only
# transfer across diffusion ladders loads only when the arm declares cross_horizon_weights:
# allow, and a resume never crosses ladders. Owned by a human.
#
# Scope: proved of the six load-time guards, each the function the generator registers with
# register_load_state_dict_pre_hook: _refuse_other_arch_version, _refuse_other_output_residual,
# _refuse_other_network_units and _refuse_mismatched_timestep_scale
# (models/generators/kspace_cold_diffusion/checkpoint_guards.py), _refuse_other_horizon
# (models/generators/kspace_horizon_stamp.py) and _refuse_other_rule
# (models/generators/kspace_geometry_stamp.py). The differential
# (tests/verification/bend/test_bend_checkpoint_load_guards.py) calls each production guard on
# a synthetic state dict and a stub carrying only the attributes it reads (a horizon load
# scope for the horizon guard), over every marker state (absent, one equal, one different,
# several where the guard counts them) crossed with every declaration state (none, another
# fact only, this fact equal to the build, this fact different) against the build values, and
# reads Load or the refusal kind off the exception; KSPACE_GENERATOR_ARCH_VERSION is varied by
# patching the module constant. The model decides over the relation of each marker and each
# declaration to the build; the test compares the numbers and strings, so that 29 == 29 is
# Python's. The test also checks that a load under a declaration leaves the expected marker in
# the state dict, that a default build's state dict carries a marker for each of the five
# facts, and that an unknown fact or an illegal value in the declaration raises (the production
# validator is called directly). NOT covered: that the generator builds the stub's values
# (the seat plan, the owner flag, the stamped rule); the refusal message text; the horizon
# guard's one-time warning and its rewrite of the stamp key; the architecture-version verdict
# that precedes the ladder hint (_refuse_retired_attention_first); the order the hooks run in;
# strict=False loads; parameter shapes, which torch checks itself; ConfigurationError against
# ValueError (the model records the refusal, not its class); a declaration of output_residual
# on a kspace_former build, which the build refuses before any load (the validator test
# checks it, the model does not decide it); how a state dict reaches the hook (a checkpoint
# format, a resume, FSDP).

def spec_when(b: Bool, +x: M.V, +y: M.V) -> M.V:
  match b:
    case True{}:
      x
    case False{}:
      y

# What an unmarked state does under each declaration state: only a declaration of this fact
# decides, and it is compared with the build as a marker would be.
def spec_declared(+d: M.Dcl, +mismatch: M.Why, +unmarked: M.Why) -> M.V:
  match d:
    case M.DeclEq{}:
      M.Load{}
    case M.DeclNe{}:
      M.Refuse{mismatch}
    case M.NoDecl{}:
      M.Refuse{unmarked}
    case M.OtherDecl{}:
      M.Refuse{unmarked}

# One marker or none: a stamped marker decides alone and the declaration is not read.
def spec_single(+m: M.Rel, +d: M.Dcl, +mismatch: M.Why, +unmarked: M.Why) -> M.V:
  match m:
    case M.AtBuild{}:
      M.Load{}
    case M.OffBuild{}:
      M.Refuse{mismatch}
    case M.NoMark{}:
      spec_declared(d, mismatch, unmarked)

# Markers counted by value: several never match, and say so as the guard does.
def spec_counted(+s: M.Stt, +d: M.Dcl, +mismatch: M.Why, +several: M.Why, +unmarked: M.Why) -> M.V:
  match s:
    case M.OneEq{}:
      M.Load{}
    case M.OneNe{}:
      M.Refuse{mismatch}
    case M.Many{}:
      M.Refuse{several}
    case M.NoMarker{}:
      spec_declared(d, mismatch, unmarked)

def spec_arch(+m: M.Rel, +d: M.Dcl) -> M.V:
  spec_single(m, d, M.KArch{}, M.KUnmarkedArch{})

def spec_rule(+m: M.Rel, +d: M.Dcl) -> M.V:
  spec_single(m, d, M.KRule{}, M.KUnmarkedRule{})

def spec_units(+s: M.Stt, +d: M.Dcl) -> M.V:
  spec_counted(s, d, M.KUnits{}, M.KUnits{}, M.KUnmarkedUnits{})

def spec_scale(+s: M.Stt, +d: M.Dcl) -> M.V:
  spec_counted(s, d, M.KScale{}, M.KScaleMany{}, M.KUnmarkedScale{})

# The input marker names an input build, the none marker a none build.
def spec_saved(saved_input: Bool, bi: Bool) -> M.V:
  match saved_input:
    case True{}:
      spec_when(bi, M.Load{}, M.Refuse{M.KResidual{}})
    case False{}:
      spec_when(bi, M.Refuse{M.KResidual{}}, M.Load{})

# Both markers refuse first; then the marker present decides; neither is a checkpoint that
# predates them: the owner of the marker refuses it, others follow the declaration.
def spec_residual(hi: Bool, hn: Bool, m: Bool, bi: Bool, +d: M.Dcl) -> M.V:
  match hi:
    case True{}:
      spec_when(hn, M.Refuse{M.KBoth{}}, spec_saved(True{}, bi))
    case False{}:
      match hn:
        case True{}:
          spec_saved(False{}, bi)
        case False{}:
          spec_when(m, M.Refuse{M.KPredates{}}, spec_declared(d, M.KResidual{}, M.KUnmarkedResidual{}))

# A mismatch loads only as a transfer: allowed by the arm, and never on a resume.
def spec_transfer(al: Bool, rs: Bool, +k: M.Why) -> M.V:
  match al:
    case True{}:
      match rs:
        case True{}:
          M.Refuse{k}
        case False{}:
          M.Load{}
    case False{}:
      M.Refuse{k}

# The ladder the checkpoint names, against the build.
def spec_named(+s: M.Rel, al: Bool, rs: Bool) -> M.V:
  match s:
    case M.AtBuild{}:
      M.Load{}
    case M.OffBuild{}:
      spec_transfer(al, rs, M.KOtherLadder{})
    case M.NoMark{}:
      spec_transfer(al, rs, M.KNoEvidence{})

# Of two unstamped sources the run record wins, then the declaration.
def spec_source(+r: M.Rel, +l: M.Rel) -> M.Rel:
  match r:
    case M.AtBuild{}:
      M.AtBuild{}
    case M.OffBuild{}:
      M.OffBuild{}
    case M.NoMark{}:
      l

def spec_known(+r: M.Rel) -> Bool:
  match r:
    case M.NoMark{}:
      False{}
    case M.AtBuild{}:
      True{}
    case M.OffBuild{}:
      True{}

def spec_both(+l: M.Rel, +r: M.Rel) -> Bool:
  match l:
    case M.NoMark{}:
      False{}
    case M.AtBuild{}:
      spec_known(r)
    case M.OffBuild{}:
      spec_known(r)

def spec_flip(b: Bool) -> Bool:
  match b:
    case True{}:
      False{}
    case False{}:
      True{}

# A declaration the record contradicts refuses; otherwise the named source decides.
def spec_unstamped(+l: M.Rel, +r: M.Rel, lr: Bool, al: Bool, rs: Bool) -> M.V:
  spec_when(Bool.and(spec_both(l, r), spec_flip(lr)), M.Refuse{M.KLegacyRecord{}}, spec_named(spec_source(r, l), al, rs))

def spec_horizon(+f: M.Rel, +l: M.Rel, +r: M.Rel, lr: Bool, rs: Bool, al: Bool) -> M.V:
  match f:
    case M.AtBuild{}:
      M.Load{}
    case M.OffBuild{}:
      spec_transfer(al, rs, M.KOtherLadder{})
    case M.NoMark{}:
      spec_unstamped(l, r, lr, al, rs)

# ---- architecture version ----

law arch_is_spec:
  for +m: M.Rel
  for +d: M.Dcl
  {M.arch(m, d) == spec_arch(m, d) : M.V}

# No marker and nothing declared: the checkpoint predates the marker and refuses.
law arch_an_unmarked_state_without_a_declaration_refuses:
  {M.arch(M.NoMark{}, M.NoDecl{}) == M.Refuse{M.KUnmarkedArch{}} : M.V}

# Another fact's declaration never stands in for this one.
law arch_a_declaration_for_another_fact_does_not_count:
  {M.arch(M.NoMark{}, M.OtherDecl{}) == M.Refuse{M.KUnmarkedArch{}} : M.V}

# A declared value equal to the build's loads an unmarked state, as a marker would.
law arch_a_declaration_equal_to_the_build_loads_an_unmarked_state:
  {M.arch(M.NoMark{}, M.DeclEq{}) == M.Load{} : M.V}

# A declared value unlike the build's refuses with the usual mismatch.
law arch_a_declaration_unlike_the_build_refuses_an_unmarked_state:
  {M.arch(M.NoMark{}, M.DeclNe{}) == M.Refuse{M.KArch{}} : M.V}

# A stamped marker wins: whatever is declared, one equal to the build loads.
law arch_a_marker_equal_to_the_build_loads:
  for +d: M.Dcl
  {M.arch(M.AtBuild{}, d) == M.Load{} : M.V}

# A stamped marker wins: whatever is declared, one unlike the build refuses.
law arch_a_marker_unlike_the_build_refuses:
  for +d: M.Dcl
  {M.arch(M.OffBuild{}, d) == M.Refuse{M.KArch{}} : M.V}

# ---- output residual ----

law residual_is_spec:
  for +hi: Bool
  for +hn: Bool
  for +m: Bool
  for +bi: Bool
  for +d: M.Dcl
  {M.residual(hi, hn, m, bi, d) == spec_residual(hi, hn, m, bi, d) : M.V}

# A state dict with both markers cannot say which quantity the backbone learned.
law residual_both_markers_refuse:
  for +m: Bool
  for +bi: Bool
  for +d: M.Dcl
  {M.residual(True{}, True{}, m, bi, d) == M.Refuse{M.KBoth{}} : M.V}

# No marker and nothing declared: the checkpoint predates the marker and refuses.
law residual_an_unmarked_state_without_a_declaration_refuses:
  for +bi: Bool
  {M.residual(False{}, False{}, False{}, bi, M.NoDecl{}) == M.Refuse{M.KUnmarkedResidual{}} : M.V}

law residual_a_declaration_for_another_fact_does_not_count:
  for +bi: Bool
  {M.residual(False{}, False{}, False{}, bi, M.OtherDecl{}) == M.Refuse{M.KUnmarkedResidual{}} : M.V}

law residual_a_declaration_equal_to_the_build_loads_an_unmarked_state:
  for +bi: Bool
  {M.residual(False{}, False{}, False{}, bi, M.DeclEq{}) == M.Load{} : M.V}

law residual_a_declaration_unlike_the_build_refuses_an_unmarked_state:
  for +bi: Bool
  {M.residual(False{}, False{}, False{}, bi, M.DeclNe{}) == M.Refuse{M.KResidual{}} : M.V}

# A build that owns the marker (kspace_former) refuses an unmarked state whatever is declared.
law residual_owner_without_a_marker_refuses:
  for +bi: Bool
  for +d: M.Dcl
  {M.residual(False{}, False{}, True{}, bi, d) == M.Refuse{M.KPredates{}} : M.V}

# The stamped input marker wins over any declaration: it loads an input build, refuses a none build.
law residual_input_marker_matches_an_input_build:
  for +m: Bool
  for +bi: Bool
  for +d: M.Dcl
  {M.residual(True{}, False{}, m, bi, d) == spec_saved(True{}, bi) : M.V}

# The stamped none marker wins over any declaration: it loads a none build, refuses an input build.
law residual_none_marker_matches_a_none_build:
  for +m: Bool
  for +bi: Bool
  for +d: M.Dcl
  {M.residual(False{}, True{}, m, bi, d) == spec_saved(False{}, bi) : M.V}

# ---- network units ----

law units_is_spec:
  for +m: M.Stt
  for +d: M.Dcl
  {M.units(m, d) == spec_units(m, d) : M.V}

# No marker and nothing declared: the checkpoint predates the marker and refuses.
law units_an_unmarked_state_without_a_declaration_refuses:
  {M.units(M.NoMarker{}, M.NoDecl{}) == M.Refuse{M.KUnmarkedUnits{}} : M.V}

# Another fact's declaration never stands in for this one.
law units_a_declaration_for_another_fact_does_not_count:
  {M.units(M.NoMarker{}, M.OtherDecl{}) == M.Refuse{M.KUnmarkedUnits{}} : M.V}

# A declared value equal to the build's loads an unmarked state, as a marker would.
law units_a_declaration_equal_to_the_build_loads_an_unmarked_state:
  {M.units(M.NoMarker{}, M.DeclEq{}) == M.Load{} : M.V}

# A declared value unlike the build's refuses with the usual mismatch.
law units_a_declaration_unlike_the_build_refuses_an_unmarked_state:
  {M.units(M.NoMarker{}, M.DeclNe{}) == M.Refuse{M.KUnits{}} : M.V}

# A stamped marker wins: whatever is declared, one equal to the build loads.
law units_a_marker_equal_to_the_build_loads:
  for +d: M.Dcl
  {M.units(M.OneEq{}, d) == M.Load{} : M.V}

# A stamped marker wins: whatever is declared, one unlike the build refuses.
law units_a_marker_unlike_the_build_refuses:
  for +d: M.Dcl
  {M.units(M.OneNe{}, d) == M.Refuse{M.KUnits{}} : M.V}

# Several markers never match any build, and a declaration does not rescue them.
law units_several_markers_refuse:
  for +d: M.Dcl
  {M.units(M.Many{}, d) == M.Refuse{M.KUnits{}} : M.V}

# ---- timestep scale ----

law scale_is_spec:
  for +m: M.Stt
  for +d: M.Dcl
  {M.scale(m, d) == spec_scale(m, d) : M.V}

# No marker and nothing declared: the checkpoint predates the marker and refuses.
law scale_an_unmarked_state_without_a_declaration_refuses:
  {M.scale(M.NoMarker{}, M.NoDecl{}) == M.Refuse{M.KUnmarkedScale{}} : M.V}

# Another fact's declaration never stands in for this one.
law scale_a_declaration_for_another_fact_does_not_count:
  {M.scale(M.NoMarker{}, M.OtherDecl{}) == M.Refuse{M.KUnmarkedScale{}} : M.V}

# A declared value equal to the build's loads an unmarked state, as a marker would.
law scale_a_declaration_equal_to_the_build_loads_an_unmarked_state:
  {M.scale(M.NoMarker{}, M.DeclEq{}) == M.Load{} : M.V}

# A declared value unlike the build's refuses with the usual mismatch.
law scale_a_declaration_unlike_the_build_refuses_an_unmarked_state:
  {M.scale(M.NoMarker{}, M.DeclNe{}) == M.Refuse{M.KScale{}} : M.V}

# A stamped marker wins: whatever is declared, one equal to the build loads.
law scale_a_marker_equal_to_the_build_loads:
  for +d: M.Dcl
  {M.scale(M.OneEq{}, d) == M.Load{} : M.V}

# A stamped marker wins: whatever is declared, one unlike the build refuses.
law scale_a_marker_unlike_the_build_refuses:
  for +d: M.Dcl
  {M.scale(M.OneNe{}, d) == M.Refuse{M.KScale{}} : M.V}

# Several markers never match any build, and a declaration does not rescue them.
law scale_several_markers_refuse:
  for +d: M.Dcl
  {M.scale(M.Many{}, d) == M.Refuse{M.KScaleMany{}} : M.V}

# ---- diffusion horizon ----

law horizon_is_spec:
  for +f: M.Rel
  for +l: M.Rel
  for +r: M.Rel
  for +lr: Bool
  for +rs: Bool
  for +al: Bool
  {M.horizon(f, l, r, lr, rs, al) == spec_horizon(f, l, r, lr, rs, al) : M.V}

# A stamp equal to the build loads, whatever the record or the declaration say.
law horizon_a_stamp_equal_to_the_build_loads:
  for +l: M.Rel
  for +r: M.Rel
  for +lr: Bool
  for +rs: Bool
  for +al: Bool
  {M.horizon(M.AtBuild{}, l, r, lr, rs, al) == M.Load{} : M.V}

# A stamp from another ladder refuses unless the arm allows a transfer and this is not a resume.
law horizon_a_stamp_from_another_ladder_refuses:
  for +l: M.Rel
  for +r: M.Rel
  for +lr: Bool
  for +rs: Bool
  for +al: Bool
  {M.horizon(M.OffBuild{}, l, r, lr, rs, al) == spec_transfer(al, rs, M.KOtherLadder{}) : M.V}

# A resume never crosses ladders: cross_horizon_weights: allow changes nothing on one.
law horizon_a_resume_never_crosses_ladders:
  for +f: M.Rel
  for +l: M.Rel
  for +r: M.Rel
  for +lr: Bool
  for +al: Bool
  {M.horizon(f, l, r, lr, True{}, al) == M.horizon(f, l, r, lr, True{}, False{}) : M.V}

# An unstamped checkpoint with neither a record nor a declaration has no evidence and refuses.
law horizon_no_evidence_refuses:
  for +lr: Bool
  for +rs: Bool
  {M.horizon(M.NoMark{}, M.NoMark{}, M.NoMark{}, lr, rs, False{}) == M.Refuse{M.KNoEvidence{}} : M.V}

# The arm's declaration alone names the ladder of an unstamped checkpoint.
law horizon_a_declaration_names_the_ladder:
  for +l: M.Rel
  for +lr: Bool
  for +rs: Bool
  {M.horizon(M.NoMark{}, l, M.NoMark{}, lr, rs, False{}) == spec_named(l, False{}, rs) : M.V}

# The run record written with an unstamped checkpoint names its ladder.
law horizon_the_run_record_names_the_ladder:
  for +r: M.Rel
  for +lr: Bool
  for +rs: Bool
  {M.horizon(M.NoMark{}, M.NoMark{}, r, lr, rs, False{}) == spec_named(r, False{}, rs) : M.V}

# A declaration the record contradicts refuses, whatever the arm allows and whether or not
# this is a resume; an agreeing pair is decided by the record.
law horizon_a_contradicted_declaration_refuses:
  for +l: M.Rel
  for +r: M.Rel
  for +lr: Bool
  for +rs: Bool
  for +al: Bool
  {M.horizon(M.NoMark{}, l, r, lr, rs, al) == spec_unstamped(l, r, lr, al, rs) : M.V}

# ---- pe_gap rule ----

law rule_is_spec:
  for +m: M.Rel
  for +d: M.Dcl
  {M.rule(m, d) == spec_rule(m, d) : M.V}

# No marker and nothing declared: the checkpoint predates the marker and refuses.
law rule_an_unmarked_state_without_a_declaration_refuses:
  {M.rule(M.NoMark{}, M.NoDecl{}) == M.Refuse{M.KUnmarkedRule{}} : M.V}

# Another fact's declaration never stands in for this one.
law rule_a_declaration_for_another_fact_does_not_count:
  {M.rule(M.NoMark{}, M.OtherDecl{}) == M.Refuse{M.KUnmarkedRule{}} : M.V}

# A declared value equal to the build's loads an unmarked state, as a marker would.
law rule_a_declaration_equal_to_the_build_loads_an_unmarked_state:
  {M.rule(M.NoMark{}, M.DeclEq{}) == M.Load{} : M.V}

# A declared value unlike the build's refuses with the usual mismatch.
law rule_a_declaration_unlike_the_build_refuses_an_unmarked_state:
  {M.rule(M.NoMark{}, M.DeclNe{}) == M.Refuse{M.KRule{}} : M.V}

# A stamped marker wins: whatever is declared, one equal to the build loads.
law rule_a_marker_equal_to_the_build_loads:
  for +d: M.Dcl
  {M.rule(M.AtBuild{}, d) == M.Load{} : M.V}

# A stamped marker wins: whatever is declared, one unlike the build refuses.
law rule_a_marker_unlike_the_build_refuses:
  for +d: M.Dcl
  {M.rule(M.OffBuild{}, d) == M.Refuse{M.KRule{}} : M.V}
