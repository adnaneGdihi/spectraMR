import Base
import ./model.bend as M

# Intent: conditioning coil maps are estimated only from k-space that every rung of the
# acceleration ladder acquires (the guaranteed core), so the maps carry no information a
# sparser rung never measured. An arm that declares
# physics.coil_processing.estimation.calibration_region: guaranteed_core is admitted only
# when its estimator box lies inside that core, and refused when the box reaches outside
# it or when the ladder keeps no core at every rung; an unknown region is refused
# (non-negotiable 3). The owner's decision of 2026-11-20 confines this to live arms, the
# ones declaring guaranteed_core: an arm on the default full_input_acs, or with no
# region declared, is never refused (it gets an INFO notice in every audit instead,
# which never changes the exit code), and an arm whose model takes no coil maps is
# untouched. A core the audit could not read is
# unchecked, never admitted (constitution Article 5).
#
# The owner's narrowing of 2026-11-22 (k-space sprint, P17), on the k-space filling
# cohort (every arm that declares workflow.cohort: kspace_filling; neither its model type nor
# its dataset decides membership):
# a validation or test coil map is computed from rung-measurable bins only. The cohort
# admits calibration_region guaranteed_core and refuses full_input_acs and an undeclared
# region (which defaults to full_input_acs); historical (non-cohort) arms are never
# refused for their region and keep the admission above unchanged. Owned by a human.
#
# Scope: proved of calibration_admission (infrastructure/physics/calibration_core.py),
# the decision the audit witness coil_maps_calibrate_inside_the_core
# (calibration_core_checks.calibration_core_defects) runs. The differential test supplies
# from live code: takes_coil_maps, the declared region as calibration_core reads it,
# effective_estimation's method and acs_size, and read_guaranteed_core's reading of the
# process build_process_from_config builds (KSpaceUndersamplingProcess
# .guaranteed_core_plane and the largest centred square inside it). It binds the model to
# calibration_admission over a finite fact space, to the witness end to end on planted
# raw documents (the CI path, without settings), and to calibration_admission on live
# arms through plan_facts.calibration. The runtime calibration (_from_guaranteed_core)
# runs calibration_admission and raises its reason unless admitted. NOT covered: whether
# the restricted measurement the estimator then reads is the core (a tensor fact); the
# INFO notice's text and severity (calibration_core_checks), which the witness tests
# own; kernel_size <= acs_size
# (acs_within_center_band owns it); and how the plane shape is chosen (_matrix).
# The cohort narrowing is proved of the audit's verdict on the region, `audit`: refused
# when either ERROR witness refuses (cohort_maps_read_rung_measurable_bins, which runs
# cohort_region_defect in infrastructure/physics/rung_measurable_calibration.py, or
# coil_maps_calibrate_inside_the_core), otherwise calibration_admission's outcome. This
# set therefore models two Python functions joined by the audit's refusal rule
# (constitution Article 9 stretched: the cohort decision only narrows this one). Whether an
# arm is in the cohort is not decided here: the differential supplies it from live code
# (is_kspace_filling_cohort, infrastructure/validation/cohort_scope.py, which
# declare/cohort_scope owns), and it also supplies cohort_region_defect's verdict (its
# ConfigurationError on an unknown region read as a refusal), on the finite fact space, on
# planted documents through both witnesses and on live arms, and asserts that every cohort
# arm takes coil maps, so `audit` on a cohort arm without maps is unreachable and no law
# states it. `admission` stays calibration_admission alone, so the laws above audit_is_spec
# hold of it unchanged. NOT covered: require_rung_measurable_maps' runtime check that the
# core lies inside each scored rung's mask, and the pytest that the cohort maps of x equal
# the maps of x * mask_r (both tensor facts); and which model types may
# declare the cohort (TrainingSettings refuses a declared cohort on any model type other
# than kspace_cold_diffusion at load; declare/cohort_scope owns that rule).

# The estimator's centred acs_size box reaches outside the largest centred square of the
# core at height h and width w.
def spec_too_wide(+acs: U32, +h: U32, +w: U32, +side: U32) -> Bool:
  Bool.or(U32.is_gt(U32.min(acs, h), side), U32.is_gt(U32.min(acs, w), side))

def spec_box(b: Bool) -> M.Out:
  match b:
    case True{}:
      M.Refused{}
    case False{}:
      M.Admitted{}

# A declared core: a box inside a kept core is admitted, a box outside it, or a ladder
# that keeps no core, is refused; no ladder at all leaves it unchecked.
def spec_core(+acs: U32, +l: M.Ladder) -> M.Out:
  match l:
    case M.Kept{+h, +w, +side}:
      spec_box(spec_too_wide(acs, h, w, side))
    case M.NoLadder{}:
      M.NotChecked{}
    case M.Unbuildable{}:
      M.Refused{}
    case M.NoCore{}:
      M.Refused{}
    case M.NoAxis{}:
      M.Refused{}

def spec_declared_core(box: Bool, +acs: U32, +l: M.Ladder) -> M.Out:
  match box:
    case True{}:
      spec_core(acs, l)
    case False{}:
      M.NotChecked{}

# The whole policy.
def spec_admission(maps: Bool, +r: M.Region, box: Bool, +acs: U32, +l: M.Ladder) -> M.Out:
  match maps:
    case False{}:
      M.NotChecked{}
    case True{}:
      match r:
        case M.Undeclared{}:
          M.NotChecked{}
        case M.FullInput{}:
          M.NotChecked{}
        case M.GuaranteedCore{}:
          spec_declared_core(box, acs, l)
        case M.OtherRegion{}:
          M.Refused{}

# The model is the policy, on every input.
law model_is_spec:
  for maps: Bool
  for +r: M.Region
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {M.admission(maps, r, box, acs, l) == spec_admission(maps, r, box, acs, l) : M.Out}

# A live arm that declares the guaranteed core, and whose estimator box lies inside the
# core every rung keeps, is admitted: its maps read only that core.
law laddered_arm_reads_only_core:
  for +acs: U32
  for +h: U32
  for +w: U32
  for +side: U32
  for e: {spec_too_wide(acs, h, w, side) == False{} : Bool}
  {M.admission(True{}, M.GuaranteedCore{}, True{}, acs, M.Kept{h, w, side}) == M.Admitted{} : M.Out}

# A box that reaches outside the core, on either axis, is refused: the maps would read
# k-space the top rungs never acquire.
law box_outside_the_core_refused:
  for +acs: U32
  for +h: U32
  for +w: U32
  for +side: U32
  for e: {spec_too_wide(acs, h, w, side) == True{} : Bool}
  {M.admission(True{}, M.GuaranteedCore{}, True{}, acs, M.Kept{h, w, side}) == M.Refused{} : M.Out}

# A declared core the ladder does not keep at every rung is refused: a family without a
# core, a core no rung keeps whole, and a mask process that cannot be built to tell.
law core_not_kept_at_every_rung_refused:
  for +acs: U32
  {[M.admission(True{}, M.GuaranteedCore{}, True{}, acs, M.NoCore{}), M.admission(True{}, M.GuaranteedCore{}, True{}, acs, M.NoAxis{}), M.admission(True{}, M.GuaranteedCore{}, True{}, acs, M.Unbuildable{})] == [M.Refused{}, M.Refused{}, M.Refused{}] : List<M.Out>}

# A declared core the audit did not check against the ladder (an estimator that reads no
# box, or no mask ladder) is unchecked, never admitted.
law unchecked_core_never_admitted:
  for +acs: U32
  for +l: M.Ladder
  {[M.admission(True{}, M.GuaranteedCore{}, False{}, acs, l), M.admission(True{}, M.GuaranteedCore{}, True{}, acs, M.NoLadder{})] == [M.NotChecked{}, M.NotChecked{}] : List<M.Out>}

# Historical arms, on full_input_acs or declaring no region, are never refused and never
# admitted, whatever their box and ladder (owner decision 2026-11-20: warning only).
law historical_arm_never_refused:
  for +box: Bool
  for +acs: U32
  for +l: M.Ladder
  {[M.admission(True{}, M.Undeclared{}, box, acs, l), M.admission(True{}, M.FullInput{}, box, acs, l)] == [M.NotChecked{}, M.NotChecked{}] : List<M.Out>}

# A region no calibration implements is refused, never read as the default.
law unknown_region_refused:
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {M.admission(True{}, M.OtherRegion{}, box, acs, l) == M.Refused{} : M.Out}

# A model that takes no coil maps is untouched by the region it declares.
law model_without_maps_untouched:
  for +r: M.Region
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {M.admission(False{}, r, box, acs, l) == M.NotChecked{} : M.Out}

# The cohort refuses every region but guaranteed_core; an undeclared region is
# full_input_acs and refused with it. Off the cohort nothing is refused here.
def spec_cohort_refuses(cohort: Bool, +r: M.Region) -> Bool:
  match cohort:
    case False{}:
      False{}
    case True{}:
      match r:
        case M.Undeclared{}:
          True{}
        case M.FullInput{}:
          True{}
        case M.GuaranteedCore{}:
          False{}
        case M.OtherRegion{}:
          True{}

def spec_refused_if(refuse: Bool, +o: M.Out) -> M.Out:
  match refuse:
    case True{}:
      M.Refused{}
    case False{}:
      o

# The audit's verdict on the region: a cohort refusal, otherwise the admission policy.
def spec_audit(cohort: Bool, maps: Bool, +r: M.Region, box: Bool, +acs: U32, +l: M.Ladder) -> M.Out:
  spec_refused_if(spec_cohort_refuses(cohort, r), spec_admission(maps, r, box, acs, l))

# The audit's verdict is the policy, on every input.
law audit_is_spec:
  for cohort: Bool
  for maps: Bool
  for +r: M.Region
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {M.audit(cohort, maps, r, box, acs, l) == spec_audit(cohort, maps, r, box, acs, l) : M.Out}

# On the k-space cold-diffusion cohort, a validation or test coil map is computed from
# rung-measurable bins only: an arm on full_input_acs, on no declared region (which
# defaults to full_input_acs) or on an unknown region is refused, whatever its box and
# ladder (owner decision 2026-11-22).
law cohort_validation_maps_read_rung_measurable_bins:
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {[M.audit(True{}, True{}, M.Undeclared{}, box, acs, l), M.audit(True{}, True{}, M.FullInput{}, box, acs, l), M.audit(True{}, True{}, M.OtherRegion{}, box, acs, l)] == [M.Refused{}, M.Refused{}, M.Refused{}] : List<M.Out>}

# A cohort arm on guaranteed_core is judged exactly as the admission policy judges it:
# the cohort adds no refusal, so a box inside a kept core is admitted.
law cohort_admits_guaranteed_core:
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {M.audit(True{}, True{}, M.GuaranteedCore{}, box, acs, l) == spec_admission(True{}, M.GuaranteedCore{}, box, acs, l) : M.Out}

# A historical (non-cohort) arm keeps the admission policy on every input: full_input_acs
# and an undeclared region stay never refused (owner decision 2026-11-20, narrowed only
# on the cohort on 2026-11-22).
law historical_arm_keeps_its_admission:
  for maps: Bool
  for +r: M.Region
  for box: Bool
  for +acs: U32
  for +l: M.Ladder
  {M.audit(False{}, maps, r, box, acs, l) == spec_admission(maps, r, box, acs, l) : M.Out}
