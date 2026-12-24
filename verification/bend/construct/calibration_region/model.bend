import Base

# infrastructure/physics/calibration_core.calibration_admission as a decision: whether
# the audit admits, refuses or leaves unchecked the region an arm's conditioning coil
# maps calibrate from. Python supplies the classified inputs: whether the model takes
# coil maps, the declared calibration_region, whether the estimator reads a centred
# acs_size box, acs_size, and what reading the ladder's guaranteed core gave: a kept core
# of height x width whose largest centred square has side `side`, no mask ladder at all,
# a process that does not build, a family without a core, or a core no rung keeps whole.

type Region is Data:
  Undeclared{}
  FullInput{}
  GuaranteedCore{}
  OtherRegion{}

type Ladder is Data:
  Kept{h: U32, w: U32, side: U32}
  NoLadder{}
  Unbuildable{}
  NoCore{}
  NoAxis{}

type Out is Data:
  Admitted{}
  NotChecked{}
  Refused{}

def when(b: Bool, +p: Out, +q: Out) -> Out:
  match b:
    case True{}:
      p
    case False{}:
      q

# The estimator box reaches outside the largest centred square every rung keeps.
def too_wide(+acs: U32, +h: U32, +w: U32, +side: U32) -> Bool:
  Bool.or(U32.is_gt(U32.min(acs, h), side), U32.is_gt(U32.min(acs, w), side))

def read_core(+acs: U32, +l: Ladder) -> Out:
  match l:
    case Kept{+h, +w, +side}:
      when(too_wide(acs, h, w, side), Refused{}, Admitted{})
    case NoLadder{}:
      NotChecked{}
    case Unbuildable{}:
      Refused{}
    case NoCore{}:
      Refused{}
    case NoAxis{}:
      Refused{}

def core_region(box: Bool, +acs: U32, +l: Ladder) -> Out:
  match box:
    case True{}:
      read_core(acs, l)
    case False{}:
      NotChecked{}

def admission(maps: Bool, +r: Region, box: Bool, +acs: U32, +l: Ladder) -> Out:
  match maps:
    case False{}:
      NotChecked{}
    case True{}:
      match r:
        case Undeclared{}:
          NotChecked{}
        case FullInput{}:
          NotChecked{}
        case GuaranteedCore{}:
          core_region(box, acs, l)
        case OtherRegion{}:
          Refused{}

# rung_measurable_calibration.cohort_region_defect: on the k-space filling cohort (membership is
# the arm's declared workflow.cohort, supplied by Python; declare/cohort_scope owns it) a region other than
# guaranteed_core is refused; an undeclared region is full_input_acs, refused with it,
# and an unknown one raises. Off the cohort nothing is refused here.
def cohort_refuses(cohort: Bool, +r: Region) -> Bool:
  match cohort:
    case False{}:
      False{}
    case True{}:
      match r:
        case Undeclared{}:
          True{}
        case FullInput{}:
          True{}
        case GuaranteedCore{}:
          False{}
        case OtherRegion{}:
          True{}

# The audit's verdict on the region: refused when either ERROR witness refuses
# (cohort_maps_read_rung_measurable_bins or coil_maps_calibrate_inside_the_core),
# otherwise calibration_admission's outcome.
def audit(cohort: Bool, maps: Bool, +r: Region, box: Bool, +acs: U32, +l: Ladder) -> Out:
  when(cohort_refuses(cohort, r), Refused{}, admission(maps, r, box, acs, l))
