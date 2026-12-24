import Base
import ./LAWS.bend as Laws
import ./model.bend as M

def box_spec(b: Bool) -> {M.when(b, M.Refused{}, M.Admitted{}) == Laws.spec_box(b) : M.Out}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def core_spec(+acs: U32, +l: M.Ladder) -> {M.read_core(acs, l) == Laws.spec_core(acs, l) : M.Out}:
  match l:
    case M.Kept{+h, +w, +side}:
      box_spec(Laws.spec_too_wide(acs, h, w, side))
    case M.NoLadder{}:
      {==}
    case M.Unbuildable{}:
      {==}
    case M.NoCore{}:
      {==}
    case M.NoAxis{}:
      {==}

def declared_core_spec(box: Bool, +acs: U32, +l: M.Ladder) -> {M.core_region(box, acs, l) == Laws.spec_declared_core(box, acs, l) : M.Out}:
  match box:
    case True{}:
      core_spec(acs, l)
    case False{}:
      {==}

def admission_spec(maps: Bool, +r: M.Region, box: Bool, +acs: U32, +l: M.Ladder) -> {M.admission(maps, r, box, acs, l) == Laws.spec_admission(maps, r, box, acs, l) : M.Out}:
  match maps:
    case False{}:
      {==}
    case True{}:
      match r:
        case M.Undeclared{}:
          {==}
        case M.FullInput{}:
          {==}
        case M.GuaranteedCore{}:
          declared_core_spec(box, acs, l)
        case M.OtherRegion{}:
          {==}

def Laws.model_is_spec(maps, r, box, acs, l):
  admission_spec(maps, r, box, acs, l)

def Laws.laddered_arm_reads_only_core(acs, h, w, side, e):
  %Equal.sym(Bool, Laws.spec_too_wide(acs, h, w, side), False{}, e) : {M.when(_, M.Refused{}, M.Admitted{}) == M.Admitted{} : M.Out}
  {==}

def Laws.box_outside_the_core_refused(acs, h, w, side, e):
  %Equal.sym(Bool, Laws.spec_too_wide(acs, h, w, side), True{}, e) : {M.when(_, M.Refused{}, M.Admitted{}) == M.Refused{} : M.Out}
  {==}

def Laws.core_not_kept_at_every_rung_refused(acs):
  {==}

def Laws.unchecked_core_never_admitted(acs, l):
  {==}

def Laws.historical_arm_never_refused(box, acs, l):
  {==}

def Laws.unknown_region_refused(box, acs, l):
  {==}

def Laws.model_without_maps_untouched(r, box, acs, l):
  {==}

def Laws.audit_is_spec(cohort, maps, r, box, acs, l):
  match cohort:
    case False{}:
      admission_spec(maps, r, box, acs, l)
    case True{}:
      match r:
        case M.Undeclared{}:
          {==}
        case M.FullInput{}:
          {==}
        case M.GuaranteedCore{}:
          admission_spec(maps, M.GuaranteedCore{}, box, acs, l)
        case M.OtherRegion{}:
          {==}

def Laws.cohort_validation_maps_read_rung_measurable_bins(box, acs, l):
  {==}

def Laws.cohort_admits_guaranteed_core(box, acs, l):
  declared_core_spec(box, acs, l)

def Laws.historical_arm_keeps_its_admission(maps, r, box, acs, l):
  admission_spec(maps, r, box, acs, l)
