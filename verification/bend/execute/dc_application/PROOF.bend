import Base
import ./LAWS.bend as Laws
import ./model.bend as M

# Each law ranges over enums only: its proof splits the binders the gate reads.

def Laws.declared_off_skips(layer, ph, m, k, kin, mk):
  {==}

def Laws.unconsumed_dc_refuses(ph, m, k, kin, mk):
  {==}

def Laws.phases_agree(d, layer, m, k, kin, mk):
  match d:
    case False{}:
      {==}
    case True{}:
      match layer:
        case False{}:
          {==}
        case True{}:
          {==}

# The mask decides the leaf once the source is chosen.
def mask_leaf(+s: M.Src, mk: Bool) -> {Laws.spec_mask_ok(M.gate(mk, s), mk) == True{} : Bool}:
  match mk:
    case True{}:
      {==}
    case False{}:
      {==}

def mask_pick(m: Bool, +k: Bool, +kin: Bool, +mk: Bool) -> {Laws.spec_mask_ok(M.pick(m, k, kin, mk), mk) == True{} : Bool}:
  match m:
    case True{}:
      mask_leaf(M.Measured{}, mk)
    case False{}:
      match kin:
        case True{}:
          mask_leaf(M.ModelInput{}, mk)
        case False{}:
          {==}

def Laws.mask_is_acquired(d, layer, ph, m, k, kin, mk):
  match d:
    case False{}:
      {==}
    case True{}:
      match layer:
        case False{}:
          {==}
        case True{}:
          match ph:
            case M.Train{}:
              mask_pick(m, k, kin, mk)
            case M.Val{}:
              mask_pick(m, k, kin, mk)

def Laws.measured_kspace_is_the_measurement(ph, k, kin):
  match ph:
    case M.Train{}:
      {==}
    case M.Val{}:
      {==}

def Laws.kspace_input_is_the_measurement(ph):
  match ph:
    case M.Train{}:
      {==}
    case M.Val{}:
      {==}

# The source pick, leaf by leaf: the spec reads neither the phase nor the `kspace` key.
def pick_is_spec(m: Bool, +k: Bool, +kin: Bool, +mk: Bool) -> {M.pick(m, k, kin, mk) == Laws.spec_source(m, kin, mk) : M.Plan}:
  match m:
    case True{}:
      match mk:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match kin:
        case True{}:
          match mk:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          match mk:
            case True{}:
              {==}
            case False{}:
              {==}

def Laws.model_is_spec(d, layer, ph, m, k, kin, mk):
  match d:
    case False{}:
      {==}
    case True{}:
      match layer:
        case False{}:
          {==}
        case True{}:
          match ph:
            case M.Train{}:
              pick_is_spec(m, k, kin, mk)
            case M.Val{}:
              pick_is_spec(m, k, kin, mk)

def pick_measured(m: Bool, +k: Bool, +kin: Bool, +mk: Bool) -> {Laws.spec_measured(M.pick(m, k, kin, mk)) == True{} : Bool}:
  match m:
    case True{}:
      match mk:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match kin:
        case True{}:
          match mk:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          {==}

def Laws.reference_is_never_the_measurement(ph, m, k, kin, mk):
  match ph:
    case M.Train{}:
      pick_measured(m, k, kin, mk)
    case M.Val{}:
      pick_measured(m, k, kin, mk)

def pick_not_skip(m: Bool, +k: Bool, +kin: Bool, +mk: Bool) -> {Laws.spec_not_skip(M.pick(m, k, kin, mk)) == True{} : Bool}:
  match m:
    case True{}:
      match mk:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      match kin:
        case True{}:
          match mk:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          {==}

def Laws.declared_dc_is_never_skipped(ph, m, k, kin, mk):
  match ph:
    case M.Train{}:
      pick_not_skip(m, k, kin, mk)
    case M.Val{}:
      pick_not_skip(m, k, kin, mk)
