import Base

# The per-batch data-consistency gate of the reconstruction family, as a decision.
# Construction: ReconstructionTrainingStrategy.__init__ reads physics.data_consistency.enabled
# and StrategyInitializationHelper.initialize_data_consistency reuses the generator's
# dc_layer, or refuses (refuse_unconsumed_data_consistency) when nothing consumes it.
# Per batch: ReconstructionStepMixin._prepare_batch_context (training) and
# validation_batch_context (validation) take the measurement from AUX_KEY_MAPPING
# ("measured_kspace", then "kspace"), then the k-space model input, and set use_dc when a
# layer, a measurement and the batch mask are all present. Python supplies the classified
# inputs: the declared flag, whether the generator owns a dc_layer, the phase, which of
# measured_kspace / kspace / mask the batch carries, and whether the model input is
# unconverted k-space.

type Phase is Data:
  Train{}
  Val{}

type Src is Data:
  Measured{}
  Reference{}
  ModelInput{}

type Mask is Data:
  Acquired{}
  Substituted{}

type Plan is Data:
  Apply{s: Src, k: Mask}
  Skip{}
  Refuse{}

def when(b: Bool, +x: Plan, +y: Plan) -> Plan:
  match b:
    case True{}:
      x
    case False{}:
      y

# A DC layer needs the batch mask beside the measurement; either one missing is refused.
def gate(mk: Bool, +s: Src) -> Plan:
  when(mk, Apply{s, Acquired{}}, Refuse{})

# The measurement is measured_kspace, else the k-space model input; `kspace` is the
# reference and is never read, so an absent measurement is refused.
def pick(m: Bool, +k: Bool, +kin: Bool, +mk: Bool) -> Plan:
  match m:
    case True{}:
      gate(mk, Measured{})
    case False{}:
      match kin:
        case True{}:
          gate(mk, ModelInput{})
        case False{}:
          Refuse{}

# validation_batch_context hands a generator with a DC layer the training context.
def phase(ph: Phase, +p: Plan) -> Plan:
  match ph:
    case Train{}:
      p
    case Val{}:
      p

def plan(d: Bool, +layer: Bool, +ph: Phase, +m: Bool, +k: Bool, +kin: Bool, +mk: Bool) -> Plan:
  match d:
    case False{}:
      Skip{}
    case True{}:
      match layer:
        case False{}:
          Refuse{}
        case True{}:
          phase(ph, pick(m, k, kin, mk))
