import Base
import ./model.bend as M

# Intent: a strategy applies data consistency exactly when the arm declares it, against
# the measured k-space and the acquired mask, identically in training and validation
# (owner approval 2026-11-21, plan Phase 3 "B5"; non-negotiable 3; constitution
# Articles 5 and 6; settled definition 2). Declared off, no layer is applied in either
# phase. Declared on with no consumer, the build refuses. Declared on, the layer runs
# against measured_kspace (or, for an unconverted k-space model input, that input) and
# the batch's acquired mask, never against the fully sampled reference and never with a
# substituted mask; a missing measurement or mask refuses rather than switching the
# layer off. Owned by a human.
#
# Scope: proved of the reconstruction family's gate: initialize_data_consistency and
# refuse_unconsumed_data_consistency (infrastructure/training/strategy_helpers.py), then
# ReconstructionStepMixin._prepare_batch_context (training) and
# ReconstructionStepMixin.validation_batch_context (validation)
# (infrastructure/training/strategies/reconstruction.py) over
# ReconstructionMixin._prepare_batch_context_reconstruction and AUX_KEY_MAPPING
# (strategies/mixins/reconstruction.py). The differential
# (tests/verification/bend/test_bend_dc_application.py) resolves both phase functions
# through each class in STRATEGY_CLASS_PATHS whose MRO reaches these owners and whose
# validation_step is ReconstructionTrainingStrategy's, and runs them on a stub over the
# finite fact space (declared flag x generator dc_layer x phase x measured_kspace /
# kspace / mask carried x unconverted k-space input), reading the source and the mask
# back by sentinel value. Every other class is inventoried as unverified, not proven.
# NOT covered: the read of physics.data_consistency.enabled itself (the harness passes
# the flag; ReconstructionTrainingStrategy.__init__ reads it through resolve_effective_dc
# since cleanup C-alpha, 8733b7a1c5, so enabled: true with a "no DC" method is off); which DC
# layer is built (construct/dc_selection); the mask's phase-encode axis
# (construct/undersampling_resolution, physics/line_axis); what the generator does with
# the context (_prepare_generator_inputs onward); explicitly passed measured_kspace / mask
# kwargs; every strategy with its own DC path or its own validation context.

def spec_when(b: Bool, +x: M.Plan, +y: M.Plan) -> M.Plan:
  match b:
    case True{}:
      x
    case False{}:
      y

# A plan honours the mask when it never applies without the acquired mask.
def spec_mask_ok(p: M.Plan, +mk: Bool) -> Bool:
  match p:
    case M.Apply{+s, +k}:
      match k:
        case M.Acquired{}:
          mk
        case M.Substituted{}:
          False{}
    case M.Skip{}:
      True{}
    case M.Refuse{}:
      True{}

# Declared off: no layer in either phase, whatever the batch carries (settled definition 2).
law declared_off_skips:
  for layer: Bool
  for ph: M.Phase
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {M.plan(False{}, layer, ph, m, k, kin, mk) == M.Skip{} : M.Plan}

# Declared on with no dc_layer and no other consumer: the build refuses (no silent off).
law unconsumed_dc_refuses:
  for ph: M.Phase
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {M.plan(True{}, False{}, ph, m, k, kin, mk) == M.Refuse{} : M.Plan}

# Validation decides exactly as training on the same batch.
law phases_agree:
  for d: Bool
  for layer: Bool
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {M.plan(d, layer, M.Train{}, m, k, kin, mk) == M.plan(d, layer, M.Val{}, m, k, kin, mk) : M.Plan}

# The layer never runs without the acquired mask, and never on a substituted one.
law mask_is_acquired:
  for d: Bool
  for layer: Bool
  for ph: M.Phase
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {spec_mask_ok(M.plan(d, layer, ph, m, k, kin, mk), mk) == True{} : Bool}

# A batch carrying measured_kspace and the mask is applied against the measurement.
law measured_kspace_is_the_measurement:
  for ph: M.Phase
  for k: Bool
  for kin: Bool
  {M.plan(True{}, True{}, ph, True{}, k, kin, True{}) == M.Apply{M.Measured{}, M.Acquired{}} : M.Plan}

# With no measured_kspace and no kspace key, an unconverted k-space input is the measurement.
law kspace_input_is_the_measurement:
  for ph: M.Phase
  {M.plan(True{}, True{}, ph, False{}, False{}, True{}, True{}) == M.Apply{M.ModelInput{}, M.Acquired{}} : M.Plan}

# Promoted 2026-11-22 after C-alpha (5bb57ef3d6): a declared, consumed DC with no
# measurement or mask now refuses, and `kspace` (the reference) is never read, so the
# refinement law and findings (b), (d) hold of the code.

def spec_source(m: Bool, +kin: Bool, +mk: Bool) -> M.Plan:
  spec_when(mk, spec_when(m, M.Apply{M.Measured{}, M.Acquired{}}, spec_when(kin, M.Apply{M.ModelInput{}, M.Acquired{}}, M.Refuse{})), M.Refuse{})

def spec_plan(d: Bool, +layer: Bool, +m: Bool, +kin: Bool, +mk: Bool) -> M.Plan:
  spec_when(d, spec_when(layer, spec_source(m, kin, mk), M.Refuse{}), M.Skip{})

def spec_measured(p: M.Plan) -> Bool:
  match p:
    case M.Apply{+s, +k}:
      match s:
        case M.Measured{}:
          True{}
        case M.ModelInput{}:
          True{}
        case M.Reference{}:
          False{}
    case M.Skip{}:
      True{}
    case M.Refuse{}:
      True{}

def spec_not_skip(p: M.Plan) -> Bool:
  match p:
    case M.Apply{+s, +k}:
      True{}
    case M.Skip{}:
      False{}
    case M.Refuse{}:
      True{}

law model_is_spec:
  for d: Bool
  for layer: Bool
  for ph: M.Phase
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {M.plan(d, layer, ph, m, k, kin, mk) == spec_plan(d, layer, m, kin, mk) : M.Plan}

# (b) The fully sampled reference (the `kspace` key) is never the measurement.
law reference_is_never_the_measurement:
  for ph: M.Phase
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {spec_measured(M.plan(True{}, True{}, ph, m, k, kin, mk)) == True{} : Bool}

# (d) A declared, consumed DC is applied or refused, never silently skipped.
law declared_dc_is_never_skipped:
  for ph: M.Phase
  for m: Bool
  for k: Bool
  for kin: Bool
  for mk: Bool
  {spec_not_skip(M.plan(True{}, True{}, ph, m, k, kin, mk)) == True{} : Bool}
