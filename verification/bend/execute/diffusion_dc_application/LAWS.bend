import Base
import ./model.bend as M

# Intent: under declared data consistency on the k-space cold-diffusion path, the measured
# bins are written from the original measurement and the acquired mask whenever the forward
# or the step receives both: in the training forward, in the validation single forward and in
# each sampler step (owner approval
# 2026-11-21, plan Phase 3 "B5"; non-negotiables 3 and 16; constitution Articles 5 and 6;
# settled definition 2). Data consistency is applied once: by the generator's own layer, or,
# when the arm trains the sampler's per-call operators, by those operators instead, which
# then also replace the centre passthrough and the output clip. A declared mechanism that has
# nothing to act on refuses and is never skipped in silence (owner decision 2026-11-26): in
# training and in evaluation alike, a built layer with generator_dc on refuses a forward
# without its mask or measurement, a declared centre passthrough with generator_dc on refuses
# without either, and a misaligned measurement refuses. A caller that does not own the
# measurement says so by passing generator_dc off: the sampler's model call does, for every
# backbone, so that call never runs the generator's layer, passthrough, clip or the
# train-side operators, and a sampler that owns data consistency (every one but cold_mri)
# reaches the generator with generator_dc already off. Training and validation run the
# same operator list except those the operator table marks inference-only (owner decision
# 2026-11-22). Owned by a human.
#
# Scope: proved of apply_dc (models/generators/kspace_cold_diffusion/forward_dc.py) with the
# guard _assert_measurement_reaches_declared_mechanisms (guards.py), in training and in
# evaluation, and the output clip's gate in clip_and_return (forward_clip.py); of the
# generator's entry (forward_inputs.forward: generator_dc and not _sampler_owns_dc); of
# operators_in_training and the entry refusals of train_through_call_operators
# (models/diffusion/reverse_training.py); and of the sampler's denoise, p_sample and
# _apply_observed_dc (models/diffusion/kspace_process/sampler_step.py). The differential
# (tests/verification/bend/test_bend_diffusion_dc_application.py) binds each production
# function onto a stub that carries only the attributes it reads, with recorders for the
# per-call pipeline (call_operators, prepare_reverse, _training_host), and reads the outcome
# off sentinel values: which of the layer and the operators was entered, whether the real
# centre passthrough changed the output, whether the clip's gate fired, the returned
# generator_dc, and, for the sampler, which source each bin and each layer argument came
# from; denoise runs for real and its model call is the real apply_dc; the entry runs the
# real forward with its stages recorded. Operator facts come from the live
# operators_in_training on a real ReversePhysics. Which operators are `train` or
# `inference_only` is owned by execute/reverse_dispatch and is not re-proved here. NOT
# covered: the numerical content of the DC layers, the passthrough and the clip; the
# per-call pipeline's own maths; the mask's phase-encode axis; what the strategy hands the
# forward (the mask and measurement the batch carries, owned by execute/dc_application and
# execute/validation_mirrors_training for the reconstruction family); which dc_method is
# built; the sampler loops that call p_sample and _apply_observed_dc and which measurement
# and mask they pass; the clip's own batch-mismatch refusal; the one-time warnings;
# integrity_check; Wiener-gain verification (check_dc_output); the branch of apply_dc that
# skips the layer for a missing input, which the guard makes unreachable.

def spec_and(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      False{}

def spec_or(a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      True{}
    case False{}:
      b

def spec_flip(a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

def spec_when_g(b: Bool, +x: M.Gd, +y: M.Gd) -> M.Gd:
  match b:
    case True{}:
      x
    case False{}:
      y

def spec_when_r(b: Bool, +x: M.Rt, +y: M.Rt) -> M.Rt:
  match b:
    case True{}:
      x
    case False{}:
      y

def spec_when_s(b: Bool, +x: M.Sd, +y: M.Sd) -> M.Sd:
  match b:
    case True{}:
      x
    case False{}:
      y

# Step noise is inference-only: only the trainable operators count.
def spec_ops(tr: Bool, cold: Bool, env: Bool, proj: Bool, trust: Bool, noise: Bool) -> Bool:
  spec_and(tr, spec_and(cold, spec_or(env, spec_or(proj, trust))))

# Training needs a measurement for either declared mechanism, and a mask for the layer;
# evaluation needs one for a backbone that runs its own data consistency, and both for the
# generator's layer while generator_dc is on.
def spec_eval_layer(+layer: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> M.Gd:
  spec_when_g(spec_and(layer, spec_and(gdc, spec_flip(spec_and(meas, mask)))), M.Block{M.KEvalLayerInputs{}}, M.Pass{})

def spec_guard(tr: Bool, +layer: Bool, clip: Bool, +consumes: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> M.Gd:
  match tr:
    case True{}:
      match layer:
        case True{}:
          spec_when_g(spec_flip(meas), M.Block{M.KNoMeasurement{}}, spec_when_g(spec_flip(mask), M.Block{M.KNoMask{}}, M.Pass{}))
        case False{}:
          match clip:
            case True{}:
              spec_when_g(spec_flip(meas), M.Block{M.KNoMeasurement{}}, M.Pass{})
            case False{}:
              M.Pass{}
    case False{}:
      spec_when_g(spec_and(consumes, spec_flip(meas)), M.Block{M.KEvalNoMeasurement{}}, spec_eval_layer(layer, gdc, meas, mask))

def spec_ops_route(clip: Bool, cd: Bool, pt: Bool, meas: Bool, mask: Bool) -> M.Rt:
  spec_when_r(spec_and(clip, cd), M.Stopped{M.KClipDiffers{}}, spec_when_r(pt, M.Stopped{M.KPassthroughOps{}}, spec_when_r(spec_and(meas, mask), M.Went{M.CallOps{}, False{}}, M.Stopped{M.KOpsInputs{}})))

def spec_layer_route(layer: Bool, meas: Bool, mask: Bool, shape: Bool) -> M.Rt:
  spec_when_r(spec_and(layer, spec_and(meas, mask)), spec_when_r(shape, M.Went{M.LayerDc{}, True{}}, M.Stopped{M.KShape{}}), M.Went{M.NoDc{}, True{}})

def spec_route(gdc: Bool, ops: Bool, layer: Bool, meas: Bool, mask: Bool, shape: Bool, clip: Bool, cd: Bool, pt: Bool) -> M.Rt:
  match gdc:
    case False{}:
      M.Went{M.NoDc{}, False{}}
    case True{}:
      match ops:
        case True{}:
          spec_ops_route(clip, cd, pt, meas, mask)
        case False{}:
          spec_layer_route(layer, meas, mask, shape)

# The layer is not run once the per-call operators were taken: a route that runs the
# operators runs nothing else, and never hands generator_dc on.
def spec_replaces(+r: M.Rt) -> Bool:
  match r:
    case M.Stopped{+k}:
      True{}
    case M.Went{+x, +f}:
      match x:
        case M.CallOps{}:
          spec_flip(f)
        case M.LayerDc{}:
          False{}
        case M.NoDc{}:
          False{}
        case M.Both{}:
          False{}

def spec_not_both(+r: M.Rt) -> Bool:
  match r:
    case M.Stopped{+k}:
      True{}
    case M.Went{+x, +f}:
      match x:
        case M.Both{}:
          False{}
        case M.CallOps{}:
          True{}
        case M.LayerDc{}:
          True{}
        case M.NoDc{}:
          True{}

def spec_quiet(+f: M.Fwd) -> Bool:
  match f:
    case M.Refused{+k}:
      True{}
    case M.Ran{+r, +p, +fl, +c}:
      spec_and(spec_flip(p), spec_and(spec_flip(fl), spec_flip(c)))

def spec_nothing(+f: M.Fwd) -> Bool:
  match f:
    case M.Refused{+k}:
      True{}
    case M.Ran{+r, +p, +fl, +c}:
      match r:
        case M.NoDc{}:
          spec_and(spec_flip(p), spec_and(spec_flip(fl), spec_flip(c)))
        case M.LayerDc{}:
          False{}
        case M.CallOps{}:
          False{}
        case M.Both{}:
          False{}

def spec_no_apply(+f: M.Fwd) -> Bool:
  match f:
    case M.Refused{+k}:
      True{}
    case M.Ran{+r, +p, +fl, +c}:
      spec_and(spec_flip(p), spec_flip(c))

def spec_no_pass(+f: M.Fwd) -> Bool:
  match f:
    case M.Refused{+k}:
      True{}
    case M.Ran{+r, +p, +fl, +c}:
      spec_flip(p)

def spec_refused(+f: M.Fwd) -> Bool:
  match f:
    case M.Refused{+k}:
      True{}
    case M.Ran{+r, +p, +fl, +c}:
      False{}

# The sampler's model call runs nothing of the generator's own: no layer, passthrough, clip
# or operators, and hands no generator_dc on.
def spec_denoise(+f: M.Fwd) -> Bool:
  match f:
    case M.Refused{+k}:
      False{}
    case M.Ran{+r, +p, +fl, +c}:
      match r:
        case M.NoDc{}:
          spec_and(spec_flip(p), spec_and(spec_flip(fl), spec_flip(c)))
        case M.LayerDc{}:
          False{}
        case M.CallOps{}:
          False{}
        case M.Both{}:
          False{}

def spec_sampler(hard: Bool, layer: Bool) -> M.Sd:
  spec_when_s(hard, M.Pinned{M.Measurement{}, M.Prediction{}}, spec_when_s(layer, M.Delegated{M.Measurement{}, M.Acquired{}}, M.SRefused{M.KNoLayer{}}))

def spec_observed(unc: Bool, hard: Bool, layer: Bool) -> M.Sd:
  spec_when_s(unc, M.Skipped{}, spec_sampler(hard, layer))

# The operators the training forward runs are the ones the intent names.
law ops_is_spec:
  for +tr: Bool
  for +cold: Bool
  for +env: Bool
  for +proj: Bool
  for +trust: Bool
  for +noise: Bool
  {M.ops_in_training(tr, cold, env, proj, trust, noise) == spec_ops(tr, cold, env, proj, trust, noise) : Bool}

# Without train_reverse_operators the training forward runs no per-call operator.
law ops_none_without_the_flag:
  for +cold: Bool
  for +env: Bool
  for +proj: Bool
  for +trust: Bool
  for +noise: Bool
  {M.ops_in_training(False{}, cold, env, proj, trust, noise) == False{} : Bool}

# Only the cold_mri sampler has per-call operators to train through.
law ops_none_without_cold_mri:
  for +tr: Bool
  for +env: Bool
  for +proj: Bool
  for +trust: Bool
  for +noise: Bool
  {M.ops_in_training(tr, False{}, env, proj, trust, noise) == False{} : Bool}

# With the flag on and cold_mri, every engaged operator the table marks train is run in training.
law trainable_operators_are_trained:
  for +env: Bool
  for +proj: Bool
  for +trust: Bool
  for +noise: Bool
  {M.ops_in_training(True{}, True{}, env, proj, trust, noise) == spec_or(env, spec_or(proj, trust)) : Bool}

# The step noise, the one inference-only operator, never changes the training operator list.
law inference_only_operator_is_not_trained:
  for +tr: Bool
  for +cold: Bool
  for +env: Bool
  for +proj: Bool
  for +trust: Bool
  for +noise: Bool
  {M.ops_in_training(tr, cold, env, proj, trust, noise) == M.ops_in_training(tr, cold, env, proj, trust, False{}) : Bool}

# The guard refuses what the intent names and nothing else, in both modes.
law guard_is_spec:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +consumes: Bool
  for +gdc: Bool
  for +meas: Bool
  for +mask: Bool
  {M.guard(tr, layer, clip, consumes, gdc, meas, mask) == spec_guard(tr, layer, clip, consumes, gdc, meas, mask) : M.Gd}

# In training, declared data consistency without a measurement refuses.
law training_dc_without_measurement_refuses:
  for +clip: Bool
  for +consumes: Bool
  for +gdc: Bool
  for +mask: Bool
  {M.guard(True{}, True{}, clip, consumes, gdc, False{}, mask) == M.Block{M.KNoMeasurement{}} : M.Gd}

# In training, a declared output clip without a measurement refuses.
law training_clip_without_measurement_refuses:
  for +layer: Bool
  for +consumes: Bool
  for +gdc: Bool
  for +mask: Bool
  {M.guard(True{}, layer, True{}, consumes, gdc, False{}, mask) == M.Block{M.KNoMeasurement{}} : M.Gd}

# In training, declared data consistency with a measurement but no mask refuses.
law training_dc_without_mask_refuses:
  for +clip: Bool
  for +consumes: Bool
  for +gdc: Bool
  {M.guard(True{}, True{}, clip, consumes, gdc, True{}, False{}) == M.Block{M.KNoMask{}} : M.Gd}

# In training, a forward that declares neither data consistency nor a clip is never refused.
law training_declaring_nothing_passes:
  for +consumes: Bool
  for +gdc: Bool
  for +meas: Bool
  for +mask: Bool
  {M.guard(True{}, False{}, False{}, consumes, gdc, meas, mask) == M.Pass{} : M.Gd}

# In evaluation, a backbone that runs its own data consistency refuses a forward without a measurement.
law eval_consuming_backbone_without_measurement_refuses:
  for +layer: Bool
  for +clip: Bool
  for +gdc: Bool
  for +mask: Bool
  {M.guard(False{}, layer, clip, True{}, gdc, False{}, mask) == M.Block{M.KEvalNoMeasurement{}} : M.Gd}

# In evaluation, a built layer with generator_dc on refuses a forward without its mask: it
# is never skipped in silence.
law eval_layer_without_a_mask_refuses:
  for +clip: Bool
  for +consumes: Bool
  {M.guard(False{}, True{}, clip, consumes, True{}, True{}, False{}) == M.Block{M.KEvalLayerInputs{}} : M.Gd}

# In evaluation, a built layer with generator_dc on refuses a forward without its measurement.
law eval_layer_without_a_measurement_refuses:
  for +clip: Bool
  for +mask: Bool
  {M.guard(False{}, True{}, clip, False{}, True{}, False{}, mask) == M.Block{M.KEvalLayerInputs{}} : M.Gd}

# In evaluation with generator_dc off, a caller that wants only the proposal is never refused
# (except by a backbone that consumes the measurement).
law eval_with_generator_dc_off_passes:
  for +layer: Bool
  for +clip: Bool
  for +meas: Bool
  for +mask: Bool
  {M.guard(False{}, layer, clip, False{}, False{}, meas, mask) == M.Pass{} : M.Gd}

# In evaluation, a forward that carries both inputs is never refused.
law eval_with_both_inputs_passes:
  for +layer: Bool
  for +clip: Bool
  for +consumes: Bool
  for +gdc: Bool
  {M.guard(False{}, layer, clip, consumes, gdc, True{}, True{}) == M.Pass{} : M.Gd}

# In evaluation, an arm that builds no layer is not refused on the layer's account.
law eval_without_a_layer_passes_for_other_backbones:
  for +clip: Bool
  for +gdc: Bool
  for +meas: Bool
  for +mask: Bool
  {M.guard(False{}, False{}, clip, False{}, gdc, meas, mask) == M.Pass{} : M.Gd}

# Which mechanism runs, and what it hands on, is the one the intent names.
law route_is_spec:
  for +gdc: Bool
  for +ops: Bool
  for +layer: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +clip: Bool
  for +cd: Bool
  for +pt: Bool
  {M.route(gdc, ops, layer, meas, mask, shape, clip, cd, pt) == spec_route(gdc, ops, layer, meas, mask, shape, clip, cd, pt) : M.Rt}

# With generator_dc off nothing runs, and nothing is handed on to the passthrough or the clip.
law no_mechanism_when_generator_dc_is_off:
  for +ops: Bool
  for +layer: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +clip: Bool
  for +cd: Bool
  for +pt: Bool
  {M.route(False{}, ops, layer, meas, mask, shape, clip, cd, pt) == M.Went{M.NoDc{}, False{}} : M.Rt}

# With a layer, a mask and a measurement of the prediction's shape, the layer runs.
law the_layer_applies_to_aligned_inputs:
  for +clip: Bool
  for +cd: Bool
  for +pt: Bool
  {M.route(True{}, False{}, True{}, True{}, True{}, True{}, clip, cd, pt) == M.Went{M.LayerDc{}, True{}} : M.Rt}

# A measurement or mask that does not align with the prediction refuses; it never skips.
law misaligned_inputs_refuse:
  for +clip: Bool
  for +cd: Bool
  for +pt: Bool
  {M.route(True{}, False{}, True{}, True{}, True{}, False{}, clip, cd, pt) == M.Stopped{M.KShape{}} : M.Rt}

# When the training forward runs the per-call operators, the generator's own layer does not run.
law call_operators_replace_the_layer:
  for +layer: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +clip: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_replaces(M.route(True{}, True{}, layer, meas, mask, shape, clip, cd, pt)) == True{} : Bool}

# Data consistency is never applied twice: the layer and the per-call operators never both run.
law never_both_mechanisms:
  for +gdc: Bool
  for +ops: Bool
  for +layer: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +clip: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_not_both(M.route(gdc, ops, layer, meas, mask, shape, clip, cd, pt)) == True{} : Bool}

# The per-call operators cannot share the forward with dc_passthrough_center_size: that refuses.
law operators_with_a_passthrough_refuse:
  for +layer: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +cd: Bool
  {M.route(True{}, True{}, layer, meas, mask, shape, False{}, cd, True{}) == M.Stopped{M.KPassthroughOps{}} : M.Rt}

# The per-call operators refuse an output clip ratio that differs from the sampler's.
law operators_with_a_diverging_clip_refuse:
  for +layer: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +pt: Bool
  {M.route(True{}, True{}, layer, meas, mask, shape, True{}, True{}, pt) == M.Stopped{M.KClipDiffers{}} : M.Rt}

# The per-call operators refuse a forward without a measurement.
law operators_need_a_measurement:
  for +layer: Bool
  for +mask: Bool
  for +shape: Bool
  {M.route(True{}, True{}, layer, False{}, mask, shape, False{}, False{}, False{}) == M.Stopped{M.KOpsInputs{}} : M.Rt}

# The per-call operators refuse a forward without a mask.
law operators_need_a_mask:
  for +layer: Bool
  for +shape: Bool
  {M.route(True{}, True{}, layer, True{}, False{}, shape, False{}, False{}, False{}) == M.Stopped{M.KOpsInputs{}} : M.Rt}

# With both inputs, the per-call operators run and hand nothing on.
law operators_run_on_both_inputs:
  for +layer: Bool
  for +shape: Bool
  {M.route(True{}, True{}, layer, True{}, True{}, shape, False{}, False{}, False{}) == M.Went{M.CallOps{}, False{}} : M.Rt}

# A forward the training guard refuses runs no mechanism.
law forward_refuses_what_the_guard_refuses:
  for +clip: Bool
  for +consumes: Bool
  for +gdc: Bool
  for +ops: Bool
  for +mask: Bool
  for +shape: Bool
  for +cd: Bool
  for +pt: Bool
  {M.forward(True{}, True{}, clip, consumes, gdc, ops, False{}, mask, shape, cd, pt) == M.Refused{M.KNoMeasurement{}} : M.Fwd}

# After the per-call operators, the centre passthrough and the output clip do not run.
law call_operators_leave_no_passthrough_or_clip:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +cons: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_quiet(M.forward(tr, layer, clip, cons, True{}, True{}, meas, mask, shape, cd, pt)) == True{} : Bool}

# With generator_dc off, no layer, passthrough or clip runs.
law generator_dc_off_applies_nothing:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +cons: Bool
  for +ops: Bool
  for +meas: Bool
  for +mask: Bool
  for +shape: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_nothing(M.forward(tr, layer, clip, cons, False{}, ops, meas, mask, shape, cd, pt)) == True{} : Bool}

# The centre passthrough and the output clip, which read the measurement, never run without one.
law passthrough_and_clip_need_the_measurement:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +cons: Bool
  for +gdc: Bool
  for +ops: Bool
  for +mask: Bool
  for +shape: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_no_apply(M.forward(tr, layer, clip, cons, gdc, ops, False{}, mask, shape, cd, pt)) == True{} : Bool}

# The centre passthrough never runs without a mask.
law passthrough_needs_the_mask:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +cons: Bool
  for +gdc: Bool
  for +ops: Bool
  for +meas: Bool
  for +shape: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_no_pass(M.forward(tr, layer, clip, cons, gdc, ops, meas, False{}, shape, cd, pt)) == True{} : Bool}

# A declared centre passthrough with generator_dc on refuses a forward without the
# measurement, in training and in evaluation: it is never left unpinned in silence.
law a_declared_passthrough_refuses_without_the_measurement:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +cons: Bool
  for +ops: Bool
  for +mask: Bool
  for +shape: Bool
  for +cd: Bool
  {spec_refused(M.forward(tr, layer, clip, cons, True{}, ops, False{}, mask, shape, cd, True{})) == True{} : Bool}

# ... and without the mask.
law a_declared_passthrough_refuses_without_the_mask:
  for +tr: Bool
  for +layer: Bool
  for +clip: Bool
  for +cons: Bool
  for +ops: Bool
  for +meas: Bool
  for +shape: Bool
  for +cd: Bool
  {spec_refused(M.forward(tr, layer, clip, cons, True{}, ops, meas, False{}, shape, cd, True{})) == True{} : Bool}

# The sampler's model call never runs the generator's own data consistency: no layer, no
# centre passthrough, no output clip and none of the train-side operators, whatever the arm
# builds, and it is never refused.
law the_samplers_model_call_never_runs_the_generators_dc:
  for +layer: Bool
  for +clip: Bool
  for +consumes: Bool
  for +ops: Bool
  for +shape: Bool
  for +cd: Bool
  for +pt: Bool
  {spec_denoise(M.denoise(layer, clip, consumes, ops, shape, cd, pt)) == True{} : Bool}

# The forward's entry hands apply_dc generator_dc unless the sampler owns data consistency.
law entry_is_spec:
  for +gdc: Bool
  for +owns: Bool
  {M.entry(gdc, owns) == spec_and(gdc, spec_flip(owns)) : Bool}

# A sampler that owns data consistency reaches the generator with generator_dc off.
law a_sampler_that_owns_dc_turns_generator_dc_off:
  for +gdc: Bool
  {M.entry(gdc, True{}) == False{} : Bool}

# Otherwise generator_dc is handed on as the caller set it.
law a_caller_that_owns_no_dc_leaves_generator_dc:
  for +gdc: Bool
  {M.entry(gdc, False{}) == gdc : Bool}

# The sampler's per-step data consistency is the one the intent names.
law sampler_is_spec:
  for +hard: Bool
  for +layer: Bool
  {M.sampler_dc(hard, layer) == spec_sampler(hard, layer) : M.Sd}

# So is the observed-support step of the bounded loops.
law observed_is_spec:
  for +unc: Bool
  for +hard: Bool
  for +layer: Bool
  {M.observed_dc(unc, hard, layer) == spec_observed(unc, hard, layer) : M.Sd}

# A hard step writes the measurement at the acquired bins and keeps the prediction elsewhere.
law hard_pins_the_measurement_at_the_mask:
  for +layer: Bool
  {M.sampler_dc(True{}, layer) == M.Pinned{M.Measurement{}, M.Prediction{}} : M.Sd}

# Any other method hands the model's layer the original measurement and the acquired mask.
law a_layer_receives_the_original_measurement_and_mask:
  {M.sampler_dc(False{}, True{}) == M.Delegated{M.Measurement{}, M.Acquired{}} : M.Sd}

# A method that needs the model's layer refuses when there is none.
law a_missing_layer_refuses:
  {M.sampler_dc(False{}, False{}) == M.SRefused{M.KNoLayer{}} : M.Sd}

# reverse_dc: unconstrained leaves the estimate untouched.
law unconstrained_leaves_the_estimate:
  for +hard: Bool
  for +layer: Bool
  {M.observed_dc(True{}, hard, layer) == M.Skipped{} : M.Sd}

# Otherwise the observed-support step is the sampler step.
law per_step_observed_step_is_the_sampler_step:
  for +hard: Bool
  for +layer: Bool
  {M.observed_dc(False{}, hard, layer) == M.sampler_dc(hard, layer) : M.Sd}
