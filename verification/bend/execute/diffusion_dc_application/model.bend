import Base

# Data consistency on the k-space cold-diffusion path, as three decisions that Python feeds
# with facts read off a stub carrying only what each production function reads:
#   the generator forward  (forward_dc.apply_dc, its guard in both modes, and forward_clip's gate),
#   the operators the training forward runs beside it (reverse_training.operators_in_training),
#   the sampler's per-step data consistency (sampler_step.p_sample, _apply_observed_dc),
#   and the model call the sampler makes each step (sampler_step.denoise) with the generator's
#   entry (forward_inputs.forward), which turns generator_dc off for a sampler that owns DC.
# `meas` / `mask` say the forward received kspace_measured / mask; `ops` says the training
# forward runs the sampler's per-call operators instead of its own layer. Nothing here is a
# float or a tensor.

type Why is Data:
  KNoMeasurement{}
  KNoMask{}
  KEvalNoMeasurement{}
  KShape{}
  KClipDiffers{}
  KPassthroughOps{}
  KOpsInputs{}
  KNoLayer{}
  KEvalLayerInputs{}
  KPassthroughInputs{}

type Gd is Data:
  Pass{}
  Block{k: Why}

type Route is Data:
  LayerDc{}
  CallOps{}
  NoDc{}
  Both{}

# `flag` is the generator_dc the forward hands on to the passthrough and the output clip.
type Rt is Data:
  Went{route: Route, flag: Bool}
  Stopped{k: Why}

type Fwd is Data:
  Refused{k: Why}
  Ran{route: Route, pass: Bool, flag: Bool, clip: Bool}

# ---- the operators the training forward runs beside data consistency ----

# operators_in_training: empty unless the arm trains the reverse operators and samples with
# cold_mri; then the engaged operators the table marks `train` (decay envelope, projection,
# fitted trust). The step noise is `inference_only` and is never one of them.
def either(+a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      True{}
    case False{}:
      b

def both(+a: Bool, +b: Bool) -> Bool:
  match a:
    case True{}:
      b
    case False{}:
      False{}

def trainable(+env: Bool, +proj: Bool, +trust: Bool, +noise: Bool) -> Bool:
  either(env, either(proj, trust))

def ops_in_training(+tr: Bool, +cold: Bool, +env: Bool, +proj: Bool, +trust: Bool, +noise: Bool) -> Bool:
  both(tr, both(cold, trainable(env, proj, trust, noise)))

# ---- the training-only guard (guards._assert_measurement_reaches_declared_mechanisms) ----

def declared_needs(+meas: Bool, +layer: Bool, +mask: Bool) -> Gd:
  match meas:
    case False{}:
      Block{KNoMeasurement{}}
    case True{}:
      match layer:
        case True{}:
          match mask:
            case False{}:
              Block{KNoMask{}}
            case True{}:
              Pass{}
        case False{}:
          Pass{}

def train_guard(+layer: Bool, +clip: Bool, +meas: Bool, +mask: Bool) -> Gd:
  match layer:
    case True{}:
      declared_needs(meas, True{}, mask)
    case False{}:
      match clip:
        case True{}:
          declared_needs(meas, False{}, mask)
        case False{}:
          Pass{}

# Evaluation with the generator's own layer built and generator_dc on needs both inputs; a
# caller that does not own the measurement passes generator_dc off instead.
def eval_layer(+layer: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> Gd:
  match layer:
    case False{}:
      Pass{}
    case True{}:
      match gdc:
        case False{}:
          Pass{}
        case True{}:
          match meas:
            case False{}:
              Block{KEvalLayerInputs{}}
            case True{}:
              match mask:
                case False{}:
                  Block{KEvalLayerInputs{}}
                case True{}:
                  Pass{}

def eval_guard(+consumes: Bool, +layer: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> Gd:
  match consumes:
    case False{}:
      eval_layer(layer, gdc, meas, mask)
    case True{}:
      match meas:
        case True{}:
          eval_layer(layer, gdc, meas, mask)
        case False{}:
          Block{KEvalNoMeasurement{}}

def guard(+tr: Bool, +layer: Bool, +clip: Bool, +consumes: Bool, +gdc: Bool, +meas: Bool, +mask: Bool) -> Gd:
  match tr:
    case True{}:
      train_guard(layer, clip, meas, mask)
    case False{}:
      eval_guard(consumes, layer, gdc, meas, mask)

# ---- apply_dc: which mechanism runs ----

# train_through_call_operators: its own refusals, in order.
def ops_inputs(+meas: Bool, +mask: Bool) -> Rt:
  match meas:
    case False{}:
      Stopped{KOpsInputs{}}
    case True{}:
      match mask:
        case False{}:
          Stopped{KOpsInputs{}}
        case True{}:
          Went{CallOps{}, False{}}

def ops_passthrough(+pt: Bool, +meas: Bool, +mask: Bool) -> Rt:
  match pt:
    case True{}:
      Stopped{KPassthroughOps{}}
    case False{}:
      ops_inputs(meas, mask)

def ops_route(+clip: Bool, +cdiff: Bool, +pt: Bool, +meas: Bool, +mask: Bool) -> Rt:
  match clip:
    case True{}:
      match cdiff:
        case True{}:
          Stopped{KClipDiffers{}}
        case False{}:
          ops_passthrough(pt, meas, mask)
    case False{}:
      ops_passthrough(pt, meas, mask)

# The generator's own layer: applied iff there is one and both inputs came; a shape
# mismatch refuses; with either input missing it is skipped, and generator_dc stays on.
def layer_applied(+shape_ok: Bool) -> Rt:
  match shape_ok:
    case True{}:
      Went{LayerDc{}, True{}}
    case False{}:
      Stopped{KShape{}}

def layer_inputs(+meas: Bool, +mask: Bool, +shape_ok: Bool) -> Rt:
  match meas:
    case False{}:
      Went{NoDc{}, True{}}
    case True{}:
      match mask:
        case False{}:
          Went{NoDc{}, True{}}
        case True{}:
          layer_applied(shape_ok)

def layer_route(+layer: Bool, +meas: Bool, +mask: Bool, +shape_ok: Bool) -> Rt:
  match layer:
    case False{}:
      Went{NoDc{}, True{}}
    case True{}:
      layer_inputs(meas, mask, shape_ok)

def route(+gdc: Bool, +ops: Bool, +layer: Bool, +meas: Bool, +mask: Bool, +shape_ok: Bool, +clip: Bool, +cdiff: Bool, +pt: Bool) -> Rt:
  match gdc:
    case False{}:
      Went{NoDc{}, False{}}
    case True{}:
      match ops:
        case True{}:
          ops_route(clip, cdiff, pt, meas, mask)
        case False{}:
          layer_route(layer, meas, mask, shape_ok)

def flip(+a: Bool) -> Bool:
  match a:
    case True{}:
      False{}
    case False{}:
      True{}

def pick(+b: Bool, +x: Fwd, +y: Fwd) -> Fwd:
  match b:
    case True{}:
      x
    case False{}:
      y

# The centre passthrough and the output clip both read the measurement and run only while
# generator_dc is on. A declared passthrough with generator_dc on refuses without the
# measurement or the mask, in both modes; the clip is skipped without the measurement.
def finish(+rt: Rt, +clip: Bool, +meas: Bool, +mask: Bool, +pt: Bool) -> Fwd:
  match rt:
    case Stopped{+k}:
      Refused{k}
    case Went{+r, +f}:
      pick(both(f, both(pt, flip(both(meas, mask)))), Refused{KPassthroughInputs{}}, Ran{r, both(f, both(pt, both(meas, mask))), f, both(f, both(clip, meas))})

def after_guard(+g: Gd, +gdc: Bool, +ops: Bool, +layer: Bool, +meas: Bool, +mask: Bool, +shape_ok: Bool, +clip: Bool, +cdiff: Bool, +pt: Bool) -> Fwd:
  match g:
    case Block{+k}:
      Refused{k}
    case Pass{}:
      finish(route(gdc, ops, layer, meas, mask, shape_ok, clip, cdiff, pt), clip, meas, mask, pt)

def forward(+tr: Bool, +layer: Bool, +clip: Bool, +consumes: Bool, +gdc: Bool, +ops: Bool, +meas: Bool, +mask: Bool, +shape_ok: Bool, +cdiff: Bool, +pt: Bool) -> Fwd:
  after_guard(guard(tr, layer, clip, consumes, gdc, meas, mask), gdc, ops, layer, meas, mask, shape_ok, clip, cdiff, pt)

# The forward's entry: a sampler that owns data consistency (every sampler but cold_mri) calls
# the generator bare, and the forward turns generator_dc off for it before apply_dc runs.
def entry(+gdc: Bool, +owns: Bool) -> Bool:
  both(gdc, flip(owns))

# The model call the sampler makes each step (sampler_step.denoise): evaluation, generator_dc
# off, the mask plane always, and the measurement only for a backbone that consumes it.
def denoise(+layer: Bool, +clip: Bool, +consumes: Bool, +ops: Bool, +shape_ok: Bool, +cdiff: Bool, +pt: Bool) -> Fwd:
  forward(False{}, layer, clip, consumes, False{}, ops, consumes, True{}, shape_ok, cdiff, pt)

# ---- the sampler's per-step data consistency ----

type Src is Data:
  Measurement{}
  Prediction{}

type Mk is Data:
  Acquired{}
  Other{}

type Sd is Data:
  Skipped{}
  SRefused{k: Why}
  Pinned{at_mask: Src, elsewhere: Src}
  Delegated{y: Src, m: Mk}

# p_sample: `hard` writes x0*(1-m)+y*m; any other method delegates to the model's dc_layer
# with the measurement and the mask it was handed, and raises when there is none.
def with_layer(+layer: Bool) -> Sd:
  match layer:
    case True{}:
      Delegated{Measurement{}, Acquired{}}
    case False{}:
      SRefused{KNoLayer{}}

def sampler_dc(+hard: Bool, +layer: Bool) -> Sd:
  match hard:
    case True{}:
      Pinned{Measurement{}, Prediction{}}
    case False{}:
      with_layer(layer)

# _apply_observed_dc: the same, except reverse_dc: unconstrained leaves the estimate alone.
def observed_dc(+unconstrained: Bool, +hard: Bool, +layer: Bool) -> Sd:
  match unconstrained:
    case True{}:
      Skipped{}
    case False{}:
      sampler_dc(hard, layer)
