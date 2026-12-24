import Base
import ./model.bend as M

# Intent: for every training strategy, the validation forward takes the same input
# preparation that training does (owner approval 2026-11-21, plan Phase 3 "B0";
# non-negotiable 17). The class declaration prepares_model_input is the one owner of
# whether a step prepares: a class declaring False feeds the model its input as loaded in
# both phases, and a class declaring True prepares it in both. When the input is prepared,
# its domain conversion is decided by the input's domain and the declared model domain
# alone, the same in both phases: k-space into an image model is inverse-transformed, an
# image into a k-space model is forward-transformed, and an input already in the model's
# domain is fed as is. An undeclared model domain reads as image (the one default). A
# declared image->k-space pre_model bridge owns the forward transform: an image input
# defers to it, and an input already in k-space refuses (non-negotiable 3). Owned by a
# human.
#
# Scope: proved of the prepares_model_input gate in BaseTrainingStrategy.train_step
# (infrastructure/training/strategies/base.py), validation_prepared_input
# (strategies/mixins/metrics_mixin.py) and KspaceMixin._prepare_model_input
# (strategies/mixins/kspace.py), which both run. The differential test reads
# prepares_model_input off every class in TrainingStrategyFactory.STRATEGY_CLASS_PATHS,
# runs BaseTrainingStrategy.train_step on each (up to apply_pre_model) and
# validation_prepared_input on real tensors, and reads the outcome off the calls into
# _prepare_model_input, fft2c and ifft2c; each case states its input form, input type,
# model domain and pre_model chain, and declared_chain_domain is checked to agree with the
# stated chain. NOT covered: a class whose own train_step or validation_step does not
# reach these functions, so for it the declaration is not shown to govern either phase;
# the training-only mask IBActiveAcquisitionStrategy._prepare_model_input applies before
# the conversion (its validation_step masks by its own rollouts); a mapping input to a
# class declaring False at training, which train_step does not feed the model (it raises
# on .shape). A model domain that names neither image nor kspace (the schema advertises
# "complex") refuses when no bridge is declared (owner decision 2026-11-22, B0-1); with a
# bridge declared, the bridge decides first.

def spec_reads_kspace(+k: M.Form, it: Bool) -> Bool:
  match k:
    case M.Complex{}:
      True{}
    case M.Stacked{}:
      it
    case M.Plain{}:
      False{}

# The conversion between a declared model domain and the input's domain.
def spec_convert(+d: M.Dom, r: Bool) -> M.Prep:
  match d:
    case M.Image{}:
      match r:
        case True{}:
          M.ToImage{}
        case False{}:
          M.Kept{}
    case M.Kspace{}:
      match r:
        case True{}:
          M.Kept{}
        case False{}:
          M.ToKspace{}

def spec_bridged(r: Bool) -> M.Prep:
  match r:
    case True{}:
      M.Refused{}
    case False{}:
      M.Kept{}

def spec_model_domain(r: Bool, +m: M.MDom) -> M.Prep:
  match m:
    case M.Undeclared{}:
      spec_convert(M.Image{}, r)
    case M.Says{+d}:
      spec_convert(d, r)
    case M.Other{}:
      M.Refused{}

def spec_tensor(br: Bool, +k: M.Form, it: Bool, +m: M.MDom) -> M.Prep:
  match br:
    case True{}:
      spec_bridged(spec_reads_kspace(k, it))
    case False{}:
      spec_model_domain(spec_reads_kspace(k, it), m)

# The whole policy, with no phase among its inputs.
def spec_decide(d: Bool, +s: M.Shape, it: Bool, +m: M.MDom, br: Bool) -> M.Prep:
  match d:
    case False{}:
      M.AsLoaded{}
    case True{}:
      match s:
        case M.Mapping{}:
          M.Picked{}
        case M.Tensor{+k}:
          spec_tensor(br, k, it, m)

# The model is the policy, in both phases.
law model_is_spec:
  for d: Bool
  for +p: M.Phase
  for +s: M.Shape
  for it: Bool
  for +m: M.MDom
  for br: Bool
  {M.decide(d, p, s, it, m, br) == spec_decide(d, s, it, m, br) : M.Prep}

# Validation prepares exactly as training does, for every declaration and every config.
law validation_mirrors_training:
  for d: Bool
  for +s: M.Shape
  for it: Bool
  for +m: M.MDom
  for br: Bool
  {M.decide(d, M.Val{}, s, it, m, br) == M.decide(d, M.Train{}, s, it, m, br) : M.Prep}

# A class declaring prepares_model_input = False feeds its input as loaded, in either phase.
law declared_off_never_prepares:
  for +p: M.Phase
  for +s: M.Shape
  for it: Bool
  for +m: M.MDom
  for br: Bool
  {M.decide(False{}, p, s, it, m, br) == M.AsLoaded{} : M.Prep}

# Prepared with a declared model domain and no bridge, the conversion is fixed by the
# input's domain and the model's domain alone.
law conversion_follows_the_domains:
  for +p: M.Phase
  for +k: M.Form
  for it: Bool
  for +d: M.Dom
  {M.decide(True{}, p, M.Tensor{k}, it, M.Says{d}, False{}) == spec_convert(d, spec_reads_kspace(k, it)) : M.Prep}

# An undeclared model domain is prepared exactly as a declared image domain.
law undeclared_model_domain_is_image:
  for +p: M.Phase
  for +k: M.Form
  for it: Bool
  for br: Bool
  {M.decide(True{}, p, M.Tensor{k}, it, M.Undeclared{}, br) == M.decide(True{}, p, M.Tensor{k}, it, M.Says{M.Image{}}, br) : M.Prep}

# A declared image->k-space bridge owns the forward transform: an image defers to it and
# k-space input refuses, whatever the model domain.
law bridge_defers_or_refuses:
  for +p: M.Phase
  for +k: M.Form
  for it: Bool
  for +m: M.MDom
  {M.decide(True{}, p, M.Tensor{k}, it, m, True{}) == spec_bridged(spec_reads_kspace(k, it)) : M.Prep}

# A prepared tensor whose model domain names neither image nor kspace refuses, with no
# bridge to own the transform (non-negotiable 3; owner decision 2026-11-22, B0-1).
law unknown_model_domain_refuses:
  for +p: M.Phase
  for +k: M.Form
  for it: Bool
  {M.decide(True{}, p, M.Tensor{k}, it, M.Other{}, False{}) == M.Refused{} : M.Prep}

# A mapping input is prepared by picking its input entry, never converted.
law mapping_input_is_picked:
  for +p: M.Phase
  for it: Bool
  for +m: M.MDom
  for br: Bool
  {M.decide(True{}, p, M.Mapping{}, it, m, br) == M.Picked{} : M.Prep}
